from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import uuid
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

TRACEPARENT_RE = re.compile(r"^00-(?!0{32})[0-9a-f]{32}-(?!0{16})[0-9a-f]{16}-[0-9a-f]{2}$")
IDEMPOTENCY_RE = re.compile(r"^[a-zA-Z0-9._:-]{8,128}$")
TENANT_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
IDEMPOTENCY_TTL = timedelta(hours=24)
CE_SOURCE = "/den-llm-gateway/oss-runtime"


class IdempotencyConflictError(ValueError):
    """Raised when an Idempotency-Key is reused with a mismatched request payload."""


def stable_request_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _headers(
    *,
    event_id: str,
    event_type: str,
    occurred_at: str,
    traceparent: str,
    tenant_id: str,
    caller_subject: str,
    mandate_id: str | None,
) -> dict[str, str]:
    headers: dict[str, str] = {
        "ce_id": event_id,
        "ce_type": event_type,
        "ce_specversion": "1.0",
        "ce_source": CE_SOURCE,
        "ce_time": occurred_at,
        "traceparent": traceparent,
        "tenant_id": tenant_id,
        "caller_subject": caller_subject,
    }
    if mandate_id:
        headers["X-Agent-Mandate-ID"] = mandate_id
    return headers


def build_completed_cloudevent(
    *,
    request_id: str,
    operation: str,
    backend: str,
    model: str,
    model_revision: str,
    locale: str,
    prompt_sha256: str,
    response_sha256: str,
    prompt_tokens: int,
    completion_tokens: int,
    ttft_ms: int,
    total_latency_ms: int,
    traceparent: str,
    tenant_id: str,
    caller_subject: str,
    mandate_id: str | None,
) -> dict[str, Any]:
    event_id = str(uuid.uuid4())
    occurred_at = datetime.now(UTC).isoformat()
    topic = "den.llm.inference.completed.v1"
    return {
        "id": event_id,
        "topic": topic,
        "headers": _headers(
            event_id=event_id,
            event_type=topic,
            occurred_at=occurred_at,
            traceparent=traceparent,
            tenant_id=tenant_id,
            caller_subject=caller_subject,
            mandate_id=mandate_id,
        ),
        "payload": {
            "requestId": request_id,
            "operation": operation,
            "backend": backend,
            "model": model,
            "modelRevision": model_revision,
            "locale": locale,
            "promptSha256": prompt_sha256,
            "responseSha256": response_sha256,
            "promptTokens": prompt_tokens,
            "completionTokens": completion_tokens,
            "ttftMs": ttft_ms,
            "totalLatencyMs": total_latency_ms,
            "localOnly": True,
            "completedAt": occurred_at,
        },
        "createdAt": occurred_at,
    }


def build_blocked_cloudevent(
    *,
    request_id: str,
    operation: str,
    requested_provider: str,
    requested_model: str,
    reason_code: str,
    detail: str,
    traceparent: str,
    tenant_id: str,
    caller_subject: str,
    mandate_id: str | None,
) -> dict[str, Any]:
    event_id = str(uuid.uuid4())
    occurred_at = datetime.now(UTC).isoformat()
    topic = "den.llm.inference.blocked.v1"
    return {
        "id": event_id,
        "topic": topic,
        "headers": _headers(
            event_id=event_id,
            event_type=topic,
            occurred_at=occurred_at,
            traceparent=traceparent,
            tenant_id=tenant_id,
            caller_subject=caller_subject,
            mandate_id=mandate_id,
        ),
        "payload": {
            "requestId": request_id,
            "operation": operation,
            "requestedProvider": requested_provider,
            "requestedModel": requested_model,
            "reasonCode": reason_code,
            "detail": detail,
            "blockedAt": occurred_at,
        },
        "createdAt": occurred_at,
    }


class SqliteOutboxStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, closing(self._connect()) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS idempotency_receipts (
                  scoped_key TEXT PRIMARY KEY,
                  request_hash TEXT NOT NULL,
                  status_code INTEGER NOT NULL,
                  response_json TEXT NOT NULL,
                  created_at TEXT NOT NULL,
                  expires_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS event_outbox (
                  id TEXT PRIMARY KEY,
                  tenant_id TEXT NOT NULL,
                  topic TEXT NOT NULL,
                  headers_json TEXT NOT NULL,
                  payload_json TEXT NOT NULL,
                  created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS inference_audits (
                  request_id TEXT PRIMARY KEY,
                  tenant_id TEXT NOT NULL,
                  operation TEXT NOT NULL,
                  audit_json TEXT NOT NULL,
                  created_at TEXT NOT NULL
                );
                """,
            )

    def is_healthy(self) -> bool:
        try:
            with self._lock, closing(self._connect()) as conn, conn:
                conn.execute("SELECT 1").fetchone()
                return True
        except sqlite3.Error:
            return False

    @staticmethod
    def _scope_key(tenant_id: str, endpoint: str, key: str) -> str:
        return f"{tenant_id}|{endpoint}|{key}"

    def find_idempotency(
        self,
        *,
        tenant_id: str,
        endpoint: str,
        key: str,
        request_hash: str,
    ) -> tuple[bool, int | None, dict[str, Any] | None]:
        scoped = self._scope_key(tenant_id, endpoint, key)
        now_iso = datetime.now(UTC).isoformat()
        with self._lock, closing(self._connect()) as conn, conn:
            row = conn.execute(
                "SELECT request_hash, status_code, response_json, expires_at "
                "FROM idempotency_receipts WHERE scoped_key = ?",
                (scoped,),
            ).fetchone()
            if row is None:
                return False, None, None
            if str(row["expires_at"]) <= now_iso:
                conn.execute("DELETE FROM idempotency_receipts WHERE scoped_key = ?", (scoped,))
                return False, None, None
            if str(row["request_hash"]) != request_hash:
                raise IdempotencyConflictError(
                    "Idempotency-Key was already used with a different request payload.",
                )
            return True, int(row["status_code"]), json.loads(str(row["response_json"]))

    def record_outcome(
        self,
        *,
        tenant_id: str,
        endpoint: str,
        idempotency_key: str,
        request_hash: str,
        status_code: int,
        response_payload: dict[str, Any],
        outbox_event: dict[str, Any],
        audit_record: dict[str, Any] | None = None,
    ) -> None:
        now = datetime.now(UTC)
        created_at = now.isoformat()
        expires_at = (now + IDEMPOTENCY_TTL).isoformat()
        scoped = self._scope_key(tenant_id, endpoint, idempotency_key)
        with self._lock, closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO event_outbox (id, tenant_id, topic, headers_json, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    outbox_event["id"],
                    tenant_id,
                    outbox_event["topic"],
                    json.dumps(outbox_event["headers"], ensure_ascii=False),
                    json.dumps(outbox_event["payload"], ensure_ascii=False),
                    outbox_event["createdAt"],
                ),
            )
            if audit_record is not None:
                conn.execute(
                    """
                    INSERT INTO inference_audits (request_id, tenant_id, operation, audit_json, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        str(audit_record["requestId"]),
                        tenant_id,
                        str(audit_record["operation"]),
                        json.dumps(audit_record, ensure_ascii=False),
                        created_at,
                    ),
                )
            conn.execute(
                """
                INSERT OR REPLACE INTO idempotency_receipts
                  (scoped_key, request_hash, status_code, response_json, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    scoped,
                    request_hash,
                    status_code,
                    json.dumps(response_payload, ensure_ascii=False),
                    created_at,
                    expires_at,
                ),
            )

    def list_events_for_tenant(self, tenant_id: str) -> list[dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn, conn:
            rows = conn.execute(
                "SELECT id, topic, headers_json, payload_json, created_at "
                "FROM event_outbox WHERE tenant_id = ? ORDER BY created_at DESC LIMIT 100",
                (tenant_id,),
            ).fetchall()
        return [
            {
                "id": str(row["id"]),
                "topic": str(row["topic"]),
                "headers": json.loads(str(row["headers_json"])),
                "payload": json.loads(str(row["payload_json"])),
                "createdAt": str(row["created_at"]),
            }
            for row in rows
        ]
