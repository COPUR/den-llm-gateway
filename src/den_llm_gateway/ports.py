from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class InferenceResult:
    content: str
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: int
    total_latency_ms: int
    finish_reason: str = "stop"


class LocalInferencePort(Protocol):
    def backend_name(self) -> str: ...

    def is_ready(self) -> bool: ...

    def chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        endpoint_url: str | None = None,
    ) -> InferenceResult: ...


class OutboxStorePort(Protocol):
    def is_healthy(self) -> bool: ...

    def find_idempotency(
        self,
        *,
        tenant_id: str,
        endpoint: str,
        key: str,
        request_hash: str,
    ) -> tuple[bool, int | None, dict[str, Any] | None]: ...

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
    ) -> None: ...

    def list_events_for_tenant(self, tenant_id: str) -> list[dict[str, Any]]: ...
