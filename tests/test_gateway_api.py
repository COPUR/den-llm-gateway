from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from den_llm_gateway.adapters import LlamaCppInferenceAdapter, OllamaInferenceAdapter
from den_llm_gateway.app import create_app
from den_llm_gateway.auth import sign_hs256_jwt
from den_llm_gateway.config import MODEL_7B_REVISION, Settings
from tests.test_contracts import assert_matches_asyncapi

TRACE = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"


def _make_ollama_transport() -> tuple[httpx.MockTransport, dict[str, int]]:
    calls = {"chat": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:7b-instruct-q4_K_M"}]})
        if request.url.path == "/api/chat":
            calls["chat"] += 1
            body = json.loads(request.content.decode("utf-8"))
            assert body["stream"] is False
            content = json.dumps(
                {
                    "headline": "Turkiye hizli sarj agi genisliyor",
                    "summary": "Yeni 180 kW koridor istasyonlari devreye alindi.",
                    "bulletPoints": [
                        "Otoyol koridorlarinda yeni DC noktalar acildi.",
                        "Ad-hoc odeme uyumlulugu artirildi.",
                    ],
                },
            )
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "message": {"role": "assistant", "content": content},
                    "done_reason": "stop",
                    "prompt_eval_count": 48,
                    "eval_count": 32,
                    "prompt_eval_duration": 18_000_000,
                    "total_duration": 120_000_000,
                },
            )
        return httpx.Response(404)

    return httpx.MockTransport(handler), calls


def _make_llamacpp_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Local llama.cpp reply."},
                            "finish_reason": "stop",
                        },
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
                },
            )
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def _client_and_token(
    tmp_path: Path,
    *,
    backend: str = "ollama",
    scopes: list[str] | None = None,
    tenant_id: str = "den-tr",
) -> tuple[TestClient, str, dict[str, int]]:
    hmac_key = "ephemeral-api-test-hmac-key-2026"
    settings = Settings(
        jwt_hmac_key=hmac_key,
        backend=backend,  # type: ignore[arg-type]
        ollama_base_url="http://127.0.0.1:11434",
        llamacpp_base_url="http://127.0.0.1:8080",
        default_model="qwen2.5:7b-instruct-q4_K_M",
        state_db=tmp_path / "outbox.sqlite3",
    )
    transport, calls = _make_ollama_transport()
    adapter = (
        OllamaInferenceAdapter(settings.ollama_base_url, transport=transport)
        if backend == "ollama"
        else LlamaCppInferenceAdapter(settings.llamacpp_base_url, transport=_make_llamacpp_transport())
    )
    app = create_app(settings=settings, inference_port=adapter)
    tok = sign_hs256_jwt(
        hmac_key=hmac_key,
        subject="news-editorial-worker",
        tenant_id=tenant_id,
        scopes=scopes if scopes is not None else ["llm:read", "llm:infer", "llm:editorial"],
        exp=int(time.time()) + 300,
        mandate_id="mandate-den-64",
    )
    return TestClient(app), tok, calls


def test_health_ready_ui_and_models_and_rbac_negatives(tmp_path: Path) -> None:
    client, tok, _ = _client_and_token(tmp_path)

    assert client.get("/health").json()["paidProvidersBlocked"] is True
    assert client.get("/ready").status_code == 200
    assert "DEN LLM Gateway" in client.get("/").text

    # Missing auth & tenant mismatch & spoofable X-RBAC-Scopes
    assert client.get("/v1/models", headers={"X-Tenant-Id": "den-tr"}).status_code == 401
    auth_headers = {"Authorization": f"Bearer {tok}", "X-Tenant-Id": "den-tr"}
    models_res = client.get("/v1/models", headers=auth_headers)
    assert models_res.status_code == 200
    assert models_res.json()["data"][0]["revision"] == MODEL_7B_REVISION

    mismatch_headers = {"Authorization": f"Bearer {tok}", "X-Tenant-Id": "other-tenant"}
    assert client.get("/v1/models", headers=mismatch_headers).status_code == 403

    ro_client, ro_tok, _ = _client_and_token(tmp_path / "ro", scopes=["llm:read"])
    spoof_attempt = ro_client.post(
        "/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {ro_tok}",
            "X-Tenant-Id": "den-tr",
            "X-RBAC-Scopes": "llm:infer,llm:editorial",
            "Idempotency-Key": "idem-rbac-01",
            "traceparent": TRACE,
        },
        json={"model": "qwen2.5:7b-instruct-q4_K_M", "messages": [{"role": "user", "content": "Hello"}]},
    )
    assert spoof_attempt.status_code == 403
    assert spoof_attempt.json()["code"] == "FORBIDDEN"


def test_chat_editorial_idempotency_conflict_paid_block_and_outbox_parity(tmp_path: Path) -> None:
    client, tok, calls = _client_and_token(tmp_path)
    base_headers = {
        "Authorization": f"Bearer {tok}",
        "X-Tenant-Id": "den-tr",
        "traceparent": TRACE,
        "X-Agent-Mandate-ID": "mandate-den-64",
    }

    # Negative 400 checks: invalid zero traceparent, missing Idempotency-Key, extra forbidden property
    zero_trace = "00-" + "0" * 32 + "-" + "0" * 16 + "-01"
    assert (
        client.post(
            "/v1/chat/completions",
            headers={**base_headers, "Idempotency-Key": "idem-bad-tp", "traceparent": zero_trace},
            json={"model": "qwen2.5:7b-instruct-q4_K_M", "messages": [{"role": "user", "content": "Hi"}]},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/v1/chat/completions",
            headers=base_headers,
            json={"model": "qwen2.5:7b-instruct-q4_K_M", "messages": [{"role": "user", "content": "Hi"}]},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/v1/chat/completions",
            headers={**base_headers, "Idempotency-Key": "idem-extra-prop"},
            json={
                "model": "qwen2.5:7b-instruct-q4_K_M",
                "messages": [{"role": "user", "content": "Hi"}],
                "unexpectedField": True,
            },
        ).status_code
        == 422
    )

    # Editorial summarize with citation preservation + idempotent replay + 409 conflict
    editorial_payload = {
        "articleTitle": "Turkiye 2026 Hizli Sarj Koridor Raporu",
        "sourceText": (
            "Enerji Piyasasi raporu 2026 yilinda 180 kW ustu hizli sarj "
            "noktalarinin artacagini gosterdi."
        ),
        "locale": "tr",
        "model": "qwen2.5:7b-instruct-q4_K_M",
        "maxBulletPoints": 2,
        "citations": [{"id": "cit-1", "title": "EPDK Raporu", "url": "https://example.org/epdk-2026"}],
    }
    first = client.post(
        "/api/v1/editorial/summarize",
        headers={**base_headers, "Idempotency-Key": "idem-ed-0001"},
        json=editorial_payload,
    )
    assert first.status_code == 201
    assert first.json()["citations"] == editorial_payload["citations"]
    assert len(first.json()["bulletPoints"]) == 2
    assert calls["chat"] == 1

    replay = client.post(
        "/api/v1/editorial/summarize",
        headers={**base_headers, "Idempotency-Key": "idem-ed-0001"},
        json=editorial_payload,
    )
    assert replay.status_code == 200
    assert replay.json() == first.json()
    assert calls["chat"] == 1

    conflict = client.post(
        "/api/v1/editorial/summarize",
        headers={**base_headers, "Idempotency-Key": "idem-ed-0001"},
        json={**editorial_payload, "maxBulletPoints": 3},
    )
    assert conflict.status_code == 409
    assert conflict.json()["code"] == "IDEMPOTENCY_CONFLICT"

    # Paid provider hard block persists blocked CloudEvent BEFORE raising 403
    blocked = client.post(
        "/v1/chat/completions",
        headers={**base_headers, "Idempotency-Key": "idem-paid-block-1"},
        json={
            "model": "gpt-4o-mini",
            "provider": "openai",
            "messages": [{"role": "user", "content": "Paid call should fail closed"}],
        },
    )
    assert blocked.status_code == 403
    assert blocked.json()["code"] == "PAID_LLM_PROVIDER_BLOCKED"

    # Idempotent replay of blocked attempt does not duplicate outbox event
    blocked_replay = client.post(
        "/v1/chat/completions",
        headers={**base_headers, "Idempotency-Key": "idem-paid-block-1"},
        json={
            "model": "gpt-4o-mini",
            "provider": "openai",
            "messages": [{"role": "user", "content": "Paid call should fail closed"}],
        },
    )
    assert blocked_replay.status_code == 403

    outbox = client.get(
        "/api/v1/outbox/events",
        headers={"Authorization": f"Bearer {tok}", "X-Tenant-Id": "den-tr"},
    )
    assert outbox.status_code == 200
    events = outbox.json()["events"]
    assert len(events) == 2
    assert {e["topic"] for e in events} == {
        "den.llm.inference.completed.v1",
        "den.llm.inference.blocked.v1",
    }
    for event in events:
        assert_matches_asyncapi(event)


def test_llamacpp_adapter_completion(tmp_path: Path) -> None:
    client, tok, _ = _client_and_token(tmp_path, backend="llamacpp")
    res = client.post(
        "/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {tok}",
            "X-Tenant-Id": "den-tr",
            "Idempotency-Key": "idem-llamacpp-1",
            "traceparent": TRACE,
        },
        json={"model": "qwen2.5:1.5b-instruct-q4_K_M", "messages": [{"role": "user", "content": "Ping"}]},
    )
    assert res.status_code == 200
    assert res.json()["backend"] == "llamacpp"
    assert res.json()["choices"][0]["message"]["content"] == "Local llama.cpp reply."


def test_ready_503_policy_422_and_backend_502_failures(tmp_path: Path) -> None:
    def failing_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(503)
        return httpx.Response(500)

    hmac_key = "ephemeral-fail-test-hmac-key-2026"
    settings = Settings(
        jwt_hmac_key=hmac_key,
        backend="ollama",
        ollama_base_url="http://127.0.0.1:11434",
        llamacpp_base_url="http://127.0.0.1:8080",
        default_model="qwen2.5:7b-instruct-q4_K_M",
        state_db=tmp_path / "fail.sqlite3",
    )
    failing_app = create_app(
        settings=settings,
        inference_port=OllamaInferenceAdapter(
            settings.ollama_base_url, transport=httpx.MockTransport(failing_handler),
        ),
    )
    client = TestClient(failing_app)
    tok = sign_hs256_jwt(
        hmac_key=hmac_key,
        subject="news-worker",
        tenant_id="den-tr",
        scopes=["llm:read", "llm:infer"],
        exp=int(time.time()) + 300,
    )
    headers = {
        "Authorization": f"Bearer {tok}",
        "X-Tenant-Id": "den-tr",
        "traceparent": TRACE,
    }

    assert client.get("/ready").status_code == 503

    policy_block = client.post(
        "/v1/chat/completions",
        headers={**headers, "Idempotency-Key": "idem-secret-leak"},
        json={
            "model": "qwen2.5:7b-instruct-q4_K_M",
            "messages": [{"role": "user", "content": "Inspect token sk-" + "abcdef1234567890abcd"}],
        },
    )
    assert policy_block.status_code == 422
    assert policy_block.json()["code"] == "POLICY_VIOLATION"

    backend_err = client.post(
        "/v1/chat/completions",
        headers={**headers, "Idempotency-Key": "idem-backend-err"},
        json={"model": "qwen2.5:7b-instruct-q4_K_M", "messages": [{"role": "user", "content": "Ping"}]},
    )
    assert backend_err.status_code == 502
    assert backend_err.json()["code"] == "LOCAL_BACKEND_ERROR"

