from __future__ import annotations

import base64
import json
import time
from pathlib import Path

import pytest

from den_llm_gateway.auth import AuthError, sign_hs256_jwt, verify_bearer_jwt
from den_llm_gateway.config import Settings
from den_llm_gateway.policy import (
    PaidProviderBlockedError,
    PolicyViolationError,
    evaluate_prompt_policy,
    evaluate_response_policy,
    validate_provider_and_endpoint,
)


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "jwt_hmac_key": "ephemeral-test-hmac-key-for-unit-tests-only",
        "backend": "ollama",
        "ollama_base_url": "http://127.0.0.1:11434",
        "llamacpp_base_url": "http://127.0.0.1:8080",
        "default_model": "qwen2.5:7b-instruct-q4_K_M",
        "state_db": tmp_path / "state.sqlite3",
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


def test_jwt_verification_blocks_alg_none_forged_and_expired_tokens() -> None:
    key = "unit-test-hmac-signing-key-2026"
    now = int(time.time())
    token = sign_hs256_jwt(
        hmac_key=key,
        subject="svc-news-agent",
        tenant_id="den-tr",
        scopes=["llm:read", "llm:infer"],
        exp=now + 300,
        mandate_id="mandate-den-1",
    )
    principal = verify_bearer_jwt(f"Bearer {token}", hmac_key=key, now_epoch=now)
    assert principal.subject == "svc-news-agent"
    assert principal.tenant_id == "den-tr"
    assert "llm:infer" in principal.scopes

    # CWE-347 regression: alg=none unsigned JWT must always fail closed
    alg_none_hdr = base64.urlsafe_b64encode(b'{"alg":"none","typ":"JWT"}').decode().rstrip("=")
    alg_none_claims = json.dumps(
        {"sub": "attacker", "tenant_id": "den-tr", "scopes": ["llm:infer"], "exp": now + 600},
    ).encode()
    alg_none_body = base64.urlsafe_b64encode(alg_none_claims).decode().rstrip("=")
    with pytest.raises(AuthError):
        verify_bearer_jwt(f"Bearer {alg_none_hdr}.{alg_none_body}.", hmac_key=key, now_epoch=now)

    # Expired token rejected
    expired = sign_hs256_jwt(
        hmac_key=key, subject="svc", tenant_id="den-tr", scopes=["llm:read"], exp=now - 10,
    )
    with pytest.raises(AuthError):
        verify_bearer_jwt(f"Bearer {expired}", hmac_key=key, now_epoch=now)

    # Wrong signature rejected
    with pytest.raises(AuthError):
        verify_bearer_jwt(f"Bearer {token}tampered", hmac_key=key, now_epoch=now)


def test_paid_llm_provider_and_external_hosts_blocked_unless_den63_override(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    assert validate_provider_and_endpoint(
        provider="ollama", model="qwen2.5:7b-instruct-q4_K_M", endpoint_url=None, settings=cfg,
    ) == "http://127.0.0.1:11434"

    for bad_provider, bad_model, bad_url in [
        ("openai", "gpt-4o-mini", None),
        ("anthropic", "claude-sonnet-4", None),
        ("xai", "grok-3", None),
        ("ollama", "gpt-4o-mini", None),
        ("ollama", "qwen2.5:7b-instruct-q4_K_M", "https://api.openai.com/v1"),
        ("llamacpp", "qwen2.5:7b-instruct-q4_K_M", "https://evil.external.example/v1"),
    ]:
        with pytest.raises(PaidProviderBlockedError):
            validate_provider_and_endpoint(
                provider=bad_provider, model=bad_model, endpoint_url=bad_url, settings=cfg,
            )

    override_cfg = _settings(
        tmp_path,
        den63_override_approved=True,
        den63_override_providers=("openai",),
    )
    assert (
        validate_provider_and_endpoint(
            provider="openai",
            model="gpt-4o-mini",
            endpoint_url="https://api.openai.com/v1",
            settings=override_cfg,
        )
        == "https://api.openai.com/v1"
    )


def test_prompt_and_response_policy_rejects_leaked_tokens() -> None:
    ok_prompt = evaluate_prompt_policy("Summarize today's Turkish EV fast charging news.")
    assert ok_prompt["passed"] is True
    assert len(ok_prompt["sha256"]) == 64

    with pytest.raises(PolicyViolationError):
        evaluate_prompt_policy("Please inspect sk-" + "abcdef1234567890abcd in prompt")

    with pytest.raises(PolicyViolationError):
        evaluate_response_policy("Leaked hf_" + "abcdef1234567890abcd token")
