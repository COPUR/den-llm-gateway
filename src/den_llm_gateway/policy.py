from __future__ import annotations

import hashlib
import re
from typing import Any
from urllib.parse import urlparse

from .config import Settings

PAID_PROVIDERS = frozenset(
    {
        "openai",
        "anthropic",
        "xai",
        "gemini",
        "google",
        "azure",
        "bedrock",
        "cohere",
        "mistral_api",
        "openrouter",
        "groq",
        "together",
        "perplexity",
        "deepseek_api",
    },
)
LOCAL_PROVIDERS = frozenset({"ollama", "llamacpp", "local"})
PAID_MODEL_PREFIXES = ("gpt-", "o1-", "o3-", "o4-", "claude-", "grok-", "gemini-", "command-r")

KNOWN_TOKEN_RE = re.compile(
    r"(hf_[A-Za-z0-9]{10,}|sk-[A-Za-z0-9_-]{10,}|ghp_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{10,})",
)
PROMPT_MAX_CHARS = 28_000
RESPONSE_MAX_CHARS = 24_000


class PaidProviderBlockedError(Exception):
    def __init__(self, *, requested_provider: str, requested_model: str, detail: str) -> None:
        super().__init__(detail)
        self.code = "PAID_LLM_PROVIDER_BLOCKED"
        self.requested_provider = requested_provider
        self.requested_model = requested_model
        self.detail = detail


class PolicyViolationError(Exception):
    def __init__(self, *, blocked_clauses: list[str], detail: str) -> None:
        super().__init__(detail)
        self.code = "POLICY_VIOLATION"
        self.blocked_clauses = blocked_clauses
        self.detail = detail


def validate_provider_and_endpoint(
    *,
    provider: str,
    model: str,
    endpoint_url: str | None,
    settings: Settings,
) -> str:
    norm_provider = (provider or "ollama").strip().lower()
    norm_model = (model or "").strip().lower()

    override_active = settings.den63_override_approved and norm_provider in settings.den63_override_providers

    if not override_active:
        if norm_provider in PAID_PROVIDERS or norm_provider not in LOCAL_PROVIDERS:
            raise PaidProviderBlockedError(
                requested_provider=norm_provider,
                requested_model=model,
                detail=f"External or paid LLM provider '{norm_provider}' is blocked by DEN-63 policy.",
            )
        if any(norm_model.startswith(prefix) for prefix in PAID_MODEL_PREFIXES):
            raise PaidProviderBlockedError(
                requested_provider=norm_provider,
                requested_model=model,
                detail=f"Commercial model identifier '{model}' is blocked by DEN-63 local-only policy.",
            )

    default_url = settings.llamacpp_base_url if norm_provider == "llamacpp" else settings.ollama_base_url
    if endpoint_url is None or not endpoint_url.strip():
        return default_url

    parsed = urlparse(endpoint_url.strip())
    hostname = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"} or not hostname or parsed.username or parsed.password:
        raise PaidProviderBlockedError(
            requested_provider=norm_provider,
            requested_model=model,
            detail="Malformed or credential-bearing LLM endpointUrl rejected.",
        )

    if not override_active and hostname not in settings.allowed_local_hosts:
        raise PaidProviderBlockedError(
            requested_provider=norm_provider,
            requested_model=model,
            detail=f"External endpoint host '{hostname}' is blocked by DEN-63 local-only guardrail.",
        )
    return endpoint_url.strip().rstrip("/")


def _scan_text_policy(phase: str, text: str, max_chars: int) -> dict[str, Any]:
    normalized = text.strip()
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    blocked: list[str] = []
    if not normalized:
        blocked.append(f"{phase}.empty")
    if len(normalized) > max_chars:
        blocked.append(f"{phase}.max_chars")
    if KNOWN_TOKEN_RE.search(normalized):
        blocked.append(f"{phase}.secret_token_detected")

    if blocked:
        raise PolicyViolationError(
            blocked_clauses=blocked,
            detail=f"LLM {phase} rejected by policy: {', '.join(blocked)}",
        )
    return {
        "phase": phase,
        "chars": len(normalized),
        "sha256": digest,
        "passed": True,
    }


def evaluate_prompt_policy(text: str) -> dict[str, Any]:
    return _scan_text_policy("prompt", text, PROMPT_MAX_CHARS)


def evaluate_response_policy(text: str) -> dict[str, Any]:
    return _scan_text_policy("response", text, RESPONSE_MAX_CHARS)
