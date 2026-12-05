from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from typing import Any


class AuthError(Exception):
    def __init__(self, detail: str, *, code: str = "UNAUTHORIZED", status_code: int = 401) -> None:
        super().__init__(detail)
        self.detail = detail
        self.code = code
        self.status_code = status_code


@dataclass(frozen=True)
class AuthPrincipal:
    subject: str
    tenant_id: str
    scopes: frozenset[str]
    mandate_id: str | None = None


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * ((4 - len(encoded) % 4) % 4)
    try:
        return base64.urlsafe_b64decode(encoded + padding)
    except Exception as exc:
        raise AuthError("Malformed base64url segment in Bearer JWT.") from exc


def sign_hs256_jwt(
    *,
    hmac_key: str,
    subject: str,
    tenant_id: str,
    scopes: list[str],
    exp: int,
    mandate_id: str | None = None,
) -> str:
    header = {"alg": "HS256", "typ": "JWT"}
    claims: dict[str, Any] = {
        "sub": subject,
        "tenant_id": tenant_id,
        "scopes": list(scopes),
        "exp": exp,
    }
    if mandate_id:
        claims["mandate_id"] = mandate_id
    signing_input = (
        f"{_b64url_encode(json.dumps(header, separators=(',', ':')).encode('utf-8'))}."
        f"{_b64url_encode(json.dumps(claims, separators=(',', ':')).encode('utf-8'))}"
    )
    signature = hmac.new(hmac_key.encode("utf-8"), signing_input.encode("ascii"), hashlib.sha256).digest()
    return f"{signing_input}.{_b64url_encode(signature)}"


def verify_bearer_jwt(
    authorization: str | None,
    *,
    hmac_key: str,
    now_epoch: int | None = None,
) -> AuthPrincipal:
    if not hmac_key:
        raise AuthError("Gateway JWT verification key is not configured; fail-closed rejection.")
    if not authorization or not authorization.startswith("Bearer "):
        raise AuthError("Missing Bearer token.")

    token = authorization.removeprefix("Bearer ").strip()
    parts = token.split(".")
    if len(parts) != 3 or not all(parts):
        raise AuthError("Malformed JWT structure.")

    header_raw, payload_raw, sig_raw = parts
    try:
        header = json.loads(_b64url_decode(header_raw).decode("utf-8"))
        claims = json.loads(_b64url_decode(payload_raw).decode("utf-8"))
    except AuthError:
        raise
    except Exception as exc:
        raise AuthError("Invalid JSON inside JWT.") from exc

    if not isinstance(header, dict) or header.get("alg") != "HS256" or header.get("typ") != "JWT":
        raise AuthError("Unsupported or unsigned JWT algorithm.")

    signing_input = f"{header_raw}.{payload_raw}".encode("ascii")
    expected_sig = hmac.new(hmac_key.encode("utf-8"), signing_input, hashlib.sha256).digest()
    supplied_sig = _b64url_decode(sig_raw)
    if not hmac.compare_digest(supplied_sig, expected_sig):
        raise AuthError("Invalid JWT signature.")

    current = int(time.time()) if now_epoch is None else now_epoch
    exp = claims.get("exp") if isinstance(claims, dict) else None
    if not isinstance(exp, int) or exp <= current:
        raise AuthError("Bearer JWT has expired.")

    subject = str(claims.get("sub") or "").strip()
    tenant_id = str(claims.get("tenant_id") or "").strip()
    raw_scopes = claims.get("scopes")
    if not subject or not tenant_id or not isinstance(raw_scopes, list):
        raise AuthError("JWT missing required subject, tenant_id, or scopes claims.")

    scopes = frozenset(str(s).strip() for s in raw_scopes if isinstance(s, str) and s.strip())
    mandate_raw = claims.get("mandate_id")
    mandate_id = str(mandate_raw).strip() if isinstance(mandate_raw, str) and mandate_raw.strip() else None
    return AuthPrincipal(subject=subject, tenant_id=tenant_id, scopes=scopes, mandate_id=mandate_id)
