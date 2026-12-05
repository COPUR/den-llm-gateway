from __future__ import annotations

import json
import threading
import time
import uuid
from typing import Any, Literal

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .adapters import LlamaCppInferenceAdapter, LocalBackendError, OllamaInferenceAdapter
from .auth import AuthError, AuthPrincipal, verify_bearer_jwt
from .config import PINNED_MODELS, Settings, resolve_model_revision
from .policy import (
    PaidProviderBlockedError,
    PolicyViolationError,
    evaluate_prompt_policy,
    evaluate_response_policy,
    validate_provider_and_endpoint,
)
from .ports import LocalInferencePort, OutboxStorePort
from .store import (
    IDEMPOTENCY_RE,
    TENANT_ID_RE,
    TRACEPARENT_RE,
    IdempotencyConflictError,
    SqliteOutboxStore,
    build_blocked_cloudevent,
    build_completed_cloudevent,
    stable_request_hash,
)
from .ui import WEB_UI_HTML


class ChatMessageInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=20000)


class ChatCompletionHttpRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1, max_length=200)
    provider: str = Field(default="ollama", min_length=1, max_length=64)
    endpointUrl: str | None = None
    messages: list[ChatMessageInput] = Field(min_length=1, max_length=48)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=2048)
    locale: Literal["tr", "en"] = "en"


class EditorialCitationInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=300)
    url: str = Field(pattern=r"^https://.+$")


class EditorialSummarizeHttpRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    articleTitle: str = Field(min_length=3, max_length=300)
    sourceText: str = Field(min_length=20, max_length=28000)
    locale: Literal["tr", "en"] = "tr"
    model: str = Field(default="qwen2.5:7b-instruct-q4_K_M", min_length=1, max_length=200)
    provider: str = Field(default="ollama", min_length=1, max_length=64)
    endpointUrl: str | None = None
    maxBulletPoints: int = Field(default=3, ge=1, le=7)
    citations: list[EditorialCitationInput] = Field(min_length=1, max_length=20)


def _error_response(status_code: int, code: str, detail: str) -> JSONResponse:
    headers = {"WWW-Authenticate": 'Bearer realm="den-llm-gateway"'} if status_code == 401 else None
    return JSONResponse(status_code=status_code, content={"code": code, "detail": detail}, headers=headers)


def _authorize(
    *,
    authorization: str | None,
    tenant_header: str | None,
    required_scopes: set[str],
    settings: Settings,
) -> AuthPrincipal:
    principal = verify_bearer_jwt(authorization, hmac_key=settings.jwt_hmac_key)
    tenant = (tenant_header or "").strip()
    if not TENANT_ID_RE.match(tenant):
        raise HTTPException(status_code=400, detail="X-Tenant-Id header is required and invalid.")
    if tenant != principal.tenant_id:
        raise HTTPException(
            status_code=403,
            detail={"code": "TENANT_MISMATCH", "detail": "X-Tenant-Id does not match JWT tenant_id."},
        )
    if not any(scope in principal.scopes for scope in required_scopes):
        raise HTTPException(
            status_code=403,
            detail={"code": "FORBIDDEN", "detail": "Caller JWT lacks required inference scope."},
        )
    return principal


def _require_command_headers(idempotency_key: str | None, traceparent: str | None) -> tuple[str, str]:
    idem = (idempotency_key or "").strip()
    if not IDEMPOTENCY_RE.match(idem):
        raise HTTPException(status_code=400, detail="Idempotency-Key header is missing or malformed.")
    tp = (traceparent or "").strip().lower()
    if not TRACEPARENT_RE.match(tp):
        raise HTTPException(status_code=400, detail="traceparent must be a valid non-zero W3C header.")
    return idem, tp


def _parse_editorial_json(
    raw_content: str, *, fallback_headline: str, max_bullets: int,
) -> tuple[str, str, list[str]]:
    cleaned = raw_content.strip()
    if cleaned.startswith("```"):
        lines = [ln for ln in cleaned.splitlines() if not ln.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            headline = str(parsed.get("headline") or fallback_headline).strip() or fallback_headline
            summary = str(parsed.get("summary") or cleaned).strip()
            bullets_raw = parsed.get("bulletPoints") or []
            bullets = [str(b).strip() for b in bullets_raw if str(b).strip()][:max_bullets]
            return headline, summary, bullets or [summary]
    except json.JSONDecodeError:
        pass
    lines = [line.lstrip("-* ").strip() for line in cleaned.splitlines() if line.strip()]
    summary = lines[0] if lines else cleaned
    bullets = lines[:max_bullets] if lines else [summary]
    return fallback_headline, summary, bullets


def create_app(
    settings: Settings | None = None,
    inference_port: LocalInferencePort | None = None,
    store: OutboxStorePort | None = None,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    runtime_port: LocalInferencePort = inference_port or (
        LlamaCppInferenceAdapter(cfg.llamacpp_base_url)
        if cfg.backend == "llamacpp"
        else OllamaInferenceAdapter(cfg.ollama_base_url)
    )
    outbox_store: OutboxStorePort = store or SqliteOutboxStore(cfg.state_db)
    concurrency_gate = threading.BoundedSemaphore(value=8)

    application = FastAPI(
        title="DEN Self-Hosted OSS LLM Inference & Editorial Gateway",
        version="0.1.0",
        description="Local-only OpenAI-compatible inference and EV editorial gateway (DEN-64).",
    )

    @application.exception_handler(AuthError)
    async def auth_exc_handler(_req: Request, exc: AuthError) -> JSONResponse:
        return _error_response(exc.status_code, exc.code, exc.detail)

    @application.exception_handler(RequestValidationError)
    async def validation_exc_handler(_req: Request, exc: RequestValidationError) -> JSONResponse:
        return _error_response(422, "VALIDATION_ERROR", str(exc.errors()))

    @application.exception_handler(HTTPException)
    async def http_exc_handler(_req: Request, exc: HTTPException) -> JSONResponse:
        if isinstance(exc.detail, dict):
            code = str(exc.detail.get("code") or "ERROR")
            detail = str(exc.detail.get("detail") or exc.detail)
        else:
            code = {
                400: "BAD_REQUEST",
                401: "UNAUTHORIZED",
                403: "FORBIDDEN",
                404: "NOT_FOUND",
                409: "CONFLICT",
                422: "POLICY_VIOLATION",
                502: "LOCAL_BACKEND_ERROR",
                503: "SERVICE_UNAVAILABLE",
            }.get(exc.status_code, "ERROR")
            detail = str(exc.detail)
        return _error_response(exc.status_code, code, detail)

    @application.get("/", response_class=HTMLResponse)
    def operator_ui() -> HTMLResponse:
        return HTMLResponse(content=WEB_UI_HTML)

    @application.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "den-llm-gateway",
            "backend": runtime_port.backend_name(),
            "defaultModel": cfg.default_model,
            "modelRevision": resolve_model_revision(cfg.default_model),
            "localOnly": not cfg.den63_override_approved,
            "paidProvidersBlocked": not cfg.den63_override_approved,
        }

    @application.get("/ready")
    def ready(response: Response) -> dict[str, Any]:
        store_ok = outbox_store.is_healthy()
        model_ok = runtime_port.is_ready()
        all_ok = store_ok and model_ok
        if not all_ok:
            response.status_code = 503
        return {
            "ready": all_ok,
            "backend": runtime_port.backend_name(),
            "storeReady": store_ok,
            "modelReady": model_ok,
        }

    @application.get("/v1/models")
    def list_models(
        authorization: str | None = Header(default=None),
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
    ) -> dict[str, Any]:
        _authorize(
            authorization=authorization,
            tenant_header=x_tenant_id,
            required_scopes={"llm:read", "llm:infer", "llm:editorial"},
            settings=cfg,
        )
        return {
            "object": "list",
            "data": [
                {
                    "id": spec.model_id,
                    "object": "model",
                    "ownedBy": "den-local-oss",
                    "hfRepo": spec.hf_repo,
                    "revision": spec.revision,
                    "license": spec.license,
                    "quantization": spec.quantization,
                    "contextWindow": spec.context_window,
                    "localOnly": True,
                }
                for spec in PINNED_MODELS.values()
            ],
        }

    @application.get("/api/v1/outbox/events")
    def list_outbox_events(
        authorization: str | None = Header(default=None),
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
    ) -> dict[str, Any]:
        principal = _authorize(
            authorization=authorization,
            tenant_header=x_tenant_id,
            required_scopes={"llm:read", "llm:infer", "llm:editorial"},
            settings=cfg,
        )
        return {
            "tenantId": principal.tenant_id,
            "events": outbox_store.list_events_for_tenant(principal.tenant_id),
        }

    def _run_guarded_inference(
        *,
        endpoint: str,
        operation: str,
        provider: str,
        model: str,
        endpoint_url: str | None,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        locale: str,
        request_hash: str,
        idem_key: str,
        traceparent: str,
        principal: AuthPrincipal,
        mandate_id: str | None,
    ) -> tuple[str, dict[str, Any], Any]:
        request_id = str(uuid.uuid4())
        effective_mandate = mandate_id or principal.mandate_id
        prompt_text = "\n\n".join(f"{m['role']}: {m['content']}" for m in messages)

        try:
            resolved_url = validate_provider_and_endpoint(
                provider=provider, model=model, endpoint_url=endpoint_url, settings=cfg,
            )
            prompt_audit = evaluate_prompt_policy(prompt_text)
        except (PaidProviderBlockedError, PolicyViolationError) as blocked_exc:
            reason_code = blocked_exc.code
            detail = blocked_exc.detail
            status_code = 403 if isinstance(blocked_exc, PaidProviderBlockedError) else 422
            blocked_payload = {"code": reason_code, "detail": detail}
            blocked_event = build_blocked_cloudevent(
                request_id=request_id,
                operation=operation,
                requested_provider=provider,
                requested_model=model,
                reason_code=reason_code,
                detail=detail,
                traceparent=traceparent,
                tenant_id=principal.tenant_id,
                caller_subject=principal.subject,
                mandate_id=effective_mandate,
            )
            outbox_store.record_outcome(
                tenant_id=principal.tenant_id,
                endpoint=endpoint,
                idempotency_key=idem_key,
                request_hash=request_hash,
                status_code=status_code,
                response_payload=blocked_payload,
                outbox_event=blocked_event,
                audit_record={"requestId": request_id, "operation": operation, "decision": reason_code},
            )
            raise HTTPException(status_code=status_code, detail=blocked_payload) from blocked_exc

        if not concurrency_gate.acquire(blocking=False):
            raise HTTPException(status_code=503, detail="LLM inference concurrency capacity exhausted.")
        try:
            result = runtime_port.chat_completion(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                endpoint_url=resolved_url,
            )
        except LocalBackendError as exc:
            raise HTTPException(status_code=502, detail=exc.detail) from exc
        finally:
            concurrency_gate.release()

        try:
            response_audit = evaluate_response_policy(result.content)
        except PolicyViolationError as resp_exc:
            blocked_payload = {"code": resp_exc.code, "detail": resp_exc.detail}
            blocked_event = build_blocked_cloudevent(
                request_id=request_id,
                operation=operation,
                requested_provider=provider,
                requested_model=model,
                reason_code=resp_exc.code,
                detail=resp_exc.detail,
                traceparent=traceparent,
                tenant_id=principal.tenant_id,
                caller_subject=principal.subject,
                mandate_id=effective_mandate,
            )
            outbox_store.record_outcome(
                tenant_id=principal.tenant_id,
                endpoint=endpoint,
                idempotency_key=idem_key,
                request_hash=request_hash,
                status_code=422,
                response_payload=blocked_payload,
                outbox_event=blocked_event,
                audit_record={"requestId": request_id, "operation": operation, "decision": resp_exc.code},
            )
            raise HTTPException(status_code=422, detail=blocked_payload) from resp_exc

        return request_id, {"prompt": prompt_audit, "response": response_audit}, result

    @application.post("/v1/chat/completions")
    def chat_completions(
        body: ChatCompletionHttpRequest,
        response: Response,
        authorization: str | None = Header(default=None),
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        traceparent: str | None = Header(default=None),
        mandate_id: str | None = Header(default=None, alias="X-Agent-Mandate-ID"),
    ) -> JSONResponse:
        principal = _authorize(
            authorization=authorization,
            tenant_header=x_tenant_id,
            required_scopes={"llm:infer"},
            settings=cfg,
        )
        idem_key, tp = _require_command_headers(idempotency_key, traceparent)
        canonical = body.model_dump()
        req_hash = stable_request_hash(canonical)
        try:
            replayed, cached_status, cached_body = outbox_store.find_idempotency(
                tenant_id=principal.tenant_id,
                endpoint="chat_completions",
                key=idem_key,
                request_hash=req_hash,
            )
        except IdempotencyConflictError as exc:
            return _error_response(409, "IDEMPOTENCY_CONFLICT", str(exc))

        if replayed and cached_body is not None and cached_status is not None:
            return JSONResponse(status_code=cached_status, content=cached_body, headers={"traceparent": tp})

        messages = [{"role": m.role, "content": m.content} for m in body.messages]
        request_id, audits, result = _run_guarded_inference(
            endpoint="chat_completions",
            operation="chat_completions",
            provider=body.provider,
            model=body.model,
            endpoint_url=body.endpointUrl,
            messages=messages,
            temperature=body.temperature,
            max_tokens=body.max_tokens,
            locale=body.locale,
            request_hash=req_hash,
            idem_key=idem_key,
            traceparent=tp,
            principal=principal,
            mandate_id=mandate_id,
        )

        revision = resolve_model_revision(body.model)
        payload = {
            "id": f"chatcmpl-{request_id}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.model,
            "modelRevision": revision,
            "backend": runtime_port.backend_name(),
            "localOnly": True,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result.content},
                    "finish_reason": result.finish_reason,
                },
            ],
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.prompt_tokens + result.completion_tokens,
                "ttft_ms": result.ttft_ms,
                "total_latency_ms": result.total_latency_ms,
            },
        }
        event = build_completed_cloudevent(
            request_id=request_id,
            operation="chat_completions",
            backend=runtime_port.backend_name(),
            model=body.model,
            model_revision=revision,
            locale=body.locale,
            prompt_sha256=audits["prompt"]["sha256"],
            response_sha256=audits["response"]["sha256"],
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            ttft_ms=result.ttft_ms,
            total_latency_ms=result.total_latency_ms,
            traceparent=tp,
            tenant_id=principal.tenant_id,
            caller_subject=principal.subject,
            mandate_id=mandate_id or principal.mandate_id,
        )
        outbox_store.record_outcome(
            tenant_id=principal.tenant_id,
            endpoint="chat_completions",
            idempotency_key=idem_key,
            request_hash=req_hash,
            status_code=200,
            response_payload=payload,
            outbox_event=event,
            audit_record={"requestId": request_id, "operation": "chat_completions", **audits},
        )
        response.headers["traceparent"] = tp
        return JSONResponse(status_code=200, content=payload, headers={"traceparent": tp})

    @application.post("/api/v1/editorial/summarize")
    def editorial_summarize(
        body: EditorialSummarizeHttpRequest,
        authorization: str | None = Header(default=None),
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        traceparent: str | None = Header(default=None),
        mandate_id: str | None = Header(default=None, alias="X-Agent-Mandate-ID"),
    ) -> JSONResponse:
        principal = _authorize(
            authorization=authorization,
            tenant_header=x_tenant_id,
            required_scopes={"llm:editorial", "llm:infer"},
            settings=cfg,
        )
        idem_key, tp = _require_command_headers(idempotency_key, traceparent)
        canonical = body.model_dump()
        req_hash = stable_request_hash(canonical)
        try:
            replayed, cached_status, cached_body = outbox_store.find_idempotency(
                tenant_id=principal.tenant_id,
                endpoint="editorial_summarize",
                key=idem_key,
                request_hash=req_hash,
            )
        except IdempotencyConflictError as exc:
            return _error_response(409, "IDEMPOTENCY_CONFLICT", str(exc))

        if replayed and cached_body is not None and cached_status is not None:
            replay_status = 200 if cached_status == 201 else cached_status
            return JSONResponse(status_code=replay_status, content=cached_body, headers={"traceparent": tp})

        system_prompt = (
            f"You are an EV editorial assistant writing strictly in locale '{body.locale}'. "
            "Respond ONLY with valid JSON containing keys: headline (string), summary (string), "
            f"and bulletPoints (array of at most {body.maxBulletPoints} factual sentences). "
            "Preserve facts without fabricating sources."
        )
        citations_text = "\n".join(f"[{c.id}] {c.title} ({c.url})" for c in body.citations)
        user_prompt = (
            f"Title: {body.articleTitle}\n\nCitations:\n{citations_text}\n\nArticle:\n{body.sourceText}"
        )

        request_id, audits, result = _run_guarded_inference(
            endpoint="editorial_summarize",
            operation="editorial_summarize",
            provider=body.provider,
            model=body.model,
            endpoint_url=body.endpointUrl,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=700,
            locale=body.locale,
            request_hash=req_hash,
            idem_key=idem_key,
            traceparent=tp,
            principal=principal,
            mandate_id=mandate_id,
        )

        headline, summary, bullets = _parse_editorial_json(
            result.content,
            fallback_headline=body.articleTitle,
            max_bullets=body.maxBulletPoints,
        )
        revision = resolve_model_revision(body.model)
        payload = {
            "requestId": request_id,
            "tenantId": principal.tenant_id,
            "locale": body.locale,
            "model": body.model,
            "modelRevision": revision,
            "backend": runtime_port.backend_name(),
            "headline": headline,
            "summary": summary,
            "bulletPoints": bullets,
            "citations": [c.model_dump() for c in body.citations],
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.prompt_tokens + result.completion_tokens,
                "ttft_ms": result.ttft_ms,
                "total_latency_ms": result.total_latency_ms,
            },
            "localOnly": True,
        }
        event = build_completed_cloudevent(
            request_id=request_id,
            operation="editorial_summarize",
            backend=runtime_port.backend_name(),
            model=body.model,
            model_revision=revision,
            locale=body.locale,
            prompt_sha256=audits["prompt"]["sha256"],
            response_sha256=audits["response"]["sha256"],
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            ttft_ms=result.ttft_ms,
            total_latency_ms=result.total_latency_ms,
            traceparent=tp,
            tenant_id=principal.tenant_id,
            caller_subject=principal.subject,
            mandate_id=mandate_id or principal.mandate_id,
        )
        outbox_store.record_outcome(
            tenant_id=principal.tenant_id,
            endpoint="editorial_summarize",
            idempotency_key=idem_key,
            request_hash=req_hash,
            status_code=201,
            response_payload=payload,
            outbox_event=event,
            audit_record={"requestId": request_id, "operation": "editorial_summarize", **audits},
        )
        return JSONResponse(status_code=201, content=payload, headers={"traceparent": tp})

    return application


app = create_app()
