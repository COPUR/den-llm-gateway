# `den-llm-gateway` (DEN-64)

Self-hosted OSS LLM inference and EV editorial summarization gateway inside the `DEN` bounded context (`t65u`), authorized under `DEC-5` and replacing third-party paid LLM token spend (`DEN-63`).

## Model Provenance (Pinned Local OSS Only)
- **Primary Model:** `qwen2.5:7b-instruct-q4_K_M` (`Qwen/Qwen2.5-7B-Instruct`, `Apache-2.0`, revision `a09a35458c702b33eeacc393d103063234e8bc28`)
- **CPU / Low-Memory Fallback:** `qwen2.5:1.5b-instruct-q4_K_M` (`Qwen/Qwen2.5-1.5B-Instruct`, `Apache-2.0`, revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`)
- **Runtimes:** Local Ollama (`/api/chat`) or `llama.cpp` server (`/v1/chat/completions`), Apple Silicon / CPU friendly, zero `:latest` tags
- **External Paid LLM Calls:** Blocked fail-closed (`403 PAID_LLM_PROVIDER_BLOCKED`) unless explicit `DEN-63` human override flags are enabled

---

## 1. Point of View (PoV)
`den-llm-gateway` eliminates variable third-party API token spend (`DEN-63`) for `daily-ev-news-agent` (`NEWS-08` / `NEWS-11`) by extracting LLM gateway policies behind an owned OpenAI-compatible HTTP boundary and citation-preserving EN/TR editorial summarizer backed exclusively by local open-weight models (`Ollama` / `llama.cpp`).

## 2. Business Architecture
- **Capabilities:**
  - OpenAI-compatible `POST /v1/chat/completions` & `GET /v1/models` for internal `DEN` services.
  - Typed `POST /api/v1/editorial/summarize` returning structured EN/TR EV headlines, summaries, bullets, and preserved source citations (`https://...`).
  - Fail-closed `DEN-63` paid-provider blocker (`openai`, `anthropic`, `xai`, `gemini`, commercial external URLs -> HTTP `403 PAID_LLM_PROVIDER_BLOCKED`).
  - Minimal dark operator console (`GET /`) showing pinned model provenance, policy lock status, and live `/health`/`/ready` probes.
- **Compliance & Guardrails:** Zero PII or leaked credentials in prompts/responses (`policy.py` redaction + `422 POLICY_VIOLATION`); model weights stay out of git (`.gitignore` blocks `*.gguf`, `*.safetensors`, `models/`).

## 3. Data Architecture
- **Persistence:** SQLite transactional store (`.runtime/outbox.sqlite3`):
  - `idempotency_receipts`: 24-hour scoped `(tenant_id, endpoint, idempotency_key)` replay cache using SHA-256 canonical request fingerprints (`409 IDEMPOTENCY_CONFLICT` on mismatch; deterministic replay of prior blocks/completions).
  - `event_outbox`: Transactional CloudEvents `1.0` queue emitting `den.llm.inference.completed.v1` and `den.llm.inference.blocked.v1` with non-zero W3C `traceparent`, `tenant_id`, `caller_subject`, and optional `X-Agent-Mandate-ID` BEFORE raising `403` / `422` errors.
  - `inference_audits`: Prompt/response SHA-256 digests, redacted policy audit metadata, TTFT (`ttft_ms`), total latency (`total_latency_ms`), and token counts.

## 4. Application Architecture
- **Exposed Services & Contracts:**
  - OpenAPI `3.1.0` (Draft `2020-12`, zero `nullable: true`): [`contracts/openapi.yaml`](contracts/openapi.yaml)
  - AsyncAPI `3.0.0` (`additionalProperties: false` CloudEvents schemas): [`contracts/asyncapi.yaml`](contracts/asyncapi.yaml)
  - ASP Manifest (in-repo only, `registeredExternally: false`): [`api-manifest.yaml`](api-manifest.yaml)
- **Hexagonal Ports & Adapters:**
  - `LocalInferencePort` implemented by `OllamaInferenceAdapter` and `LlamaCppInferenceAdapter` over bounded `httpx` local transport (`http://127.0.0.1:11434` / `http://127.0.0.1:8080`).
  - `OutboxStorePort` implemented by `SqliteOutboxStore`.
  - Fail-closed HS256 JWT authenticator (`auth.py`, rejecting `alg=none` `CWE-347`, verifying `exp`, `sub`, `tenant_id`, and cryptographically signed `scopes`; `X-RBAC-Scopes` header strictly ignored).

## 5. Technology Architecture
- **Runtime:** Python `3.13` managed with `uv` (`pyproject.toml` + `uv.lock`), FastAPI, Uvicorn, Pydantic v2 (`extra="forbid"`), `httpx`, Ruff lint/security rules, and non-root `Dockerfile` pinned by digest (`python:3.13.18-slim-bookworm`) with `--require-hashes`.
- **CI/CD:** GitHub Actions [`ci.yml`](.github/workflows/ci.yml) using `permissions: contents: read`, exact 40-char pinned action SHAs, Ruff checks, and `pytest --cov-fail-under=85`.
- **Quickstart (Local Mac / Container):**
  ```bash
  uv sync --frozen --extra dev
  export DEN_LLM_JWT_HMAC_KEY="<local-32-byte-hmac-key>"
  export DEN_LLM_GATEWAY_BACKEND=ollama
  uv run uvicorn den_llm_gateway.app:app --host 127.0.0.1 --port 8091
  ```
