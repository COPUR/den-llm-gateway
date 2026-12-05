from __future__ import annotations

import re
from pathlib import Path

import jsonschema
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_openapi_asyncapi_manifest_and_readme_provenance() -> None:
    openapi_raw = (REPO_ROOT / "contracts" / "openapi.yaml").read_text(encoding="utf-8")
    assert not re.search(r"\bnullable:\s*true\b", openapi_raw)
    openapi = yaml.safe_load(openapi_raw)
    assert openapi["openapi"] == "3.1.0"
    assert openapi["jsonSchemaDialect"] == "https://json-schema.org/draft/2020-12/schema"
    assert set(openapi["paths"].keys()) == {
        "/",
        "/health",
        "/ready",
        "/v1/models",
        "/v1/chat/completions",
        "/api/v1/editorial/summarize",
        "/api/v1/outbox/events",
    }

    for name, schema in openapi["components"]["schemas"].items():
        if schema.get("type") == "object":
            assert schema.get("additionalProperties") is False, f"{name} must set additionalProperties: false"

    asyncapi_raw = (REPO_ROOT / "contracts" / "asyncapi.yaml").read_text(encoding="utf-8")
    assert not re.search(r"\bnullable:\s*true\b", asyncapi_raw)
    asyncapi = yaml.safe_load(asyncapi_raw)
    assert asyncapi["asyncapi"] == "3.0.0"
    assert set(asyncapi["channels"].keys()) == {"llmInferenceCompleted", "llmInferenceBlocked"}
    for schema_name in ("CloudEventHeaders", "LlmInferenceCompletedPayload", "LlmInferenceBlockedPayload"):
        schema = asyncapi["components"]["schemas"][schema_name]
        assert schema["additionalProperties"] is False

    manifest = yaml.safe_load((REPO_ROOT / "api-manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["metadata"]["boundedContext"] == "DEN"
    assert manifest["metadata"]["domainCode"] == "t65u"
    assert manifest["metadata"]["registeredExternally"] is False
    assert manifest["spec"]["localOnly"] is True
    assert len(manifest["spec"]["models"]) == 2
    assert manifest["spec"]["models"][0]["revision"] == "a09a35458c702b33eeacc393d103063234e8bc28"

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for required in (
        "Point of View",
        "Business Architecture",
        "Data Architecture",
        "Application Architecture",
        "Technology Architecture",
        "Qwen/Qwen2.5-7B-Instruct",
        "a09a35458c702b33eeacc393d103063234e8bc28",
        "PAID_LLM_PROVIDER_BLOCKED",
    ):
        assert required in readme


def assert_matches_asyncapi(event: dict) -> None:
    asyncapi = yaml.safe_load((REPO_ROOT / "contracts" / "asyncapi.yaml").read_text(encoding="utf-8"))
    schemas = asyncapi["components"]["schemas"]
    jsonschema.validate(instance=event["headers"], schema=schemas["CloudEventHeaders"])
    ce_type = event["headers"]["ce_type"]
    if ce_type == "den.llm.inference.completed.v1":
        jsonschema.validate(instance=event["payload"], schema=schemas["LlmInferenceCompletedPayload"])
    else:
        assert ce_type == "den.llm.inference.blocked.v1"
        jsonschema.validate(instance=event["payload"], schema=schemas["LlmInferenceBlockedPayload"])
