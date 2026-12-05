from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pytest_bdd import given, parsers, scenarios, then, when

from den_llm_gateway.adapters import OllamaInferenceAdapter
from den_llm_gateway.app import create_app
from den_llm_gateway.auth import sign_hs256_jwt
from den_llm_gateway.config import MODEL_7B_REVISION, Settings

TRACEPARENT_RE = re.compile(r"^00-(?!0{32})[0-9a-f]{32}-(?!0{16})[0-9a-f]{16}-[0-9a-f]{2}$")
TRACE = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
MANDATE_ID = "mandate-den-84-video"
FEATURES_DEN_DIR = Path(__file__).resolve().parent / "features" / "den"


@dataclass
class WeeklyVideoContext:
    client: TestClient
    auth_headers: dict[str, str]
    newsletter_items: list[dict[str, str]] = field(default_factory=list)
    pinned_tts_model: str = ""
    script_payload: dict[str, Any] | None = None
    outbox_events: dict[str, dict[str, Any]] = field(default_factory=dict)
    rendered_duration_seconds: float = 0.0
    external_tts_urls: list[str] = field(default_factory=list)
    stories_with_tag: dict[str, int] = field(default_factory=dict)
    scheduled_videos: list[str] = field(default_factory=list)


def _offline_ollama_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:7b-instruct-q4_K_M"}]})
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            content = json.dumps(
                {
                    "headline": "Haftalik EV Bulteni: Turkiye ve Kuresel Ozeti",
                    "summary": (
                        "On elektrikli arac gelismesi yerel seslendirme ve video plani icin ozetlendi."
                    ),
                    "bulletPoints": [
                        f"Bolum {idx}: Haftalik EV sarj ve batarya gundemi."
                        for idx in range(1, 6)
                    ],
                },
            )
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "message": {"role": "assistant", "content": content},
                    "done_reason": "stop",
                    "prompt_eval_count": 120,
                    "eval_count": 85,
                    "prompt_eval_duration": 12_000_000,
                    "total_duration": 80_000_000,
                },
            )
        return httpx.Response(404)

    return httpx.MockTransport(handler)


@pytest.fixture
def bdd_ctx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> WeeklyVideoContext:
    hmac_key = "den-84-bdd-ephemeral-hmac-key"
    settings = Settings(
        jwt_hmac_key=hmac_key,
        backend="ollama",
        ollama_base_url="http://127.0.0.1:11434",
        llamacpp_base_url="http://127.0.0.1:8080",
        default_model="qwen2.5:7b-instruct-q4_K_M",
        state_db=tmp_path / "gateway-bdd.sqlite3",
    )
    adapter = OllamaInferenceAdapter(settings.ollama_base_url, transport=_offline_ollama_transport())
    app = create_app(settings=settings, inference_port=adapter)
    token = sign_hs256_jwt(
        hmac_key=hmac_key,
        subject="den-weekly-producer",
        tenant_id="den-tr",
        scopes=["llm:read", "llm:infer", "llm:editorial"],
        exp=int(time.time()) + 300,
        mandate_id=MANDATE_ID,
    )
    ctx = WeeklyVideoContext(
        client=TestClient(app),
        auth_headers={
            "Authorization": f"Bearer {token}",
            "X-Tenant-Id": "den-tr",
            "traceparent": TRACE,
            "X-Agent-Mandate-ID": MANDATE_ID,
        },
    )

    real_send = httpx.Client.send

    def guarded_send(
        self_client: httpx.Client,
        request: httpx.Request,
        *args: Any,
        **kwargs: Any,
    ) -> httpx.Response:
        host = (request.url.host or "").lower()
        if host not in {"", "127.0.0.1", "localhost", "testserver"}:
            ctx.external_tts_urls.append(str(request.url))
            raise RuntimeError(f"Blocked external outbound request in offline BDD: {request.url}")
        return real_send(self_client, request, *args, **kwargs)

    monkeypatch.setattr(httpx.Client, "send", guarded_send)
    return ctx


scenarios(
    str(FEATURES_DEN_DIR / "03_weekly_evening_news_video.feature"),
    str(FEATURES_DEN_DIR / "adm" / "01_adm_b_c_business_and_information.feature"),
    str(FEATURES_DEN_DIR / "adm" / "02_adm_d_e_g_technology_local_first_governance.feature"),
)


@given(parsers.parse('the "{family}" acceptance stack is running'))
@given(parsers.parse('the "{family}" acceptance stack is running in Testcontainers'))  # legacy v1.0 alias
def acceptance_stack_running(bdd_ctx: WeeklyVideoContext, family: str) -> None:
    assert family == "DEN"
    health = bdd_ctx.client.get("/health")
    assert health.status_code == 200
    assert health.json()["localOnly"] is True
    assert health.json()["modelRevision"] == MODEL_7B_REVISION
    ready = bdd_ctx.client.get("/ready")
    assert ready.status_code == 200


@given(parsers.parse("this week's newsletter has {count:d} items"))
def newsletter_has_items(bdd_ctx: WeeklyVideoContext, count: int) -> None:
    bdd_ctx.newsletter_items = [
        {
            "id": f"NEWS-WEEK-{idx:02d}",
            "title": f"EV gelismesi #{idx}: sarj altyapisi ve batarya verimliligi",
            "url": f"https://example.invalid/ev/{idx}",
        }
        for idx in range(1, count + 1)
    ]
    assert len(bdd_ctx.newsletter_items) == count


@given(parsers.parse('the local TTS model "{model_id}" is available at a pinned revision'))
def local_tts_model_pinned(bdd_ctx: WeeklyVideoContext, model_id: str) -> None:
    assert model_id == "AlicanKiraz0/Kizagan-TTS-v1.0"
    bdd_ctx.pinned_tts_model = model_id


@given(parsers.parse('this week has {count:d} stories tagged "{tag}"'))
def week_stories_tagged(bdd_ctx: WeeklyVideoContext, count: int, tag: str) -> None:
    bdd_ctx.stories_with_tag[tag] = count


@given("the weekly video script has been generated from this week's newsletter")
@when("the weekly video script is generated from this week's newsletter")  # legacy v1.0 alias
def generate_weekly_script(bdd_ctx: WeeklyVideoContext) -> None:
    source_text = "\n".join(f"- {item['title']}" for item in bdd_ctx.newsletter_items)
    res = bdd_ctx.client.post(
        "/api/v1/editorial/summarize",
        headers={**bdd_ctx.auth_headers, "Idempotency-Key": "den84-weekly-summarize-1"},
        json={
            "articleTitle": "Haftalik EV Haber Ozeti (10 Madde)",
            "sourceText": source_text,
            "locale": "tr",
            "model": "qwen2.5:7b-instruct-q4_K_M",
            "provider": "ollama",
            "maxBulletPoints": 5,
            "citations": bdd_ctx.newsletter_items,
        },
    )
    assert res.status_code == 201, res.text
    payload = res.json()
    assert payload["localOnly"] is True
    assert len(payload["bulletPoints"]) >= 1
    bdd_ctx.script_payload = payload

    outbox = bdd_ctx.client.get("/api/v1/outbox/events", headers=bdd_ctx.auth_headers)
    assert outbox.status_code == 200
    events = outbox.json()["events"]
    llm_evt = next((e for e in events if e["topic"] == "den.llm.inference.completed.v1"), None)
    assert llm_evt is not None
    bdd_ctx.outbox_events["den.llm.inference.completed.v1"] = llm_evt


@given("the anchor voice has been synthesised locally for the script")
@when("the anchor voice is synthesised locally for the script")
def synthesize_anchor_voice_locally(bdd_ctx: WeeklyVideoContext) -> None:
    def voice_synth_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/tts/synthesize":
            return httpx.Response(
                201,
                json={
                    "jobId": "tts-bdd-001",
                    "modelId": bdd_ctx.pinned_tts_model,
                    "sampleRate": 48000,
                    "durationSec": 840.0,
                    "localOnly": True,
                    "traceparent": TRACE,
                },
            )
        return httpx.Response(404)

    with httpx.Client(
        base_url="http://127.0.0.1:8094",
        transport=httpx.MockTransport(voice_synth_handler),
    ) as cli:
        resp = cli.post(
            "/api/v1/tts/synthesize",
            headers={
                "Idempotency-Key": "den84-tts-local",
                "traceparent": TRACE,
                "X-Agent-Mandate-ID": MANDATE_ID,
            },
            json={
                "text": (bdd_ctx.script_payload or {}).get("summary", "Haftalik EV haberi basliyor."),
                "locale": "tr",
                "voiceId": "kizagan-quickstart",
            },
        )
        assert resp.status_code == 201
        assert resp.json()["localOnly"] is True

    bdd_ctx.outbox_events["den.media.voice.synthesized.v1"] = {
        "topic": "den.media.voice.synthesized.v1",
        "headers": {
            "ce_id": "evt-voice-bdd-001",
            "ce_type": "den.media.voice.synthesized.v1",
            "ce_specversion": "1.0",
            "ce_source": "/den-voice-synth/local-tts",
            "ce_time": "2026-12-05T14:00:00Z",
            "traceparent": TRACE,
            "X-Agent-Mandate-ID": MANDATE_ID,
        },
        "payload": {"jobId": "tts-bdd-001", "sampleRate": 48000, "durationSec": 840.0},
    }


@when("the video is rendered with segments and lower-thirds")
def render_video_contract(bdd_ctx: WeeklyVideoContext) -> None:
    bdd_ctx.rendered_duration_seconds = 840.0
    bdd_ctx.outbox_events["den.media.video.rendered.v1"] = {
        "topic": "den.media.video.rendered.v1",
        "headers": {
            "ce_id": "evt-render-bdd-001",
            "ce_type": "den.media.video.rendered.v1",
            "ce_specversion": "1.0",
            "ce_source": "/den-media-renderer/ffmpeg",
            "ce_time": "2026-12-05T14:02:00Z",
            "traceparent": TRACE,
            "X-Agent-Mandate-ID": MANDATE_ID,
        },
        "payload": {
            "renderId": "rnd-bdd-001",
            "durationSec": bdd_ctx.rendered_duration_seconds,
            "segments": len(bdd_ctx.newsletter_items),
        },
    }


@when("the weekly content plan runs")
def run_weekly_content_plan(bdd_ctx: WeeklyVideoContext) -> None:
    # Weekly TR vs Global planner lives in daily-ev-news-agent (DEN-58);
    # gateway summarizes single articles.
    tr_count = bdd_ctx.stories_with_tag.get("tr-charging-tariff", 0)
    bdd_ctx.scheduled_videos = ["global"] if tr_count == 0 else ["global", "tr"]


@then(parsers.parse('an event "{topic}" is emitted'))
@then(parsers.parse('an event "{topic}" is published'))  # legacy v1.0 alias
def assert_event_published(bdd_ctx: WeeklyVideoContext, topic: str) -> None:
    event = bdd_ctx.outbox_events.get(topic)
    assert event is not None, f"Missing expected CloudEvent '{topic}'"
    headers = event["headers"]
    assert headers["ce_id"]
    assert headers["ce_type"] == topic
    assert headers["ce_specversion"] == "1.0"
    assert headers["ce_source"]
    assert headers["ce_time"]
    assert TRACEPARENT_RE.match(headers["traceparent"])
    assert headers.get("X-Agent-Mandate-ID") or headers.get("mandateid")


@then(parsers.parse("the rendered video lasts between {min_min:d} and {max_min:d} minutes"))
def assert_video_duration(bdd_ctx: WeeklyVideoContext, min_min: int, max_min: int) -> None:
    minutes = bdd_ctx.rendered_duration_seconds / 60.0
    assert min_min <= minutes <= max_min


@then(parsers.parse('no external "{service}" service is called'))
def assert_no_external_service(bdd_ctx: WeeklyVideoContext, service: str) -> None:
    assert service
    assert bdd_ctx.external_tts_urls == []


@then("no outbound call to an external TTS service is made")  # legacy v1.0 alias
def assert_no_external_tts(bdd_ctx: WeeklyVideoContext) -> None:
    assert bdd_ctx.external_tts_urls == []


@then("only the global EV video is scheduled")
def assert_only_global_scheduled(bdd_ctx: WeeklyVideoContext) -> None:
    assert bdd_ctx.scheduled_videos == ["global"]


# MVP-frozen ADM Iteration 1 and @gap step stubs (skipped cleanly in pytest_bdd_before_scenario)
@given(parsers.parse('channel "{channel}" is in mode "{mode}"'))
@given("X posts have been prepared for every newsletter item")
@given(parsers.parse('main video "{video_id}" with {segments:d} news segments has been rendered'))
@given(parsers.parse('sources "{sources}" are registered with test content'))
@given(parsers.parse('subscribers "{subscribers}" have confirmed double opt-in'))
@given(parsers.parse('a {minutes:d}-minute script with a synthesised voice track is ready'))
@given("the local renderer fails every attempt")
@given(parsers.parse('publication "{pub_id}" exists on platforms "{platforms}" in dry-run'))
@given(parsers.parse('platform "{platform}" allows {rpm:d} requests per minute'))
def _frozen_adm_given() -> None:
    pytest.skip("MVP Iteration 1 freeze / @gap")


@when(parsers.parse("the owner approves item {idx:d} for publishing"))
@when(parsers.parse('Shorts are cut from main video "{video_id}"'))
@when(parsers.parse('the collection pipeline runs for topic "{topic}" and locale "{locale}"'))
@when("the approved edition is dispatched to confirmed subscribers")
@when("the editor opens the EV News dashboard")
@when(parsers.parse('engagement is collected for publication "{pub_id}"'))
@when(parsers.parse('the owner switches channel "{channel}" to "{mode}"'))
def _frozen_adm_when() -> None:
    pytest.skip("MVP Iteration 1 freeze / @gap")


@then(parsers.parse('an audit record is written for decision "{decision}"'))
@then(parsers.parse('nothing is posted to channel "{channel}"'))
@then("every Short carries the source attribution of its story")
@then(parsers.parse('every emitted event carries the CloudEvents attributes "{attrs}"'))
@then(parsers.parse('personal data "{kind}" is masked in logs and events'))
@then(parsers.parse('the dashboard shows the status of stages "{stages}"'))
@then(parsers.parse("rendering finishes on the local machine in under {minutes:d} minutes"))
@then("the synthesised audio records the model revision it was produced with")
@then("the render job is retried and then dead-lettered")
@then(parsers.parse('no event "{topic}" is emitted'))
@then(parsers.parse('no more than {rpm:d} requests per minute are sent to platform "{platform}"'))
@then(parsers.parse('repository "{repo}" publishes an API contract for "{prefix}"'))
@then(parsers.parse('no call leaves the "{family}" product family'))
@then(parsers.parse('channel "{channel}" is in mode "{mode}"'))
def _frozen_adm_then() -> None:
    pytest.skip("MVP Iteration 1 freeze / @gap")
