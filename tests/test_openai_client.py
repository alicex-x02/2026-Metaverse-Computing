import json
from shutil import copyfile

import httpx2
import pytest
from openai import InternalServerError, OpenAI
from pydantic import BaseModel

from src.agents.openai_client import (
    PROJECT_ROOT,
    GenerationBudget,
    ModelUnavailableError,
    OpenAIClient,
    load_settings,
)
from src.agents.semantic_perception import analyze_photo


class Building(BaseModel):
    material: str


@pytest.fixture
def project(tmp_path, monkeypatch):
    for name in (
        "OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_FALLBACK_MODEL",
        "OPENAI_LIGHT_MODEL", "OPENAI_REASONING_EFFORT",
    ):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "configs").mkdir()
    copyfile(PROJECT_ROOT / "configs/openai.yml", tmp_path / "configs/openai.yml")
    return tmp_path


def sdk_client(handler):
    return OpenAI(
        api_key="offline-test-key", base_url="https://openai.invalid/v1",
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )


def read_log(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_config_precedence_and_independent_agent_overrides(project, monkeypatch):
    (project / ".env").write_text("OPENAI_MODEL=dotenv-model\nOPENAI_REASONING_EFFORT=low\n")
    monkeypatch.setenv("OPENAI_MODEL", "process-model")
    path = project / "configs/openai.yml"
    config = path.read_text()
    config = config.replace("validation: {}", "validation: {model: light}")
    config = config.replace("interior_design: {}", "interior_design: {reasoning_effort: high}")
    path.write_text(config)
    settings = load_settings(project)
    assert settings.resolve("structure_analysis") == ("process-model", "low")
    assert settings.resolve("validation") == (settings.models.light, "low")
    assert settings.resolve("interior_design") == ("process-model", "high")


@pytest.mark.parametrize("structured", [False, True])
def test_responses_request_and_usage(project, structured):
    settings = load_settings(project)
    image_url = "data:image/png;base64,iVBORw0KGgo="

    def handler(request):
        assert request.method == "POST"
        assert request.url.path == "/v1/responses"
        body = json.loads(request.content)
        assert body["model"] == settings.models.default
        assert body["reasoning"] == {"effort": "medium"}
        assert body["max_output_tokens"] == 1024
        assert body["store"] is False
        assert body["service_tier"] == "default"
        content = body["input"][0]["content"]
        assert content[0] == {"type": "input_text", "text": "Describe the building."}
        if structured:
            assert content[1]["image_url"] == image_url
            assert body["text"]["format"]["strict"] is True
        else:
            assert len(content) == 1
        return httpx2.Response(200, json={
            "id": "resp_test", "object": "response", "model": body["model"],
            "status": "completed", "service_tier": "default", "created_at": 0,
            "output": [{
                "id": "msg_test", "type": "message", "role": "assistant", "status": "completed",
                "content": [{
                    "type": "output_text", "annotations": [],
                    "text": '{"material":"stone"}' if structured else "stone",
                }],
            }],
            "usage": {
                "input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100,
                "input_tokens_details": {"cached_tokens": 200, "cache_write_tokens": 100},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        })

    log = project / "usage.jsonl"
    with sdk_client(handler) as sdk:
        result = OpenAIClient(settings, log, client=sdk).generate(
            "structure_analysis", "Describe the building.",
            image_urls=(image_url,) if structured else (), schema=Building if structured else None,
        )
    assert result == (Building(material="stone") if structured else "stone")
    record, = read_log(log)
    assert record["request_count"] == 1
    assert record["input_tokens"] == 1000
    assert record["output_tokens"] == 100
    assert record["elapsed_seconds"] >= 0
    assert record["estimated_cost_usd"] == pytest.approx(0.00267)
    for sensitive in ("offline-test-key", "Describe the building.", image_url):
        assert sensitive not in log.read_text()


@pytest.mark.parametrize("status,code,error", [
    (404, "model_not_found", ModelUnavailableError),
    (500, "server_error", InternalServerError),
])
def test_request_failure_uses_one_attempt(project, status, code, error):
    settings = load_settings(project)
    seen = []

    def handler(request):
        seen.append(json.loads(request.content)["model"])
        return httpx2.Response(status, json={"error": {"code": code, "message": "Offline error"}})

    log = project / "usage.jsonl"
    with sdk_client(handler) as sdk, pytest.raises(error):
        OpenAIClient(settings, log, client=sdk).generate("structure_analysis", "Test")
    assert seen == [settings.models.default]
    record, = read_log(log)
    assert record["status"] == f"http_{status}"
    assert record["estimated_cost_usd"] is None


def test_model_access_only_requests_metadata(project):
    settings = load_settings(project)

    def handler(request):
        assert request.method == "GET"
        assert request.url.path.startswith("/v1/models/")
        model = request.url.path.rsplit("/", 1)[1]
        if model == settings.models.light:
            return httpx2.Response(404, json={"error": {"code": "model_not_found", "message": "Missing"}})
        return httpx2.Response(200, json={"id": model, "object": "model", "created": 0, "owned_by": "test"})

    log = project / "usage.jsonl"
    with sdk_client(handler) as sdk:
        results = OpenAIClient(settings, log, client=sdk).check_models()
    assert results == {
        settings.models.default: "available", settings.models.fallback: "available",
        settings.models.light: "unavailable",
    }
    assert sum(record["request_count"] for record in read_log(log)) == 3


@pytest.mark.parametrize("input_tokens, allowed", [(2552, True), (9000, False)])
def test_semantic_perception_budget_gates_generation(project, input_tokens, allowed):
    observed = []
    observation = {
        "summary": "A dome above a rectangular structure.",
        "parts": [{"name": "dome", "shape": "rounded", "apparent_material": "unknown",
                   "visual_evidence": "A curved silhouette", "confidence": "high"}],
        "background": [], "uncertainties": ["Interior hidden"],
    }

    def handler(request):
        body = json.loads(request.content)
        assert body["input"][0]["content"][1] == {
            "type": "input_image", "image_url": "data:image/jpeg;base64,anBlZw==", "detail": "high",
        }
        assert body["text"]["format"]["strict"] is True
        assert body["text"]["format"]["schema"]["additionalProperties"] is False
        observed.append(request.url.path)
        if request.url.path.endswith("input_tokens"):
            return httpx2.Response(200, json={"object": "response.input_tokens", "input_tokens": input_tokens})
        assert body["max_output_tokens"] == 1600
        assert body["store"] is False
        return httpx2.Response(200, json={
            "id": "resp_test", "object": "response", "model": body["model"],
            "status": "completed", "service_tier": "default", "created_at": 0,
            "output": [{"id": "msg_test", "type": "message", "role": "assistant", "status": "completed",
                        "content": [{"type": "output_text", "annotations": [], "text": json.dumps(observation)}]}],
            "usage": {"input_tokens": input_tokens, "output_tokens": 120, "total_tokens": input_tokens + 120,
                      "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                      "output_tokens_details": {"reasoning_tokens": 12}},
        })

    log = project / "usage.jsonl"
    with sdk_client(handler) as sdk:
        client = OpenAIClient(load_settings(project), log, client=sdk)
        if allowed:
            assert analyze_photo(client, b"jpeg").model_dump() == observation
        else:
            with pytest.raises(ValueError, match="exceed the generation budget"):
                analyze_photo(client, b"jpeg")
    assert observed == ["/v1/responses/input_tokens"] + (["/v1/responses"] if allowed else [])
    preflight, *generations = read_log(log)
    assert preflight["input_tokens"] == input_tokens
    assert preflight["status"] == ("allowed" if allowed else "budget_exceeded")
    if allowed:
        assert generations[0]["estimated_cost_usd"] == pytest.approx(input_tokens * 2e-6 + 120 * 10e-6)


def test_native_function_call_is_counted_and_decoded(project):
    spec = {"type": "function", "name": "list_regions", "parameters": {"type": "object", "properties": {}},
            "strict": False}

    def handler(request):
        body = json.loads(request.content)
        assert body["tools"] == [spec]
        if request.url.path.endswith("input_tokens"):
            return httpx2.Response(200, json={"object": "response.input_tokens", "input_tokens": 40})
        assert body["store"] is False
        return httpx2.Response(200, json={
            "id": "resp_function", "object": "response", "model": body["model"],
            "status": "completed", "output": [{"type": "function_call", "id": "fc_test", "call_id": "call_test",
                                              "name": "list_regions", "arguments": "{}"}],
        })

    log = project / "usage.jsonl"
    with sdk_client(handler) as sdk:
        client = OpenAIClient(load_settings(project), log, client=sdk)
        assert client.tool_turn("structure_analysis", "Inspect regions.", [spec], GenerationBudget(4096, 0.1)) == [
            {"name": "list_regions", "arguments": {}},
        ]
    assert [entry["endpoint"] for entry in read_log(log)] == ["responses.input_tokens.count", "responses"]
