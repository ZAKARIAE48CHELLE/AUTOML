"""Phase 1 — LLMClient: structured outputs, ≤2 repairs, replay determinism, explicit unavailability, caps."""
import json

import httpx
import pytest
from pydantic import BaseModel

from app.config import LLMSettings
from app.llm import (FakeLLM, LLMBudgetExceeded, LLMOutputInvalid, LLMRequest, LLMUnavailable, OllamaClient,
                     ReplayLLM, Usage, call_structured)


class Goal(BaseModel):
    task: str
    target: str


MSGS = [{"role": "user", "content": "Prédire le churn"}]


def test_structured_output_valid_first_try():
    llm = FakeLLM([{"task": "classification", "target": "churn"}])
    usage = Usage()
    g = call_structured(llm, MSGS, Goal, usage=usage)
    assert g == Goal(task="classification", target="churn")
    assert usage.summary()["llm_calls"] == 1 and usage.summary()["repairs"] == 0
    assert llm.requests[0].json_schema["required"] == ["task", "target"]   # schema sent to the provider


def test_structured_output_repaired_with_validation_errors():
    llm = FakeLLM(["not json", {"task": "classification"}, {"task": "classification", "target": "churn"}])
    usage = Usage()
    assert call_structured(llm, MSGS, Goal, usage=usage).target == "churn"
    assert usage.summary()["repairs"] == 2
    assert "target" in llm.requests[2].messages[-1]["content"]           # the error was fed back


def test_structured_output_gives_up_after_two_repairs():
    llm = FakeLLM(["{}", "{}", "{}", {"task": "x", "target": "never reached"}])
    with pytest.raises(LLMOutputInvalid) as e:
        call_structured(llm, MSGS, Goal)
    assert len(e.value.attempts) == 3 and len(llm.script) == 1


def test_markdown_fenced_json_is_accepted():
    llm = FakeLLM(['```json\n{"task": "regression", "target": "price"}\n```'])
    assert call_structured(llm, MSGS, Goal).task == "regression"


def test_budget_cap_stops_the_loop():
    llm = FakeLLM(["{}"] * 10)
    with pytest.raises(LLMBudgetExceeded):
        call_structured(llm, MSGS, Goal, usage=Usage(max_calls=2), max_repairs=5)


def test_replay_is_identical_and_never_calls_the_provider_twice(tmp_path):
    inner = FakeLLM([{"task": "classification", "target": "churn"}])
    rec = ReplayLLM(inner, tmp_path, mode="auto", model="m")
    req = LLMRequest(messages=MSGS, json_schema=Goal.model_json_schema())
    first = rec.complete(req)
    second = rec.complete(req)                       # served from the cassette: the script is empty now
    assert first.text == second.text and second.replayed and rec.hits == 1 and rec.misses == 1
    strict = ReplayLLM(None, tmp_path, mode="replay", model="m")
    assert strict.complete(req).text == first.text
    with pytest.raises(LLMUnavailable):              # unknown request in replay mode: explicit failure
        strict.complete(LLMRequest(messages=[{"role": "user", "content": "autre"}]))


def _ollama(handler) -> OllamaClient:
    s = LLMSettings(provider="ollama", model="qwen3.5:4b", base_url="http://ollama.test")
    return OllamaClient(s, http=httpx.Client(base_url=s.base_url, transport=httpx.MockTransport(handler)))


def test_ollama_request_options_usage_and_latency():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen.update(json.loads(req.content))
        return httpx.Response(200, json={"model": "qwen3.5:4b", "message": {"content": '{"a":1}'},
                                         "prompt_eval_count": 120, "eval_count": 8, "load_duration": 2_000_000})
    res = _ollama(handler).complete(LLMRequest(messages=MSGS, json_schema={"type": "object"}, max_tokens=64))
    assert seen["format"] == {"type": "object"} and seen["think"] is False and seen["stream"] is False
    assert seen["options"]["temperature"] == 0.0 and seen["options"]["num_predict"] == 64
    assert seen["options"]["num_ctx"] == 8192
    assert (res.prompt_tokens, res.completion_tokens, res.load_ms) == (120, 8, 2.0) and res.latency_ms >= 0


def test_ollama_unreachable_is_an_explicit_error():
    def handler(req):
        raise httpx.ConnectError("refused", request=req)
    with pytest.raises(LLMUnavailable, match="injoignable"):
        _ollama(handler).complete(LLMRequest(messages=MSGS))


def test_ollama_missing_model_is_an_explicit_error():
    with pytest.raises(LLMUnavailable, match="ollama pull"):
        _ollama(lambda r: httpx.Response(404, json={"error": "model not found"})).complete(LLMRequest(messages=MSGS))


def test_ollama_health_reports_missing_model():
    h = _ollama(lambda r: httpx.Response(200, json={"models": [{"name": "other:1b", "model": "other:1b"}]})).health()
    assert h["status"] == "unavailable" and "ollama pull" in h["error"]


def _ndjson(*chunks) -> bytes:
    return "".join(json.dumps(c) + "\n" for c in chunks).encode()


def test_ollama_streams_when_the_turn_can_be_stopped():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen.update(json.loads(req.content))
        return httpx.Response(200, content=_ndjson({"message": {"content": '{"a":'}}, {"message": {"content": "1}"}},
                                                   {"message": {"content": ""}, "done": True, "model": "qwen3.5:4b",
                                                    "prompt_eval_count": 50, "eval_count": 4}))
    res = _ollama(handler).complete(LLMRequest(messages=MSGS, should_stop=lambda: False))
    assert seen["stream"] is True
    assert res.text == '{"a":1}' and (res.prompt_tokens, res.completion_tokens) == (50, 4)


def test_ollama_stop_interrupts_generation():
    from app.llm import LLMCancelled
    polls = []

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_ndjson(*[{"message": {"content": "x"}}] * 50, {"done": True}))
    stop_after_two_chunks = lambda: polls.append(1) or len(polls) > 2
    with pytest.raises(LLMCancelled):
        _ollama(handler).complete(LLMRequest(messages=MSGS, should_stop=stop_after_two_chunks))
    assert len(polls) == 3   # the remaining chunks were never read
