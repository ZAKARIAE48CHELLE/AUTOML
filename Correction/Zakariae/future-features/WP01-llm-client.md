# WP1 — `LLMClient` abstraction (Fake, Replay, Ollama)

| Status | Iteration | Depends on | Acceptance / milestone |
|---|---|---|---|
| ☐ To do | It. 0–1 | — | foundation for A1, I2 |

> Source: [E3 roadmap §6](../E3_ROADMAP.md) · spec `Correction/Zakariae/Etudiant_3_Agentic_AI_v2.docx`

- **Goal:** provider-independent, schema-enforced, replayable LLM calls with caps.
- **How:**
  - `LLMClient.complete(messages, *, schema: type[BaseModel] | None, temperature=0, max_tokens, purpose) -> LLMResult(parsed, raw, tokens_in, tokens_out, latency_ms, cost)`.
  - `FakeLLM(script)`: returns queued responses.
  - `ReplayLLM(inner, cassette_dir, mode="record"|"replay")`: key = SHA-256 of canonical `{model, messages, schema, temperature}`. In replay mode a missing cassette **fails** the test (never calls the network in CI).
  - `OllamaLLM`: `POST {OLLAMA_BASE_URL}/api/chat` with `format=<json schema>` (structured outputs) and `options.temperature=0`.
  - `structured.call_with_repair(schema, ...)`: parse → `model_validate`; on failure, send the validation errors back, **max 2 repairs**, then raise `LLMOutputInvalid`.
  - Caps: `MAX_CALLS_PER_TURN`, `MAX_CALLS_PER_SESSION`, `MAX_TOKENS_PER_SESSION`; raise `BudgetExceeded`.
  - `/health/ready` actually pings the provider.
- **Files:** `app/llm/*`, `app/config.py`, `requirements.txt` (+ `jsonschema`; `ollama` client optional, `httpx` is enough).
- **Done when:** selected by `LLM_PROVIDER=fake|replay|ollama`; every call is logged (purpose, latency, tokens).
- **Tests:** repair succeeds on attempt 2; fails after 2; replay returns identical output; budget cap raises.

## Progress log
- _(date — what was done, PR link)_
