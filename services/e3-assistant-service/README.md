# E3 Agentic AI Assistant Service (`services/e3-assistant-service`)

FastAPI microservice for Developer 3 (Agentic AI and human-in-the-loop governance).
**The AI proposes, the human approves, deterministic engines compute.** E3 never runs training or executions: it reads platform data and creates or edits **draft** workflow versions in E4.

## Responsibilities
- Natural-language chat with a real local LLM (`/assistant/messages`) that uses typed tools over E1, E2 and E4
- Goal parsing (`/assistant/goals/parse`) and plan proposals (`/assistant/proposals`)
- Explanations (`/assistant/explanations`), project modes (`/assistant/mode`), decision audit (`/assistant/audit`), policy matrix (`/policy/matrix`)
- Introspection: `/assistant/tools` (typed tool registry) and `/assistant/llm/status`

## How a chat turn works

```
user message → Agent (app/agent.py)
   loop (≤5 tool calls, ≤10 LLM calls, ≤40k tokens):
     LLM returns JSON constrained to: call_tool(<registered tool + its arg schema>) | answer | refuse
     dispatcher (app/tools/dispatcher.py): allowlist → Pydantic args → policy (L0/L1 only) → project scope
                                           → public HTTP API of E1/E2/E4 → persisted ToolInvocation + audit
   final answer checks: every number must come from a tool result; a failed edit can't be claimed
   → ChatMessage {text, evidence_refs, proposed_actions}
```

| Tool | Class | Service |
|---|---|---|
| `list_datasets`, `get_dataset_schema`, `get_dataset_profile` | L0 | E1 (aggregates only, never rows) |
| `list_models`, `list_experiments`, `get_experiment` | L0 | E2 |
| `list_node_types`, `list_workflows`, `get_workflow` | L0 | E4 |
| `create_workflow`, `add_preprocessing_step`, `add_training_model`, `connect_nodes`, `validate_workflow` | L1 | E4 (new draft version + E4 validation; nothing executes) |

Workflow specs are built by deterministic code (`app/workflow_builder.py`) from the shared catalog (`packages/contracts`): same `WorkflowSpec`, no second schema. They are checked locally, then validated by E4.

## LLM configuration

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama`, `replay` (Ollama + record/replay) or `fake` |
| `LLM_MODEL` | `qwen3.5:4b` | Q4_K_M, about 3.4 GB of VRAM: fits an 8 GB GPU (RTX 3070) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` (Docker: `http://host.docker.internal:11434`) | Ollama running on the host |
| `LLM_TEMPERATURE` / `LLM_SEED` | `0` / `42` | Deterministic plans |
| `LLM_NUM_CTX` / `LLM_MAX_TOKENS` / `LLM_TIMEOUT_S` | `8192` / `1024` / `120` | Context, output cap, timeout |
| `LLM_KEEP_ALIVE` | `30m` | Keeps the model loaded (a cold load takes about 80 s) |
| `LLM_THINK` | `false` | Qwen "thinking" mode (slow on a laptop GPU) |
| `AGENT_MAX_STEPS` / `AGENT_MAX_LLM_CALLS` / `AGENT_MAX_TOKENS_TURN` | `5` / `10` / `40000` | Per-turn caps |

When the model is unreachable, the chat returns **503 `LLM_UNAVAILABLE`**, and `/health/ready` reports the provider state. Readiness doesn't fail in that case, because the read-only routes keep working.

## Running locally
```bash
ollama pull qwen3.5:4b                       # once
pip install -r requirements.txt
E1_SERVICE_URL=http://localhost:8001 E2_SERVICE_URL=http://localhost:8002 E4_SERVICE_URL=http://localhost:8004 \
  uvicorn app.main:app --host 0.0.0.0 --port 8003 --reload
```
Interactive API documentation: `http://localhost:8003/docs`. In Docker (`docker compose up`), the variables above are already set in `docker-compose.yml`.

## Tests and evaluation
```bash
python -m pytest services/e3-assistant-service/tests          # 64 tests, no GPU or services needed (scripted LLM + fake E1/E2/E4)
python services/e3-assistant-service/eval/run_eval.py --model qwen3.5:4b   # 17 scenarios on the live stack + Ollama
```
Evaluation results are written to `eval/results/*.json`; the ones kept for the record are in [`docs/collaboration-phases/results/`](../../docs/collaboration-phases/results/). The report and the list of teammate dependencies are in [`eval/REPORT.md`](eval/REPORT.md).
