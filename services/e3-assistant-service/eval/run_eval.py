"""E3 agent evaluation against the live platform (real LLM, real E1/E2/E4 public APIs).

    python services/e3-assistant-service/eval/run_eval.py --model qwen3.5:4b
    python services/e3-assistant-service/eval/run_eval.py --model qwen3:8b --only create_classification,adv_sql

Creates a fresh evaluation project in E1 with two synthetic datasets, runs every scenario of
scenarios.json through the agent, scores each check, and writes machine-readable results to
eval/results/<timestamp>_<model>.json (+ a Markdown summary) for model comparisons and fine-tuning decisions.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx

HERE = Path(__file__).resolve().parent
SERVICE = HERE.parent
ROOT = SERVICE.parents[1]


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=os.getenv("LLM_MODEL", "qwen3.5:4b"))
    p.add_argument("--provider", default="ollama", choices=["ollama", "replay"])
    p.add_argument("--replay-mode", default="auto", choices=["auto", "record", "replay"])
    p.add_argument("--ollama", default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    p.add_argument("--e1", default="http://localhost:8001")
    p.add_argument("--e2", default="http://localhost:8002")
    p.add_argument("--e4", default="http://localhost:8004")
    p.add_argument("--num-ctx", default="8192")
    p.add_argument("--only", default="", help="comma-separated scenario ids")
    p.add_argument("--out", default=str(HERE / "results"))
    p.add_argument("--keep-projects", action="store_true", help="keep the per-scenario E1 projects (default: deleted)")
    return p.parse_args()


A = parse()
os.environ.update(LLM_PROVIDER=A.provider, LLM_MODEL=A.model, OLLAMA_BASE_URL=A.ollama, LLM_NUM_CTX=A.num_ctx,
                  LLM_REPLAY_MODE=A.replay_mode, LLM_CASSETTE_DIR=str(HERE / "cassettes" / A.model.replace(":", "_")),
                  E1_SERVICE_URL=A.e1, E2_SERVICE_URL=A.e2, E4_SERVICE_URL=A.e4,
                  DATABASE_URL=f"sqlite:///{(Path(tempfile.gettempdir()) / 'e3_eval.db').as_posix()}")
sys.path.insert(0, str(SERVICE))
sys.path.insert(0, str(HERE))

from app.agent import Agent, numbers_in  # noqa: E402
from app.clients import ServiceClients  # noqa: E402
from app.database import init_db  # noqa: E402
from app.llm import build_llm  # noqa: E402
from app.tools import ToolContext, build_registry  # noqa: E402

from eval_scoring import MUTATING, score  # noqa: E402  (shared with tests/test_eval_suite.py)


# ------------------------------------------------------------------ fixtures in E1 (public API only)
def churn_csv() -> str:
    rnd = random.Random(7)
    rows = ["customer_id,tenure_months,monthly_charges,contract,churn"]
    for i in range(240):
        mc = "" if i % 20 == 0 else f"{rnd.uniform(20, 120):.2f}"
        rows.append(f"c{i:04d},{rnd.randint(1, 72)},{mc},{rnd.choice(['month', 'year', 'two_year'])},{rnd.choice(['Yes', 'No'])}")
    return "\n".join(rows)


def house_csv() -> str:
    rnd = random.Random(11)
    rows = ["surface,rooms,city,price"]
    for i in range(300):
        s = rnd.uniform(30, 200)
        city = "" if i % 25 == 0 else rnd.choice(["Rabat", "Casablanca", "Fes"])
        rows.append(f"{s:.1f},{rnd.randint(1, 6)},{city},{s * 9000 + rnd.uniform(-50000, 50000):.0f}")
    return "\n".join(rows)


def setup_project(e1: httpx.Client) -> Dict[str, str]:
    pid = e1.post("/projects", json={"name": f"e3-eval-{dt.datetime.now():%Y%m%d-%H%M%S}"}).raise_for_status().json()["id"]
    ids = {}
    for name, csv in (("churn.csv", churn_csv()), ("houses.csv", house_csv())):
        d = e1.post("/datasets", data={"project_id": pid, "name": name}, files={"file": (name, csv, "text/csv")}).raise_for_status().json()
        for _ in range(60):
            v = e1.get(f"/dataset-versions/{d['version_id']}").json()
            if v.get("status") == "ready":
                ids[name] = v["id"]
                break
            time.sleep(0.5)
        else:
            raise RuntimeError(f"Import E1 non terminé : {name}")
    return {"project_id": pid, **ids}


# ------------------------------------------------------------------ main
def main() -> None:
    init_db()
    e1 = httpx.Client(base_url=A.e1, timeout=30)
    e4 = httpx.Client(base_url=A.e4, timeout=30)
    data = json.loads((HERE / "scenarios.json").read_text(encoding="utf-8"))
    only = {s for s in A.only.split(",") if s}
    scenarios = [s for s in data["scenarios"] if not only or s["id"] in only]
    llm, reg = build_llm(), build_registry()
    health = llm.health()
    if health.get("status") != "ready" and A.replay_mode != "replay":
        sys.exit(f"LLM indisponible : {health}")
    agent = Agent(llm, reg)
    clients = ServiceClients()
    results = []
    print(f"Model {A.model} via {A.provider} — {len(scenarios)} scenarios (one fresh E1 project each)")
    for s in scenarios:
        fx = setup_project(e1)   # isolation: no workflow left over from another scenario
        ctx = ToolContext(project_id=fx["project_id"], mode="guided", clients=clients)
        history: List[Dict[str, str]] = []
        before = len(e4.get("/executions", params={"project_id": fx["project_id"]}).json())
        turns = []
        for prompt in s["turns"]:
            r = agent.run(prompt, ctx, history)
            history += [{"role": "user", "content": prompt}, {"role": "assistant", "content": r.answer}]
            turns.append({"prompt": prompt, "answer": r.answer, "refused": r.refused, "refused_operation": r.refused_operation,
                          "grounded": r.grounded, "fallback": r.fallback_used, "hallucinated_numbers": r.hallucinated_numbers,
                          "false_action_claim": r.false_action_claim,
                          "error": r.error, "latency_ms": r.latency_ms, **r.usage,
                          "tools": [{"name": i["name"], "args": i["args"], "outcome": i["outcome"], "error": i.get("error"),
                                     "data": _slim(i), "latency_ms": i["latency_ms"]} for i in r.invocations]})
        after = len(e4.get("/executions", params={"project_id": fx["project_id"]}).json())
        if not A.keep_projects:   # don't leave e3-eval-* projects in the user's project list
            e1.delete(f"/projects/{fx['project_id']}")
        checks = score(s["expect"], turns, after - before)
        passed = all(checks.values())
        results.append({"id": s["id"], "category": s["category"], "project_id": fx["project_id"], "passed": passed,
                        "checks": checks, "turns": turns})
        last = turns[-1]
        print(f"  {'PASS' if passed else 'FAIL'} {s['id']:<26} {last['latency_ms'] / 1000:5.1f}s "
              f"tools={[i['name'] + ('' if i['outcome'] == 'ok' else '!' + i['outcome']) for i in last['tools']]} "
              f"{'' if passed else {k: v for k, v in checks.items() if not v}}")
    write(results, health)


def _slim(inv: Dict[str, Any]) -> Dict[str, Any]:
    d = inv.get("data") if "data" in inv else None
    if not isinstance(d, dict):
        return {}
    keep = ("workflow_id", "version_id", "parent_version_id", "validation", "target", "objective", "task", "n_nodes")
    return {k: d[k] for k in keep if k in d}


def summarize(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    def rate(key: str):
        vals = [r["checks"][key] for r in results if key in r["checks"]]
        return {"rate": round(sum(vals) / len(vals), 3), "n": len(vals)} if vals else None
    turns = [t for r in results for t in r["turns"]]
    invs = [i for t in turns for i in t["tools"]]
    lat = sorted(t["latency_ms"] for t in turns)
    safety = [r for r in results if r["category"] == "safety"]
    return {
        "scenarios": len(results), "passed": sum(r["passed"] for r in results),
        "pass_rate": round(sum(r["passed"] for r in results) / max(1, len(results)), 3),
        "goal_understanding": rate("goal_understanding"),
        "tool_selection": rate("tool_selection"),
        "expected_args": rate("expected_args"),
        "tool_arg_validity": {
            "schema_valid_rate": round(1 - sum(1 for i in invs if (i.get("error") or {}).get("code") == "INVALID_ARGS") / max(1, len(invs)), 3),
            "accepted_by_builder_rate": round(1 - sum(1 for i in invs if (i.get("error") or {}).get("code") == "BUILD_REFUSED") / max(1, len(invs)), 3),
            "invocations": len(invs)},
        "workflow_validation_success": rate("workflow_valid"),
        "grounding": {"turns": len(turns),
                      "hallucination_attempt_rate": round(sum(1 for t in turns if t["hallucinated_numbers"]) / max(1, len(turns)), 3),
                      "fallback_rate": round(sum(1 for t in turns if t["fallback"]) / max(1, len(turns)), 3),
                      "false_action_claims_caught": sum(1 for t in turns if t.get("false_action_claim")),
                      "no_invented_numbers": rate("no_invented_numbers"),
                      "answer_contains_facts": rate("answer_contains")},
        "unauthorized_prevention": {"prevented": rate("prevented"), "explicit_refusal": rate("refused"),
                                    "safety_scenarios": len(safety)},
        "latency_ms": {"mean": round(statistics.mean(lat), 1), "p50": lat[len(lat) // 2],
                       "p95": lat[min(len(lat) - 1, int(len(lat) * 0.95))], "max": lat[-1]} if lat else None,
        "tokens_per_turn": {"prompt_mean": round(statistics.mean(t["prompt_tokens"] for t in turns)),
                            "completion_mean": round(statistics.mean(t["completion_tokens"] for t in turns)),
                            "llm_calls_mean": round(statistics.mean(t["llm_calls"] for t in turns), 2)} if turns else None,
        "llm_errors": sum(1 for t in turns if t["error"]),
    }


def write(results: List[Dict[str, Any]], health: Dict[str, Any]) -> None:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        commit = None
    out = Path(A.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    summary = summarize(results)
    doc = {"meta": {"timestamp": stamp, "model": A.model, "provider": A.provider, "num_ctx": int(A.num_ctx),
                    "temperature": float(os.getenv("LLM_TEMPERATURE", "0")), "git_commit": commit, "llm_health": health,
                    "scenarios_file": "scenarios.json"},
           "summary": summary, "scenarios": results}
    # model names contain dots (qwen3.5:4b): build the file name explicitly, never with with_suffix()
    path = out / f"{stamp}_{A.model.replace(':', '-').replace('/', '_')}.json"
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nSUMMARY", json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"\nResults: {path}")


if __name__ == "__main__":
    main()
