"""Goal parsing (WP05): structured LLM extraction validated against the catalog and the dataset schema, with the
historical regex parser as fallback (LLM down, invalid output after repairs, or a field that fails validation).

Every field the LLM returns is checked: task ∈ catalog tasks, target ∈ dataset columns (and written by the user),
metric ∈ the metrics of that task, duration within bounds. A field that fails is taken from the regex instead.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from .contracts import contracts
from .workflow_builder import trainable_metrics
from .llm import LLMClient, call_structured

logger = logging.getLogger(__name__)

TaskName = Literal[tuple(contracts.TASKS)]  # type: ignore[valid-type]
METRIC_RX = (("accuracy", r"accuracy|exactitude"), ("roc_auc", r"\bauc\b"), ("mae", r"\bmae\b"), ("rmse", r"rmse"),
             ("mape", r"mape"), ("ndcg_at_k", r"ndcg"), ("silhouette", r"silhouette"))


class GoalExtraction(BaseModel):
    """What the LLM may return (closed schema, constrained decoding)."""
    model_config = ConfigDict(extra="forbid")
    task: Optional[TaskName] = Field(None, description="Type de problème, seulement s'il est exprimé ou évident.")
    target: Optional[str] = Field(None, description="Nom EXACT de la colonne à prédire, tel qu'écrit par l'utilisateur ; null sinon.")
    primary_metric: Optional[str] = Field(None, description="Identifiant de métrique demandé par l'utilisateur ; null sinon.")
    max_minutes: Optional[int] = Field(None, ge=1, le=1440, description="Durée maximale d'entraînement en minutes ; null sinon.")


# ------------------------------------------------------------------ regex parser (fallback, unchanged behaviour)
def regex_goal(text: str, schema: List[Dict[str, Any]]) -> Dict[str, Any]:
    lower = (text or "").lower()
    mentioned = next((c["name"] for c in schema if c["name"].lower() in lower), None)
    if not mentioned and not schema:
        m = re.search(r"(?:prédire|predire|prévoir|predict|forecast|estimer)\s+(?:le |la |les |l'|the )?([\w-]+)", lower)
        mentioned = m.group(1) if m else None
    task = contracts.detect_task_from_text(text) or (contracts.infer_task(schema, mentioned) if schema else "classification")
    metric = None
    for m_id, rx in METRIC_RX:
        if re.search(rx, lower) and m_id in trainable_metrics(task):
            metric = m_id
    mm = re.search(r"(\d+)\s*min", lower)
    return {"task": task, "target": mentioned, "primary_metric": metric, "max_minutes": int(mm.group(1)) if mm else None}


# ------------------------------------------------------------------ LLM extraction
def _prompt(text: str, schema: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    cols = ", ".join(f"{c['name']} ({c['dtype']})" for c in schema) or "inconnues"
    metrics = sorted({m for t in contracts.TASKS for m in trainable_metrics(t)})
    return [{"role": "system", "content":
             "Tu extrais un objectif de machine learning d'une phrase d'utilisateur. Réponds uniquement en JSON conforme "
             "au schéma. N'invente rien : un champ que l'utilisateur n'exprime pas vaut null.\n"
             f"Tâches possibles : {', '.join(contracts.TASKS)}.\nMétriques possibles : {', '.join(metrics)}.\n"
             f"Colonnes du dataset : {cols}."},
            {"role": "user", "content": text}]


def validated(ex: GoalExtraction, text: str, schema: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Drop every field that does not hold against the catalog and the dataset (None = use the regex value)."""
    out: Dict[str, Any] = {"task": ex.task, "target": None, "primary_metric": None, "max_minutes": ex.max_minutes}
    if ex.target:
        names = {c["name"].lower(): c["name"] for c in schema}
        col = names.get(ex.target.strip().lower()) if schema else ex.target.strip()
        # the target must be written by the user (spec §4: an ambiguous target becomes a question, never a guess)
        if col and re.search(rf"(?<![\w]){re.escape(col)}(?![\w])", text, re.IGNORECASE):
            out["target"] = col
    task = out["task"]
    if ex.primary_metric and task and ex.primary_metric in trainable_metrics(task):
        out["primary_metric"] = ex.primary_metric
    return out


def parse(text: str, schema: List[Dict[str, Any]], llm: Optional[LLMClient]) -> Dict[str, Any]:
    """Merged goal: LLM fields that pass validation, regex for the rest. `parser` says which one decided."""
    rx = regex_goal(text, schema)
    if llm is None:
        return {**rx, "parser": "regex"}
    try:
        ex = call_structured(llm, _prompt(text, schema), GoalExtraction, purpose="goal_parse", max_repairs=1,
                             temperature=0.0, max_tokens=200)
    except Exception as e:   # LLM down, invalid after repairs, cancelled…: the regex parser answers alone
        logger.info(f"goal parsing: LLM extraction unavailable, regex fallback ({e.__class__.__name__}: {e})")
        return {**rx, "parser": "regex"}
    v = validated(ex, text, schema)
    merged = {k: v[k] if v[k] is not None else rx[k] for k in rx}
    if merged["primary_metric"] and merged["primary_metric"] not in trainable_metrics(merged["task"]):
        merged["primary_metric"] = None   # regex metric of another task than the LLM's
    return {**merged, "parser": "llm"}
