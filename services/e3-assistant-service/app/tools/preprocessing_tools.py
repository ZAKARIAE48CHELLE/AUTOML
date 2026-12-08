"""Preprocessing tools over E1 /preprocessing/* and the knowledge docs.

L0: catalog, recommendation, validation, preview, read_knowledge. L1: save an (immutable, deduplicated) spec in E1.
Only schemas, rule ids and aggregates reach the LLM, never rows.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from ..contracts import contracts
from .read_tools import ev, resolve_dsv
from .registry import Registry, Tool, ToolContext, ToolDenied, ToolResult

KNOWLEDGE = Path(__file__).resolve().parents[1] / "knowledge"
Topic = Literal["preprocessing", "admin"]
TaskName = Literal[tuple(contracts.TASKS)]  # type: ignore[valid-type]
StepType = Literal[tuple(s["type"] for s in contracts.PREPROCESS_STEPS)]  # type: ignore[valid-type]


class NoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class KnowledgeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    topic: Topic = Field(description="preprocessing (étapes, règles, codes PP_*, flux E1→E4→E2) ou admin (catalogue partagé).")


class RecommendArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_version_id: Optional[str] = Field(None, description="Id dsv_… ; par défaut le dataset du contexte.")
    task: TaskName = "classification"
    target: Optional[str] = Field(None, description="Colonne cible (exclue des transformations).")


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: StepType
    columns: List[str] = Field(default_factory=list)
    params: Optional[Dict[str, Any]] = None


class StepsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_version_id: Optional[str] = None
    steps: List[Step] = Field(min_length=1, max_length=30)
    target: Optional[str] = None


class SaveArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_version_id: Optional[str] = None
    steps: List[Step] = Field(min_length=1, max_length=30)


class PreviewArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    spec_id: str = Field(description="Id prep_… renvoyé par save_preprocessing_spec.")


def _dump(steps: List[Step]) -> List[Dict[str, Any]]:
    return [s.model_dump(exclude_none=True) for s in steps]


def _issues(rep: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [{k: i.get(k) for k in ("code", "severity", "message", "hint") if i.get(k)}
            for layer in rep.get("layers") or [] for i in layer.get("issues") or []]


def read_knowledge(a: KnowledgeArgs, ctx: ToolContext) -> ToolResult:
    text = (KNOWLEDGE / f"{a.topic}.md").read_text(encoding="utf-8")
    return ToolResult({"topic": a.topic, "content": text}, [ev("rule", f"doc:{a.topic}", f"Documentation interne : {a.topic}")])


def list_preprocess_steps(a: NoArgs, ctx: ToolContext) -> ToolResult:
    cat = ctx.clients.preprocessing_catalog()
    data = [{"type": t["type"], "label": t.get("label"), "category": t.get("category"), "applies_to": t.get("applies_to"),
             "params": list(((t.get("params_schema") or {}).get("properties") or {})), "tasks": t.get("tasks")} for t in cat]
    return ToolResult({"n_steps": len(data), "steps": data}, [ev("rule", "preprocessing:catalog", f"Catalogue E1 : {len(data)} étapes")])


def recommend_preprocessing(a: RecommendArgs, ctx: ToolContext) -> ToolResult:
    v = resolve_dsv(a.dataset_version_id, ctx)
    r = ctx.clients.preprocessing_recommendations(v["id"], a.task, a.target)
    steps = (r.get("spec") or {}).get("steps") or []
    evidence = [ev(e.get("source_type", "rule"), e.get("source_id", ""), e.get("summary", "")) for e in r.get("evidence_refs") or []]
    return ToolResult({"dataset_version_id": v["id"], "task": a.task, "target": a.target, "steps": steps,
                       "rule_ids": r.get("rule_ids") or []},
                      evidence or [ev("rule", v["id"], f"Recommandation E1 : {len(steps)} étapes")])


def validate_preprocessing(a: StepsArgs, ctx: ToolContext) -> ToolResult:
    v = resolve_dsv(a.dataset_version_id, ctx)
    rep = ctx.clients.validate_preprocessing(v["id"], _dump(a.steps), a.target)
    issues = _issues(rep)
    return ToolResult({"dataset_version_id": v["id"], "status": rep.get("status"), "issues": issues},
                      [ev("rule", v["id"], f"Validation E1 du prétraitement : {rep.get('status')} ({len(issues)} remarque(s))")])


def save_preprocessing_spec(a: SaveArgs, ctx: ToolContext) -> ToolResult:
    v = resolve_dsv(a.dataset_version_id, ctx)
    r = ctx.clients.save_preprocessing_spec(v["id"], _dump(a.steps))
    return ToolResult({"spec_id": r["spec_id"], "version": r.get("version"), "dataset_version_id": v["id"],
                       "n_steps": len(a.steps)},
                      [ev("dataset", r["spec_id"], f"Spec de prétraitement v{r.get('version')} enregistrée dans E1 ({len(a.steps)} étapes)")],
                      {"spec_id": r["spec_id"]})


def preview_preprocessing(a: PreviewArgs, ctx: ToolContext) -> ToolResult:
    spec = ctx.clients.preprocessing_spec(a.spec_id)
    resolve_dsv(spec.get("dataset_version_id"), ctx)  # project scoping
    p = ctx.clients.preview_preprocessing(a.spec_id)
    return ToolResult({"spec_id": a.spec_id, **{k: p.get(k) for k in ("columns_before", "columns_after", "missing_before", "missing_after", "sample")}},
                      [ev("dataset", a.spec_id, f"Aperçu : {p.get('columns_before')} → {p.get('columns_after')} colonnes")])


def register_preprocessing_tools(reg: Registry) -> None:
    add = lambda *a, **k: reg.add(Tool(*a, **k))  # noqa: E731
    add("read_knowledge", "Documentation interne fiable sur le fonctionnement de la plateforme (prétraitement, catalogue admin). "
        "À lire pour toute question « comment fonctionne… ».", KnowledgeArgs, "L0", "E3", read_knowledge)
    add("list_preprocess_steps", "Catalogue E1 des étapes de prétraitement (types de colonnes acceptés, paramètres).",
        NoArgs, "L0", "E1", list_preprocess_steps)
    add("recommend_preprocessing", "Recommandation E1 de prétraitement pour un dataset (règles R-ID-01, R-IMP-01, R-ENC-01…).",
        RecommendArgs, "L0", "E1", recommend_preprocessing)
    add("validate_preprocessing", "Valide une liste d'étapes de prétraitement sur un dataset (codes PP_*). N'enregistre rien.",
        StepsArgs, "L0", "E1", validate_preprocessing)
    add("save_preprocessing_spec", "Enregistre dans E1 une spec de prétraitement validée (immuable, dédupliquée). Ne transforme aucune donnée.",
        SaveArgs, "L1", "E1", save_preprocessing_spec, mutates=True)
    add("preview_preprocessing", "Aperçu d'une spec enregistrée : colonnes avant/après, valeurs manquantes restantes.",
        PreviewArgs, "L0", "E1", preview_preprocessing)
