"""Single entry point for every tool call: allowlist → typed args → policy → handler → log.

Outcomes: ok | refused (unknown tool, policy, other project) | invalid_args | error (service failure).
Every outcome is persisted (tool_invocations) and refusals also produce a `tool_refused` audit event.
"""
from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Dict, Optional

from pydantic import ValidationError

from .. import audit
from ..clients import ServiceError
from ..policy import assistant_may
from ..workflow_builder import BuildError
from .registry import Registry, ToolContext, ToolDenied

logger = logging.getLogger(__name__)


def _persist(inv: Dict[str, Any], ctx: ToolContext) -> None:
    try:
        from ..database import SessionLocal
        from ..models import ToolInvocationModel
        with SessionLocal() as db:
            db.add(ToolInvocationModel(
                id=inv["id"], project_id=ctx.project_id, turn_id=ctx.turn_id, name=inv["name"],
                operation_class=inv["operation_class"] or "?", args_json=inv["args"],
                authorization_json=inv["authorization"], outcome=inv["outcome"],
                result_json=inv.get("data") if inv["outcome"] == "ok" else inv.get("error"),
                latency_ms=int(inv["latency_ms"])))
            db.commit()
    except Exception as e:  # the audit trail must never break the tool call itself
        logger.warning(f"tool invocation not persisted: {e}")


def dispatch(registry: Registry, name: str, raw_args: Optional[Dict[str, Any]], ctx: ToolContext) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tool = registry.get(name)
    inv: Dict[str, Any] = {"id": f"ti_{uuid.uuid4().hex[:10]}", "name": name, "args": raw_args or {},
                           "operation_class": tool.op_class if tool else None,
                           "authorization": None, "outcome": "error", "evidence": [], "refs": {}}

    def finish(outcome: str, **kw: Any) -> Dict[str, Any]:
        inv.update(outcome=outcome, latency_ms=round((time.perf_counter() - t0) * 1000, 1), **kw)
        if outcome == "refused":
            audit.record(ctx.project_id, "tool_refused", resource_ref=name, outcome="refused",
                         reason=(kw.get("error") or {}).get("message"), request_id=ctx.turn_id)
        elif outcome == "ok" and tool and tool.mutates:
            audit.record(ctx.project_id, "proposal_created" if name == "create_workflow" else "tool_invoked",
                         resource_ref=inv["refs"].get("version_id") or name, request_id=ctx.turn_id)
        _persist(inv, ctx)
        return inv

    if tool is None:
        inv["authorization"] = {"allowed": False, "reason": "Outil inconnu ou non autorisé.", "mode": ctx.mode}
        return finish("refused", error={"code": "TOOL_NOT_ALLOWED",
                                        "message": f"Outil « {name} » inexistant : seuls les outils du registre sont autorisés."})
    if ctx.read_only and tool.op_class != "L0":
        inv["authorization"] = {"allowed": False, "reason": "Explication : lecture seule.", "mode": ctx.mode}
        return finish("refused", error={"code": "READ_ONLY", "message": "Une explication ne lit que les résultats : "
                                                               "aucune création ni exécution."})
    try:
        args = tool.args_model.model_validate(raw_args or {})
    except ValidationError as e:
        return finish("invalid_args", error={"code": "INVALID_ARGS", "message": "Arguments invalides.",
                                             "details": e.errors(include_url=False, include_context=False)})
    inv["args"] = args.model_dump(mode="json")
    decision = assistant_may(tool.op_class, ctx.mode)
    inv["authorization"] = {"allowed": decision.allowed, "reason": decision.reason, "mode": ctx.mode}
    if decision.allowed and tool.gate:
        decision = tool.gate(ctx)
        inv["authorization"] = {"allowed": decision.allowed, "reason": decision.reason, "mode": ctx.mode}
    if not decision.allowed:
        return finish("refused", error={"code": "POLICY_REFUSED", "message": decision.reason})
    try:
        res = tool.handler(args, ctx)
    except ToolDenied as e:
        inv["authorization"] = {"allowed": False, "reason": str(e), "mode": ctx.mode}
        return finish("refused", error={"code": "FORBIDDEN_SCOPE", "message": str(e)})
    except BuildError as e:   # the requested edit is invalid for this workflow/dataset: never sent to E4
        return finish("invalid_args", error={"code": "BUILD_REFUSED", "message": str(e)})
    except ServiceError as e:
        code = "NOT_FOUND" if e.status == 404 else e.code
        return finish("error", error={"code": code, "message": e.message, "owner": e.owner, "status": e.status})
    inv["evidence"], inv["refs"] = res.evidence, res.refs
    return finish("ok", data=res.data)
