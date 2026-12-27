"""Typed tool registry. The LLM can only *name* one of these tools; anything else is refused.

Each tool declares: a Pydantic argument model (flat, enums from the shared catalog so constrained decoding
keeps the model inside the closed world), its operation class (L0/L1), its owner service, and a handler
that returns compact data plus EvidenceRefs. Handlers only use `ServiceClients` (public HTTP APIs).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Type

from pydantic import BaseModel

from ..clients import ServiceClients


class ToolDenied(Exception):
    """Raised by a handler when the request is outside the caller's project or otherwise not allowed."""


@dataclass
class ToolContext:
    project_id: str
    mode: str
    clients: ServiceClients
    dataset_version_id: Optional[str] = None
    workflow_id: Optional[str] = None
    execution_id: Optional[str] = None   # execution the user is looking at (from the page)
    turn_id: Optional[str] = None
    user_text: Optional[str] = None   # user messages of the conversation (None = no such check, e.g. direct API use)
    recent_replies: Optional[List[str]] = None   # the assistant's last replies, newest first (what "oui" answers)
    user_message: Optional[str] = None    # the user's current message alone
    knowledge_rag: Optional[Any] = None   # KnowledgeRAG instance for search_knowledge (L0 read-only)
    read_only: bool = False   # an explanation request: only L0 (read) tools, in every mode


@dataclass
class ToolResult:
    data: Dict[str, Any]                                   # compact, JSON-safe, shown to the LLM
    evidence: List[Dict[str, str]] = field(default_factory=list)  # EvidenceRef dicts
    refs: Dict[str, str] = field(default_factory=dict)     # ids produced (workflow_id, version_id…)


@dataclass
class Tool:
    name: str
    description: str
    args_model: Type[BaseModel]
    op_class: str
    owner: str
    handler: Callable[[Any, ToolContext], ToolResult]
    mutates: bool = False
    # Extra policy check after assistant_may (e.g. Auto mode and run caps for request_execution).
    gate: Optional[Callable[[ToolContext], Any]] = None

    def args_schema(self) -> Dict[str, Any]:
        return clean_schema(self.args_model.model_json_schema())

    def spec(self) -> Dict[str, Any]:
        return {"name": self.name, "description": self.description, "operation_class": self.op_class,
                "owner": self.owner, "mutates": self.mutates, "args_schema": self.args_schema()}


def clean_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Inline $refs and drop titles: small grammars decode faster and stay valid for llama.cpp."""
    s = copy.deepcopy(schema)
    defs = s.pop("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
            return {k: walk(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node
    return walk(s)


class Registry:
    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def add(self, tool: Tool) -> Tool:
        if tool.op_class not in ("L0", "L1"):
            raise ValueError(f"{tool.name}: the assistant may only own L0/L1 tools (got {tool.op_class}).")
        self._tools[tool.name] = tool
        return tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def names(self) -> List[str]:
        return list(self._tools)

    def all(self) -> List[Tool]:
        return list(self._tools.values())
