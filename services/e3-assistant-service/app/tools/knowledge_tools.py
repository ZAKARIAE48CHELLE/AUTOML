"""L0 read-only knowledge RAG tools over E1's indexed knowledge base (`knowledge_embeddings`).

Strictly for conceptual questions (statistical tests, assumptions, methodology, platform behavior).
Never mutates state and never executes platform actions.
"""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from ..knowledge_rag import KNOWLEDGE_MAX_PER_DOC, KNOWLEDGE_TOP_K, KnowledgeRAG
from .read_tools import ev
from .registry import Registry, Tool, ToolContext, ToolResult

KnowledgeKind = Literal["all", "documents", "algorithms", "test_cases"]


class SearchKnowledgeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=2, max_length=300, description="Question ou notion à rechercher dans la base de connaissances E1.")
    kind: KnowledgeKind = Field("all", description="Type de source : all, documents, algorithms ou test_cases.")


def _make_search_handler(default_rag: Optional[KnowledgeRAG]):
    def search_knowledge(a: SearchKnowledgeArgs, ctx: ToolContext) -> ToolResult:
        rag = ctx.knowledge_rag if ctx.knowledge_rag is not None else default_rag
        if rag is None:
            rag = KnowledgeRAG(None)
        res = rag.search(a.query, kind=a.kind, top_k=KNOWLEDGE_TOP_K, max_per_doc=KNOWLEDGE_MAX_PER_DOC)
        if res.get("unavailable"):
            return ToolResult(
                {
                    "found": False,
                    "unavailable": True,
                    "reason": res.get("reason"),
                    "chunks": [],
                    "message": "La base de connaissances E1 est temporairement indisponible. "
                               "Dis à l'utilisateur que tu ne peux pas vérifier pour le moment et ne réponds pas de mémoire.",
                },
                [ev("rule", "kb:unavailable", "Base de connaissances E1 indisponible")],
            )
        chunks = res.get("chunks") or []
        if not res.get("found") or not chunks:
            return ToolResult(
                {
                    "found": False,
                    "unavailable": False,
                    "chunks": [],
                    "message": "Aucune entrée pertinente dans la base de connaissances. "
                               "Dis à l'utilisateur que tu n'as pas cette information dans ta base de connaissances.",
                },
                [ev("rule", "kb:empty", f"Aucun résultat dans la base de connaissances pour « {a.query[:60]} »")],
            )
        evidence = [ev("rule", f"kb:{c['citation']}", f"{c['name']} (score {c['score']})") for c in chunks]
        return ToolResult(
            {"found": True, "unavailable": False, "n_chunks": len(chunks), "chunks": chunks},
            evidence,
        )

    return search_knowledge


def register_knowledge_tools(reg: Registry, default_rag: Optional[KnowledgeRAG] = None) -> None:
    reg.add(Tool(
        "search_knowledge",
        "Recherche sémantique en lecture seule dans la base de connaissances E1 (documents, algorithmes, tests statistiques, "
        "hypothèses et limites). À utiliser pour expliquer « pourquoi / quel test / comment choisir » — jamais pour agir.",
        SearchKnowledgeArgs,
        "L0",
        "E3",
        _make_search_handler(default_rag),
    ))
