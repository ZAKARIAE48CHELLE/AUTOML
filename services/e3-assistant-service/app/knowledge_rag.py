"""Knowledge RAG index over E1's read-only knowledge base (`documents`, `algorithms`, `test_cases`).

Follows the same embedding pattern as `app/memory.py` (Ollama `nomic-embed-text`, JSON vector column in
E3's Postgres database, Python cosine similarity, no pgvector), kept strictly in its own table
`knowledge_embeddings`.

Design guarantees:
- E3 never touches E1's database directly: sync reads via `ServiceClients` (`/knowledge/documents` and
  `/knowledge/algorithms`).
- Embeddings use nomic-embed-text task prefixes (`search_document: ` / `search_query: `) on clean chunk
  bodies WITHOUT shared `[Document: ...]` boilerplate headers (kept strictly as metadata/citations).
- Every chunk of every document is indexed (no chunk cap at index time). Result caps (max 2 chunks per
  document, max 3 chunks total) are enforced strictly at search time.
- Hybrid ranking: cosine threshold gate (`KNOWLEDGE_MIN_SCORE`) followed by pure-Python BM25 + cosine
  Reciprocal Rank Fusion (RRF, k=60).
- Incremental sync uses SHA-256 `content_hash` (E1 KB tables have no `updated_at` column): unchanged
  chunks are skipped, modified chunks are re-embedded, deleted chunks are pruned (`force=True` re-embeds all).
- Fail-closed search: if the embedder is disabled/unreachable or the index is empty, `search()` returns
  `found=False, unavailable=True` so the assistant never falls back to guessing from memory.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import logging
import math
import os
import re
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import JSON, Column, DateTime, Integer, String, Text, func

from .database import Base, SessionLocal
from .memory import DOC, EMBED_MODEL, QUERY, Embedder, _utcnow, cosine

logger = logging.getLogger(__name__)

KNOWLEDGE_TOP_K = int(os.getenv("KNOWLEDGE_TOP_K", "3"))
KNOWLEDGE_MAX_PER_DOC = int(os.getenv("KNOWLEDGE_MAX_PER_DOC", "2"))
KNOWLEDGE_MIN_SCORE = float(os.getenv("KNOWLEDGE_MIN_SCORE", "0.67"))  # calibrated on live nomic-embed-text: relevant >= 0.701, unknown/negatives <= 0.646
KNOWLEDGE_RESCUE_MIN_COS = float(os.getenv("KNOWLEDGE_RESCUE_MIN_COS", "0.60"))
KNOWLEDGE_RESCUE_MIN_BM25 = float(os.getenv("KNOWLEDGE_RESCUE_MIN_BM25", "5.0"))
KNOWLEDGE_RESCUE_MIN_IDF = float(os.getenv("KNOWLEDGE_RESCUE_MIN_IDF", "2.0"))
CHUNK_MAX_CHARS = 1000
CHUNK_OVERLAP = 120
EXCERPT_CHARS = 900
RRF_K = 60

_HEADING_RE = re.compile(r"(?m)^(#{1,3})\s+(.+?)\s*$")
_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")

# High-frequency French/English stopwords excluded from BM25 so lexical matching focuses on domain terms.
_STOPWORDS = frozenset({
    "le", "la", "les", "de", "du", "des", "un", "une", "et", "ou", "en", "au", "aux", "ce", "cet", "cette", "ces",
    "pour", "par", "sur", "dans", "avec", "sans", "sous", "entre", "vers", "chez", "est", "sont", "etre", "ete",
    "que", "qui", "quoi", "dont", "quel", "quelle", "quels", "quelles", "pas", "ne", "non", "plus", "moins",
    "si", "se", "sa", "son", "ses", "mon", "ma", "mes", "ton", "ta", "tes", "notre", "votre", "leur", "leurs",
    "il", "elle", "ils", "elles", "on", "nous", "vous", "je", "tu", "faire", "fait", "comment", "pourquoi",
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were", "what", "which", "how", "why",
})


class KnowledgeEmbeddingModel(Base):
    __tablename__ = "knowledge_embeddings"

    chunk_id = Column(String(128), primary_key=True)
    source_table = Column(String(32), index=True, nullable=False)
    source_id = Column(String(64), index=True, nullable=False)
    chunk_index = Column(Integer, nullable=False, default=0)
    name = Column(String(255), index=True, nullable=False)
    category = Column(String(128), index=True, nullable=True)
    text = Column(Text, nullable=False)
    content_hash = Column(String(64), nullable=False)
    source_updated_at = Column(DateTime, nullable=True)
    vector = Column(JSON, nullable=False)
    model = Column(String(64), nullable=False)
    indexed_at = Column(DateTime, default=_utcnow)


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _tokenize(text: str) -> List[str]:
    folded = "".join(c for c in unicodedata.normalize("NFKD", text or "") if not unicodedata.combining(c)).lower()
    return [t for t in _TOKEN_RE.findall(folded) if t not in _STOPWORDS]


def bm25_with_rare_hits(query: str, corpus_texts: List[str], k1: float = 1.5, b: float = 0.75,
                        rare_idf: float = KNOWLEDGE_RESCUE_MIN_IDF) -> Tuple[List[float], List[bool]]:
    """Pure-Python Okapi BM25 returning `(scores, has_rare_term_match)` per document."""
    q_terms = _tokenize(query)
    n_docs = len(corpus_texts)
    if not q_terms or n_docs == 0:
        return [0.0] * n_docs, [False] * n_docs

    docs_toks = [_tokenize(t) for t in corpus_texts]
    doc_lens = [len(toks) for toks in docs_toks]
    avgdl = (sum(doc_lens) / n_docs) or 1.0

    q_set = set(q_terms)
    df: Dict[str, int] = {t: 0 for t in q_set}
    tfs: List[Counter] = []
    for toks in docs_toks:
        c = Counter(toks)
        tfs.append(c)
        for t in q_set:
            if c.get(t, 0) > 0:
                df[t] += 1

    idf: Dict[str, float] = {
        t: math.log(1.0 + (n_docs - df[t] + 0.5) / (df[t] + 0.5))
        for t in q_set
    }
    # Rare terms: high IDF (e.g. Kruskal, Wallis, Shapiro, Wilk, ANOVA, XGBoost) — in tiny corpora (<10 docs),
    # fall back to terms appearing in at most half the corpus so unit tests behave identically to production.
    eff_idf = rare_idf if n_docs >= 10 else min(rare_idf, math.log(1.0 + (n_docs - 1 + 0.5) / 1.5))

    scores: List[float] = []
    rare_hits: List[bool] = []
    for c, dl in zip(tfs, doc_lens):
        s = 0.0
        has_rare = False
        for t in q_terms:
            f = c.get(t, 0)
            if f > 0:
                denom = f + k1 * (1.0 - b + b * (dl / avgdl))
                s += idf[t] * (f * (k1 + 1.0)) / denom
                if idf[t] >= eff_idf:
                    has_rare = True
        scores.append(s)
        rare_hits.append(has_rare)
    return scores, rare_hits


def bm25_scores(query: str, corpus_texts: List[str], k1: float = 1.5, b: float = 0.75) -> List[float]:
    """Pure-Python Okapi BM25 over a list of documents."""
    return bm25_with_rare_hits(query, corpus_texts, k1=k1, b=b)[0]


def _parse_dt(value: Any) -> Optional[datetime.datetime]:
    if isinstance(value, datetime.datetime):
        return value.replace(tzinfo=None)
    if isinstance(value, str) and value.strip():
        try:
            dt = datetime.datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
            return dt.astimezone(datetime.timezone.utc).replace(tzinfo=None) if dt.tzinfo else dt
        except ValueError:
            return None
    return None


def _split_long_text(text: str, max_chars: int = CHUNK_MAX_CHARS, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split a long section on paragraph/sentence/word boundaries with overlap."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            cut = -1
            for sep in ("\n\n", "\n", ". ", " "):
                pos = text.rfind(sep, start + max_chars // 2, end)
                if pos != -1:
                    cut = pos + len(sep)
                    break
            if cut != -1:
                end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_document(doc: Dict[str, Any], max_chars: int = CHUNK_MAX_CHARS, overlap: int = CHUNK_OVERLAP) -> List[Dict[str, Any]]:
    """Split one E1 document into heading-aware chunks. Every chunk is kept (no index-time cap).

    Embeds clean section body only (no shared `[Document: ...]` header boilerplate); title and category
    stay in metadata/citation fields.
    """
    doc_id = str(doc["id"])
    title = (doc.get("title") or f"Document {doc_id}").strip()
    category = (doc.get("category") or "").strip() or None
    content = (doc.get("content") or "").strip()
    updated_at = _parse_dt(doc.get("updated_at") or doc.get("created_at"))
    if not content:
        return []

    matches = list(_HEADING_RE.finditer(content))
    sections: List[Tuple[str, str]] = []
    if not matches:
        sections.append(("", content))
    else:
        if matches[0].start() > 0:
            intro = content[:matches[0].start()].strip()
            if intro:
                sections.append(("", intro))
        for idx, m in enumerate(matches):
            heading = m.group(2).strip()
            body_start = m.end()
            body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(content)
            body = content[body_start:body_end].strip()
            if body:
                sections.append((heading, body))
            elif not sections:
                sections.append((heading, heading))

    out: List[Dict[str, Any]] = []
    chunk_index = 0
    for heading, body in sections:
        lead = f"{heading}\n" if heading else ""
        budget = max(200, max_chars - len(lead))
        for part in _split_long_text(body, max_chars=budget, overlap=min(overlap, budget // 4)):
            clean_body = (lead + part).strip()
            out.append({
                "chunk_id": f"documents:{doc_id}:{chunk_index}",
                "source_table": "documents",
                "source_id": doc_id,
                "chunk_index": chunk_index,
                "name": title[:255],
                "category": category[:128] if category else None,
                "text": clean_body,
                "content_hash": _content_hash(clean_body),
                "source_updated_at": updated_at,
            })
            chunk_index += 1
    return out


def _compact_json(v: Any, limit: int = 240) -> str:
    try:
        s = json.dumps(v, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        s = str(v)
    return s if len(s) <= limit else s[:limit] + "…"


def build_knowledge_chunks(documents: List[Dict[str, Any]], algorithms: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Render all E1 documents, algorithms, and test_cases into clean indexable chunks."""
    chunks: List[Dict[str, Any]] = []

    for doc in documents or []:
        chunks.extend(chunk_document(doc))

    for algo in algorithms or []:
        algo_id = str(algo["id"])
        name = (algo.get("name") or f"Algorithme {algo_id}").strip()
        category = (algo.get("category") or "").strip() or None
        lines = [name]
        if algo.get("description"):
            lines.append(str(algo["description"]).strip())
        if algo.get("formula"):
            lines.append(f"Formule : {algo['formula']}")
        if algo.get("assumptions"):
            lines.append(f"Hypothèses : {algo['assumptions']}")
        if algo.get("limitations"):
            lines.append(f"Limites : {algo['limitations']}")
        if algo.get("implementation_status"):
            lines.append(f"Statut : {algo['implementation_status']}")
        text = "\n".join(lines).strip()
        chunks.append({
            "chunk_id": f"algorithms:{algo_id}:0",
            "source_table": "algorithms",
            "source_id": algo_id,
            "chunk_index": 0,
            "name": name[:255],
            "category": category[:128] if category else None,
            "text": text,
            "content_hash": _content_hash(text),
            "source_updated_at": _parse_dt(algo.get("updated_at") or algo.get("created_at")),
        })

        for tc in algo.get("test_cases") or []:
            tc_id = str(tc["id"])
            tc_name = (tc.get("test_name") or f"Test {tc_id}").strip()
            label = f"{name} — {tc_name}"
            tc_lines = [label]
            if tc.get("test_category"):
                tc_lines.append(f"Type : {tc['test_category']} | Difficulté : {tc.get('difficulty') or 'normal'}")
            if tc.get("reference_source"):
                tc_lines.append(f"Référence : {tc['reference_source']}")
            if tc.get("input_data") is not None:
                tc_lines.append(f"Entrée : {_compact_json(tc['input_data'])}")
            if tc.get("expected_result") is not None:
                tc_lines.append(f"Résultat attendu : {_compact_json(tc['expected_result'])}")
            tc_text = "\n".join(tc_lines).strip()
            chunks.append({
                "chunk_id": f"test_cases:{tc_id}:0",
                "source_table": "test_cases",
                "source_id": tc_id,
                "chunk_index": 0,
                "name": label[:255],
                "category": category[:128] if category else None,
                "text": tc_text,
                "content_hash": _content_hash(tc_text),
                "source_updated_at": _parse_dt(tc.get("updated_at") or tc.get("created_at")),
            })

    return chunks


class KnowledgeRAG:
    def __init__(self, embedder: Optional[Embedder], model: str = EMBED_MODEL, min_score: float = KNOWLEDGE_MIN_SCORE):
        self.embedder = embedder
        self.model = model
        self.min_score = min_score

    # -------------------------------------------------------------- sync
    def sync(self, clients: Any, batch: int = 32, force: bool = False) -> Dict[str, Any]:
        """Incrementally index E1 documents, algorithms, and test_cases (`force=True` re-embeds all). Never raises."""
        if self.embedder is None:
            return {"status": "disabled", "indexed": 0, "skipped": 0, "deleted": 0, "total": 0, "model": self.model}

        try:
            docs = clients.knowledge_documents()
            algos = clients.knowledge_algorithms()
        except Exception as e:
            logger.warning(f"knowledge sync skipped (E1 unreachable): {e}")
            return {"status": "unavailable", "reason": str(e), "indexed": 0, "skipped": 0, "deleted": 0,
                    "total": self._count(), "model": self.model}

        chunks = build_knowledge_chunks(docs, algos)
        desired_ids = {c["chunk_id"] for c in chunks}

        with SessionLocal() as db:
            existing = {
                r.chunk_id: r.content_hash
                for r in db.query(KnowledgeEmbeddingModel.chunk_id, KnowledgeEmbeddingModel.content_hash)
                .filter(KnowledgeEmbeddingModel.model == self.model).all()
            }

        to_embed = chunks if force else [c for c in chunks if existing.get(c["chunk_id"]) != c["content_hash"]]
        skipped = len(chunks) - len(to_embed)
        to_delete = [cid for cid in existing if cid not in desired_ids]

        embedded_rows: List[Tuple[Dict[str, Any], List[float]]] = []
        for i in range(0, len(to_embed), batch):
            part = to_embed[i:i + batch]
            try:
                vecs = self.embedder([DOC + c["text"] for c in part])
            except Exception as e:
                logger.warning(f"knowledge sync aborted (embedder failed): {e}")
                return {"status": "unavailable", "reason": str(e), "indexed": 0, "skipped": skipped,
                        "deleted": 0, "total": self._count(), "model": self.model}
            embedded_rows.extend(zip(part, vecs))

        now = _utcnow()
        try:
            with SessionLocal() as db:
                for c, v in embedded_rows:
                    db.merge(KnowledgeEmbeddingModel(
                        chunk_id=c["chunk_id"],
                        source_table=c["source_table"],
                        source_id=c["source_id"],
                        chunk_index=c["chunk_index"],
                        name=c["name"],
                        category=c["category"],
                        text=c["text"],
                        content_hash=c["content_hash"],
                        source_updated_at=c["source_updated_at"],
                        vector=[round(float(x), 6) for x in v],
                        model=self.model,
                        indexed_at=now,
                    ))
                if to_delete:
                    (db.query(KnowledgeEmbeddingModel)
                     .filter(KnowledgeEmbeddingModel.model == self.model,
                             KnowledgeEmbeddingModel.chunk_id.in_(to_delete))
                     .delete(synchronize_session=False))
                db.commit()
        except Exception as e:
            logger.warning(f"knowledge embeddings not stored: {e}")
            return {"status": "error", "reason": str(e), "indexed": 0, "skipped": skipped,
                    "deleted": 0, "total": self._count(), "model": self.model}

        return {"status": "ok", "indexed": len(embedded_rows), "skipped": skipped,
                "deleted": len(to_delete), "total": len(chunks), "model": self.model}

    # -------------------------------------------------------------- search (hybrid cosine + BM25 RRF)
    def search(self, query: str, kind: str = "all", top_k: int = KNOWLEDGE_TOP_K,
               max_per_doc: int = KNOWLEDGE_MAX_PER_DOC, min_score: Optional[float] = None) -> Dict[str, Any]:
        """Hybrid search (cosine gate + BM25 Reciprocal Rank Fusion). Caps apply here only. Fail-closed."""
        if self.embedder is None:
            return {"found": False, "unavailable": True, "reason": "embedder_disabled", "chunks": []}
        if not (query or "").strip():
            return {"found": False, "unavailable": False, "chunks": []}

        M = KnowledgeEmbeddingModel
        with SessionLocal() as db:
            total = db.query(func.count(M.chunk_id)).filter(M.model == self.model).scalar() or 0
            if total == 0:
                return {"found": False, "unavailable": True, "reason": "knowledge_index_empty", "chunks": []}
            q_rows = db.query(M).filter(M.model == self.model)
            if kind and kind != "all":
                q_rows = q_rows.filter(M.source_table == kind)
            rows = q_rows.all()

        if not rows:
            return {"found": False, "unavailable": False, "chunks": []}

        try:
            q_vec = self.embedder([QUERY + query])[0]
        except Exception as e:
            logger.warning(f"knowledge search unavailable (embedder failed): {e}")
            return {"found": False, "unavailable": True, "reason": str(e), "chunks": []}

        floor = self.min_score if min_score is None else min_score
        cos_scores = [cosine(q_vec, r.vector) for r in rows]
        # BM25 over title + body so exact algorithm/test names get lexical signal without polluting embeddings
        lex_scores, rare_hits = bm25_with_rare_hits(query, [f"{r.name}\n{r.text}" for r in rows])

        # Gate by cosine floor, with exact-term rescue: cosine >= 0.60 AND strong BM25 on a rare term
        # (e.g. Kruskal-Wallis, Shapiro-Wilk, ANOVA). Negative controls never match rare KB terms.
        rescue_cos = min(KNOWLEDGE_RESCUE_MIN_COS, floor)
        eligible = [
            i for i, cs in enumerate(cos_scores)
            if cs >= floor or (
                cs >= rescue_cos and rare_hits[i] and lex_scores[i] >= KNOWLEDGE_RESCUE_MIN_BM25
            )
        ]
        if not eligible:
            return {"found": False, "unavailable": False, "chunks": []}

        cos_order = sorted(eligible, key=lambda i: -cos_scores[i])
        cos_rank = {idx: rank for rank, idx in enumerate(cos_order, start=1)}

        bm25_order = sorted((i for i in eligible if lex_scores[i] > 0.0), key=lambda i: -lex_scores[i])
        bm25_rank = {idx: rank for rank, idx in enumerate(bm25_order, start=1)}

        def rrf(i: int) -> float:
            s = 1.0 / (RRF_K + cos_rank[i])
            if i in bm25_rank:
                s += 1.0 / (RRF_K + bm25_rank[i])
            return s

        fused_order = sorted(eligible, key=lambda i: (-rrf(i), -cos_scores[i]))

        selected: List[Dict[str, Any]] = []
        per_doc: Dict[Tuple[str, str], int] = {}
        for i in fused_order:
            r = rows[i]
            doc_key = (r.source_table, r.source_id)
            if per_doc.get(doc_key, 0) >= max_per_doc:
                continue
            per_doc[doc_key] = per_doc.get(doc_key, 0) + 1
            selected.append({
                "citation": f"{r.source_table}:{r.source_id}",
                "chunk_id": r.chunk_id,
                "source_table": r.source_table,
                "source_id": r.source_id,
                "chunk_index": r.chunk_index,
                "name": r.name,
                "category": r.category,
                "score": round(float(cos_scores[i]), 4),
                "bm25": round(float(lex_scores[i]), 4),
                "rrf_score": round(float(rrf(i)), 6),
                "excerpt": r.text[:EXCERPT_CHARS],
            })
            if len(selected) >= top_k:
                break

        return {"found": bool(selected), "unavailable": False, "chunks": selected}

    # -------------------------------------------------------------- status
    def _count(self) -> int:
        with SessionLocal() as db:
            return db.query(func.count(KnowledgeEmbeddingModel.chunk_id)) \
                .filter(KnowledgeEmbeddingModel.model == self.model).scalar() or 0

    def status(self) -> Dict[str, Any]:
        M = KnowledgeEmbeddingModel
        with SessionLocal() as db:
            rows = (db.query(M.source_table, func.count(M.chunk_id), func.max(M.indexed_at))
                    .filter(M.model == self.model).group_by(M.source_table).all())
        by_table = {"documents": 0, "algorithms": 0, "test_cases": 0}
        last_dt: Optional[datetime.datetime] = None
        for table, cnt, max_dt in rows:
            by_table[table] = int(cnt)
            if max_dt and (last_dt is None or max_dt > last_dt):
                last_dt = max_dt
        return {
            "model": self.model,
            "embedder_enabled": self.embedder is not None,
            "total": sum(by_table.values()),
            "by_table": by_table,
            "last_indexed_at": last_dt.replace(tzinfo=datetime.timezone.utc).isoformat() if last_dt else None,
        }
