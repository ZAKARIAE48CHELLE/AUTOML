"""PostgreSQL persistence for E4: workflows, versions, approvals, executions, exports, promotions, idempotency keys.

Each table stores the API object as JSON. DocTable exposes a table as a dict-like object, so reads always come
from the database and every write is committed immediately (state survives a restart).
shortcut: filters run in Python over values(); add indexed columns when the tables get large.
"""
import datetime
from collections.abc import MutableMapping
from typing import Any, Dict, Iterator, List

from sqlalchemy import JSON, Column, DateTime, String, func, select

from .database import Base, SessionLocal


def _utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)


class _Doc:
    id = Column(String(64), primary_key=True)
    data = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=_utcnow, index=True)


# New table names: the legacy "workflows"/"workflow_executions" tables may still exist on old volumes.
class WorkflowRow(_Doc, Base):
    __tablename__ = "e4_workflows"


class VersionRow(_Doc, Base):
    __tablename__ = "e4_workflow_versions"


class ApprovalRow(_Doc, Base):
    __tablename__ = "e4_approvals"


class ExecutionRow(_Doc, Base):
    __tablename__ = "e4_executions"


class ExportRow(_Doc, Base):
    __tablename__ = "e4_exports"


class PromotionRow(_Doc, Base):
    __tablename__ = "e4_promotions"


class AuditRow(_Doc, Base):
    __tablename__ = "e4_audit_events"


class IdempotencyRow(_Doc, Base):
    __tablename__ = "e4_idempotency_keys"


class DocTable(MutableMapping):
    """Dict-like view of one table. Returned objects are copies: write them back (or use patch) to persist."""

    def __init__(self, model) -> None:
        self.model = model

    def __getitem__(self, key: str) -> Dict[str, Any]:
        with SessionLocal() as s:
            row = s.get(self.model, key)
            if row is None:
                raise KeyError(key)
            return row.data

    def __setitem__(self, key: str, value: Dict[str, Any]) -> None:
        with SessionLocal() as s:
            row = s.get(self.model, key)
            if row is None:
                s.add(self.model(id=key, data=value))
            else:
                row.data = value
            s.commit()

    def __delitem__(self, key: str) -> None:
        with SessionLocal() as s:
            row = s.get(self.model, key)
            if row is None:
                raise KeyError(key)
            s.delete(row)
            s.commit()

    def __iter__(self) -> Iterator[str]:
        with SessionLocal() as s:
            return iter(s.scalars(select(self.model.id).order_by(self.model.created_at, self.model.id)).all())

    def __len__(self) -> int:
        with SessionLocal() as s:
            return s.scalar(select(func.count()).select_from(self.model))

    def values(self) -> List[Dict[str, Any]]:  # one query instead of one per key
        with SessionLocal() as s:
            return [r.data for r in s.scalars(select(self.model).order_by(self.model.created_at, self.model.id))]

    def patch(self, key: str, **fields: Any) -> Dict[str, Any]:
        doc = {**self[key], **fields}
        self[key] = doc
        return doc


WORKFLOWS_DB = DocTable(WorkflowRow)
VERSIONS_DB = DocTable(VersionRow)
APPROVALS_DB = DocTable(ApprovalRow)
EXECUTIONS_DB = DocTable(ExecutionRow)
EXPORTS_DB = DocTable(ExportRow)
PROMOTIONS_DB = DocTable(PromotionRow)
IDEMPOTENCY_DB = DocTable(IdempotencyRow)
AUDIT_DB = DocTable(AuditRow)
