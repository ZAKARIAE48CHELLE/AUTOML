"""One table for every declaration kind: (kind, id) → JSON document."""
import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import JSON, Column, DateTime, String, select

from .database import Base, SessionLocal


def _utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)


class Declaration(Base):
    __tablename__ = "admin_declarations"
    kind = Column(String(32), primary_key=True)
    id = Column(String(64), primary_key=True)
    data = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=_utcnow, nullable=False)
    updated_at = Column(DateTime, default=_utcnow, onupdate=_utcnow, nullable=False)


def list_docs(kind: str) -> List[Dict[str, Any]]:
    with SessionLocal() as s:
        rows = s.execute(select(Declaration).where(Declaration.kind == kind).order_by(Declaration.created_at)).scalars()
        return [dict(r.data) for r in rows]


def get_doc(kind: str, id_: str) -> Optional[Dict[str, Any]]:
    with SessionLocal() as s:
        row = s.get(Declaration, (kind, id_))
        return dict(row.data) if row else None


def put_doc(kind: str, id_: str, data: Dict[str, Any]) -> None:
    with SessionLocal() as s:
        row = s.get(Declaration, (kind, id_))
        if row:
            row.data = data
        else:
            s.add(Declaration(kind=kind, id=id_, data=data))
        s.commit()


def delete_doc(kind: str, id_: str) -> bool:
    with SessionLocal() as s:
        row = s.get(Declaration, (kind, id_))
        if not row:
            return False
        s.delete(row)
        s.commit()
        return True
