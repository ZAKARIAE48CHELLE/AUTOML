import datetime
from sqlalchemy import Column, String, Integer, DateTime, Text, JSON, ForeignKey
from .database import Base


def _utcnow() -> datetime.datetime:
    """Naive UTC timestamp (replaces the deprecated datetime.utcnow)."""
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)

class ConversationModel(Base):
    __tablename__ = "conversations"

    id = Column(String(64), primary_key=True, index=True)
    project_id = Column(String(64), index=True, nullable=False)
    user_email = Column(String(255), index=True, nullable=True)
    title = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=_utcnow)

class MessageModel(Base):
    __tablename__ = "messages"

    id = Column(String(64), primary_key=True, index=True)
    conversation_id = Column(String(64), ForeignKey("conversations.id"), index=True, nullable=False)
    role = Column(String(32), nullable=False)  # user, assistant, system
    origin = Column(String(32), default="human")  # human, ai
    content = Column(Text, nullable=False)
    metadata_json = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=_utcnow)

class ToolInvocationModel(Base):
    """One assistant tool call (spec ToolInvocation): typed args, class, authorization, outcome, result."""
    __tablename__ = "tool_invocations"

    id = Column(String(64), primary_key=True, index=True)
    project_id = Column(String(64), index=True, nullable=False)
    turn_id = Column(String(64), index=True, nullable=True)
    name = Column(String(64), nullable=False)
    operation_class = Column(String(4), nullable=False)
    args_json = Column(JSON, nullable=True)
    authorization_json = Column(JSON, nullable=True)   # {allowed, reason, mode}
    outcome = Column(String(16), nullable=False)       # ok, refused, invalid_args, error
    result_json = Column(JSON, nullable=True)          # compact result or error (never raw dataset rows)
    latency_ms = Column(Integer, default=0)
    created_at = Column(DateTime, default=_utcnow)


class ProposalModel(Base):
    __tablename__ = "proposals"

    id = Column(String(64), primary_key=True, index=True)
    conversation_id = Column(String(64), ForeignKey("conversations.id"), index=True, nullable=False)
    project_id = Column(String(64), index=True, nullable=False)
    title = Column(String(255), nullable=False)
    origin = Column(String(32), default="ai")
    rationale = Column(Text, nullable=True)
    payload_json = Column(JSON, nullable=True)
    status = Column(String(32), default="pending")  # pending, accepted, rejected
    created_at = Column(DateTime, default=_utcnow)



class ProjectModeModel(Base):
    """Governance mode per project (E4 reads it through GET /assistant/mode)."""
    __tablename__ = "project_modes"

    project_id = Column(String(64), primary_key=True)
    mode = Column(String(16), nullable=False, default="guided")
    updated_at = Column(DateTime, default=_utcnow, onupdate=_utcnow)


class AuditEventModel(Base):
    """Decision audit (spec AuditEvent): append-only, read by GET /assistant/audit."""
    __tablename__ = "audit_events"

    id = Column(String(64), primary_key=True)
    project_id = Column(String(64), index=True, nullable=False)
    actor_type = Column(String(16), nullable=False)
    actor_id = Column(String(128), nullable=False)
    ts = Column(DateTime, index=True, nullable=False, default=_utcnow)
    action = Column(String(64), index=True, nullable=False)
    resource_ref = Column(String(255), nullable=True)
    outcome = Column(String(16), nullable=False, default="ok")
    reason = Column(Text, nullable=True)
    approval_id = Column(String(64), nullable=True)
    request_id = Column(String(64), index=True, nullable=False)


class PlanProposalRecord(Base):
    """PlanProposal served by POST/GET /assistant/proposals (the contract body, stored as is)."""
    __tablename__ = "plan_proposals"

    id = Column(String(64), primary_key=True, index=True)
    project_id = Column(String(64), index=True, nullable=True)
    payload_json = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=_utcnow)
