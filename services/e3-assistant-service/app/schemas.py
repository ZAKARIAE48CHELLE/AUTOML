from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator

Mode = Literal["auto", "guided", "expert"]
OpClass = Literal["L0", "L1", "L2", "L3"]
from .contracts import contracts

Task = Literal[tuple(contracts.TASKS)]  # type: ignore[valid-type]

class EvidenceRef(BaseModel):
    source_type: Literal["profile", "run", "execution", "rule", "dataset"]
    source_id: str
    summary: str

class ProposedAction(BaseModel):
    kind: Literal["create_proposal", "open_proposal", "open_workflow", "open_dataset", "run_profile"]
    label: str
    ref: str

class ChatMessage(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    text: str
    ts: str
    evidence_refs: Optional[List[EvidenceRef]] = None
    proposed_actions: Optional[List[ProposedAction]] = None
    simulated: Optional[bool] = False

class ChatMessageRequest(BaseModel):
    project_id: str
    message: str
    context_refs: Optional[List[str]] = []
    user_email: Optional[str] = None
    conversation_id: Optional[str] = None   # continue this conversation
    new_conversation: bool = False          # without conversation_id: start a new one instead of the latest
    client_turn_id: Optional[str] = None    # lets POST /assistant/turns/{id}/cancel stop this turn

class ChatMessageResponse(BaseModel):
    user_message: ChatMessage
    reply: ChatMessage
    conversation_id: Optional[str] = None

class ConversationSummary(BaseModel):
    id: str
    project_id: str
    user_email: Optional[str] = None
    title: str
    created_at: str
    message_count: int
    last_message: Optional[ChatMessage] = None

class ConversationRename(BaseModel):
    title: str = Field(min_length=1, max_length=120)

    @field_validator("title")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = " ".join(v.split())
        if not v:
            raise ValueError("Le titre ne peut pas être vide.")
        return v

class ConversationDetail(ConversationSummary):
    messages: List[ChatMessage]

class ObjectiveSpec(BaseModel):
    primary_metric: str
    direction: Literal["maximize", "minimize"] = "maximize"

class GoalSpec(BaseModel):
    id: str
    task: Task
    target: Optional[str] = None
    objective: ObjectiveSpec
    constraints: List[str] = []
    ambiguities: List[str] = []

class GoalParseRequest(BaseModel):
    text: str
    dataset_version_id: str

class GoalParseResponse(BaseModel):
    goal: GoalSpec
    questions: List[str] = []
    warnings: List[str] = []
    simulated: bool = False
    parsed_by: Literal["llm", "regex"] = "regex"   # which parser decided (LLM fields are validated first)

class RequiredApproval(BaseModel):
    operation_class: OpClass
    node_ids: List[str]
    individual: bool = False

class PlanProposal(BaseModel):
    id: str
    goal_id: str
    workflow_id: str
    workflow_version_id: str
    rationale: Dict[str, str]
    assumptions: List[str] = []
    warnings: List[str] = []
    evidence_refs: List[EvidenceRef] = []
    required_approvals: List[RequiredApproval]
    validation_report_ref: Optional[str] = None
    simulated: Optional[bool] = False

class PlanProposalRequest(BaseModel):
    goal_id: str
    dataset_version_id: str
    project_id: Optional[str] = None

class ChatApprovalRequest(BaseModel):
    """Approval confirmed by the user from a chat card; forwarded to E4 with method "chat_confirm"."""
    project_id: str
    workflow_version_id: str
    operation_classes: List[OpClass]
    node_ids: Optional[List[str]] = None
    budget: Optional[Dict[str, int]] = None

class ExplanationRequest(BaseModel):
    subject_ref: str          # "run:<run_id>" or "execution:<execution_id>"
    project_id: str           # the agent's tools only read runs/executions of this project

class Explanation(BaseModel):
    subject_ref: str
    text: str
    evidence_refs: List[EvidenceRef] = []
    simulated: Optional[bool] = False

class ModeResponse(BaseModel):
    project_id: str
    mode: Mode

class ModeUpdateRequest(BaseModel):
    project_id: str
    mode: Mode

class AuditActor(BaseModel):
    type: Literal["user", "assistant", "system"]
    id: str

class AuditEvent(BaseModel):
    id: str
    project_id: str
    actor: AuditActor
    ts: str
    action: str
    resource_ref: Optional[str] = None
    outcome: Literal["ok", "refused", "error"] = "ok"
    reason: Optional[str] = None
    approval_id: Optional[str] = None
    request_id: str
    source: Literal["assistant", "studio"] = "assistant"   # studio = approvals/executions read from E4

class PolicyClass(BaseModel):
    id: OpClass
    label: str
    examples: str

class PolicyMatrixRow(BaseModel):
    cls: OpClass
    auto: str
    guided: str
    expert: str

class PolicyMatrixResponse(BaseModel):
    classes: List[PolicyClass]
    modes: List[str]
    matrix: List[PolicyMatrixRow]

