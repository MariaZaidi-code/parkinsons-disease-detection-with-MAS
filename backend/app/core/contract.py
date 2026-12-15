"""Shared interface contract for parkinsons-mas.

Rameen owns: message_bus, shared_state, llm, cancel, config, rag,
data_agent, ml_agent, features, train, ensemble, reasoning methods
(io, zero_shot_cot, few_shot, few_shot_cot, self_consistency, ml_only),
api, frontend, evaluation.

Qaim owns: diagnosis_agent, critic_agent, reporter_agent, memory,
policy, guards, reasoning (tot, react, tot_react, reflection),
demo script.

Both halves live in ONE repo and integrate without editing each other's files.
Do not rename or reshape anything below. To change, add a new optional field
and note it in docs/CONTRACT_CHANGES.md.
"""

from __future__ import annotations

from typing import Any, Callable, Optional
from pydantic import BaseModel, Field, ConfigDict

LABEL_PD = "PD"
LABEL_HEALTHY = "HEALTHY"
LABELS = (LABEL_PD, LABEL_HEALTHY)

AGENT_DATA = "data"
AGENT_ML = "ml"
AGENT_DIAGNOSIS = "diagnosis"
AGENT_CRITIC = "critic"
AGENT_REPORTER = "reporter"
AGENT_UI = "ui"

AGENT_NAMES = (
    AGENT_DATA,
    AGENT_ML,
    AGENT_DIAGNOSIS,
    AGENT_CRITIC,
    AGENT_REPORTER,
    AGENT_UI,
)

REASONING_RAMEEN = ("io", "zero_shot_cot", "few_shot", "few_shot_cot", "self_consistency", "ml_only")
REASONING_QAIM = ("tot", "react", "tot_react", "react_reflection")
REASONING_ALL = REASONING_RAMEEN + REASONING_QAIM

STOP_FINAL_ANSWER = "final_answer"
STOP_CONFIDENCE_REACHED = "confidence_reached"
STOP_MAX_STEPS = "max_steps"
STOP_TIMEOUT = "timeout"
STOP_HUMAN_STOP = "human_stop"
STOP_APPROVED = "approved"
STOP_MAX_REVISIONS = "max_revisions"
STOP_QUEUE_EMPTY = "queue_empty"

STOP_REASONS = (
    STOP_FINAL_ANSWER,
    STOP_CONFIDENCE_REACHED,
    STOP_MAX_STEPS,
    STOP_TIMEOUT,
    STOP_HUMAN_STOP,
    STOP_APPROVED,
    STOP_MAX_REVISIONS,
    STOP_QUEUE_EMPTY,
)

TRACE_KIND_COT_STEP = "cot_step"
TRACE_KIND_TOT_BRANCH = "tot_branch"
TRACE_KIND_REACT_THOUGHT = "react_thought"
TRACE_KIND_REACT_ACTION = "react_action"
TRACE_KIND_REACT_OBSERVATION = "react_observation"
TRACE_KIND_VOTE = "vote"
TRACE_KIND_CRITIC = "critic"
TRACE_KIND_REVISION = "revision"

TRACE_KINDS = (
    TRACE_KIND_COT_STEP,
    TRACE_KIND_TOT_BRANCH,
    TRACE_KIND_REACT_THOUGHT,
    TRACE_KIND_REACT_ACTION,
    TRACE_KIND_REACT_OBSERVATION,
    TRACE_KIND_VOTE,
    TRACE_KIND_CRITIC,
    TRACE_KIND_REVISION,
)

LOG_TAG_SELF_CONSISTENCY = "[SELF-CONSISTENCY]"
LOG_TAG_REFLECTION = "[REFLECTION]"
LOG_TAG_ADAPTATION = "[ADAPTATION]"
LOG_TAG_MEMORY_USED = "[MEMORY-USED]"
LOG_TAG_HALLUCINATION = "[HALLUCINATION]"
LOG_TAG_STOP = "[STOP"


class Case(BaseModel):
    """A screening case. The true label is NEVER inside a case; only eval/ reads it."""
    model_config = ConfigDict(frozen=True)
    case_id: str
    subject_id: str
    recording_id: str
    llm_features: dict[str, float] = Field(default_factory=dict)
    ranges: dict[str, dict[str, list[float]]] = Field(default_factory=dict)


class Message(BaseModel):
    id: str
    sender: str
    receiver: str
    type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: float


class LLMResult(BaseModel):
    text: str
    parsed: Optional[Any] = None
    tokens_in: int = 0
    tokens_out: int = 0
    latency_s: float = 0.0
    cached: bool = False
    # Optional honest-labeling fields (additive, defaults preserve old behavior).
    provider: Optional[str] = Field(default=None, description="Provider that produced this result (gemini/groq/mock/fallback)")
    fallback_used: Optional[bool] = Field(default=None, description="True when a fallback/mock produced this instead of the requested live provider")
    reason: Optional[str] = Field(default=None, description="Why this provider/mode was used (e.g. 'gemini 429', 'groq unavailable')")


class RunResult(BaseModel):
    label: str = Field(..., description="PD or HEALTHY")
    confidence: float = Field(..., ge=0.0, le=1.0)
    steps: int = 0
    calls: int = 0
    tokens: int = 0
    cited_values: dict[str, float] = Field(default_factory=dict)
    trace: list[dict[str, Any]] = Field(default_factory=list)
    fallback_used: bool = Field(
        default=False,
        description="True when a deterministic fallback decided the answer instead of the LLM",
    )


class RunRequest(BaseModel):
    case_id: str
    method: str


class CriticReview(BaseModel):
    approved: bool
    issues: list[str] = Field(default_factory=list)
    feedback: str = ""
    hallucinations: list[str] = Field(default_factory=list)


class DiagnosisResult(BaseModel):
    result: RunResult
    revisions: int = 0
    stop_reason: str = STOP_FINAL_ANSWER
    memory_used: list[str] = Field(default_factory=list)
    # Last critic verdict on the delivered answer. False when the loop hit
    # max_revisions without approval - callers must flag such reports.
    critic_approved: bool = True


class PolicyState(BaseModel):
    threshold: float = 0.5
    mandatory_tools: list[str] = Field(default_factory=list)
    preferred_method: str = "ml_only"


class SimilarCase(BaseModel):
    case_id: str
    label: str
    distance: float


class MLResult(BaseModel):
    probability: float
    label: str
    abstain: bool = False


class FeatureImportance(BaseModel):
    feature: str
    importance: float
    value: float


class RetrievalItem(BaseModel):
    source_id: str
    text: str


# Reasoning method callable signature: run(case: Case, memory: Any) -> RunResult
ReasoningMethod = Callable[[Case, Any], RunResult]
