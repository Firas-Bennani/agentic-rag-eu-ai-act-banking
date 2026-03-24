"""
models/schemas.py
─────────────────
Pydantic v2 models for the ESG Agentic RAG system.
These form the structured output that flows through the LangGraph state
and is returned as the final compliance verdict.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


# ── Enums ──────────────────────────────────────────────────────────────

class ComplianceStatus(str, Enum):
    COMPLIANT = "COMPLIANT"
    NON_COMPLIANT = "NON_COMPLIANT"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class CritiqueDecision(str, Enum):
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class ReasoningActionType(str, Enum):
    SEARCH_REGULATIONS = "search_regulations"
    SEARCH_COMPANY_REPORTS = "search_company_reports"
    SEARCH_WEB = "search_web"
    EXTRACT_TABLE = "extract_table"
    CALCULATE_GAP = "calculate_gap"
    SYNTHESIZE = "synthesize"


# ── Citation ────────────────────────────────────────────────────────────

class Citation(BaseModel):
    """A single piece of evidence retrieved from a document."""
    id: int = Field(..., description="Citation index (1-based)")
    text: str = Field(..., description="Verbatim snippet from the source")
    source_file: str = Field(..., description="Original document filename")
    page_number: Optional[int] = Field(None, description="Page number in the source PDF")
    table_ref: Optional[str] = Field(None, description="e.g. 'Table 3.1'")
    element_type: str = Field("text", description="text | table | title | image_caption")
    regulation_code: Optional[str] = Field(None, description="Matched regulation code")
    document_type: str = Field("unknown", description="regulation | company_report | audit | policy")
    compliance_year: Optional[int] = Field(None)
    relevance_score: float = Field(0.0, ge=0.0, le=1.0)


# ── Reasoning Step ──────────────────────────────────────────────────────

class ReasoningStep(BaseModel):
    """One step in the ReAct (Reason + Act) trace."""
    step_number: int
    thought: str = Field(..., description="Agent's internal reasoning")
    action: ReasoningActionType
    action_input: str = Field(..., description="The query or input passed to the tool")
    observation: str = Field(..., description="What the tool returned")
    citations_found: list[int] = Field(
        default_factory=list,
        description="IDs of citations discovered in this step",
    )
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ── Gap Analysis ────────────────────────────────────────────────────────

class GapItem(BaseModel):
    """A specific compliance gap identified during analysis."""
    regulation_section: str = Field(..., description="e.g. 'CSRD Art. 4 §2'")
    requirement: str = Field(..., description="What the regulation requires")
    company_status: str = Field(..., description="What the company currently reports")
    gap_description: str = Field(..., description="The specific gap")
    severity: str = Field("medium", description="low | medium | high | critical")


# ── Compliance Verdict ──────────────────────────────────────────────────

class ComplianceVerdict(BaseModel):
    """The executive summary verdict."""
    status: ComplianceStatus
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="0.0 – 1.0")
    confidence_percentage: str = Field("", description="e.g. '88%'")
    key_gap: str = Field("", description="One-sentence gap summary")
    regulations_assessed: list[str] = Field(default_factory=list)
    gaps: list[GapItem] = Field(default_factory=list)

    def model_post_init(self, __context):
        self.confidence_percentage = f"{int(self.confidence_score * 100)}%"


# ── Critique Result ─────────────────────────────────────────────────────

class CritiqueResult(BaseModel):
    decision: CritiqueDecision
    feedback: str = Field(..., description="Detailed critique explanation")
    missing_evidence: list[str] = Field(
        default_factory=list,
        description="Specific evidence the critic says is missing",
    )
    loop_count: int = Field(0, description="How many critique loops have occurred")


# ── Final Compliance Report ─────────────────────────────────────────────

class ComplianceReport(BaseModel):
    """
    The complete structured output returned to the user.
    Matches the JSON schema from the ESG dashboard spec.
    """
    # Header
    report_id: str = Field(..., description="Unique report identifier")
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    query: str = Field(..., description="The original compliance question")

    # 1. Compliance Verdict (Executive Summary)
    verdict: ComplianceVerdict

    # 2. Multi-Step Reasoning Trace
    reasoning_trace: list[ReasoningStep] = Field(default_factory=list)

    # 3. Hyperlinked Evidence & Citations
    citations: list[Citation] = Field(default_factory=list)

    # 4. Actionable Recommendations
    recommendations: list[str] = Field(default_factory=list)

    # Metadata
    documents_analyzed: list[str] = Field(default_factory=list)
    hitl_approved: bool = False
    hitl_comment: str = ""
    critique_loops: int = 0

    def to_json_output(self) -> dict:
        """Returns the structured JSON as shown in the dashboard spec."""
        return {
            "report_id": self.report_id,
            "generated_at": self.generated_at.isoformat(),
            "query": self.query,
            "verdict": {
                "status": self.verdict.status.value,
                "confidence_score": self.verdict.confidence_score,
                "confidence_percentage": self.verdict.confidence_percentage,
                "key_gap": self.verdict.key_gap,
                "regulations_assessed": self.verdict.regulations_assessed,
                "gaps": [g.model_dump() for g in self.verdict.gaps],
            },
            "reasoning_trace": [
                {
                    "step": s.step_number,
                    "thought": s.thought,
                    "action": s.action.value,
                    "action_input": s.action_input,
                    "observation": s.observation,
                    "citations_found": s.citations_found,
                    "timestamp": s.timestamp.isoformat(),
                }
                for s in self.reasoning_trace
            ],
            "citations": [
                {
                    "id": c.id,
                    "text": c.text,
                    "source_file": c.source_file,
                    "page_number": c.page_number,
                    "table_ref": c.table_ref,
                    "element_type": c.element_type,
                    "document_type": c.document_type,
                    "relevance_score": c.relevance_score,
                }
                for c in self.citations
            ],
            "recommendations": self.recommendations,
            "documents_analyzed": self.documents_analyzed,
            "meta": {
                "hitl_approved": self.hitl_approved,
                "hitl_comment": self.hitl_comment,
                "critique_loops": self.critique_loops,
            },
        }
