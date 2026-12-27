"""Typed contracts between agents. The LLM can only answer through these."""

from enum import StrEnum

from pydantic import BaseModel, Field


class Provision(BaseModel):
    id: str  # e.g. "Art. 6(2)" or "Annex III(5)(b)"
    parent: str  # e.g. "Art. 6" or "Annex III"
    title: str
    text: str


class Risk(StrEnum):
    PROHIBITED = "prohibited"
    HIGH = "high_risk"
    TRANSPARENCY = "transparency"
    MINIMAL = "minimal"
    INSUFFICIENT = "insufficient_evidence"


class UseCase(StrEnum):
    CREDIT = "credit_assessment"
    FRAUD = "fraud_detection"
    INSURANCE = "insurance_pricing"
    HIRING = "recruitment"
    WORKFORCE = "workforce_management"
    CHATBOT = "customer_chatbot"
    EMOTION = "emotion_recognition"
    BIOMETRIC = "biometric_identity"
    SOCIAL_SCORING = "social_scoring"
    MANIPULATION = "manipulation_or_vulnerability"
    SYNTHETIC_MEDIA = "synthetic_media"
    OTHER = "other"


class Role(StrEnum):
    PROVIDER = "provider"
    DEPLOYER = "deployer"
    BOTH = "both"
    UNKNOWN = "unknown"


class SystemProfile(BaseModel):
    purpose: str = Field(description="What the system does, in one sentence")
    use_cases: list[UseCase]
    affected_people: str = Field(description="Who or what it assesses: natural persons, companies, employees...")
    role: Role = Field(
        description="Bank's role: provider if it builds the system for others, deployer if it uses one built by a "
        "supplier, both if it builds a system for its own use"
    )
    enough_information: bool = Field(description="False if the purpose or who is affected cannot be determined")
    missing_information: list[str] = Field(
        description="Complete, plain questions for the user, such as 'Who does the system assess?'. Never field names"
    )


class Claim(BaseModel):
    statement: str = Field(description="One legal claim in plain words")
    provision_id: str = Field(description="Exact id of a supplied provision")
    quote: str = Field(description="Verbatim excerpt of that provision that supports the claim")


class Fact(BaseModel):
    label: str
    text: str
    provision_id: str
    quote: str


class Classification(BaseModel):
    risk: Risk
    reasoning: str
    claims: list[Claim]


class GapStatus(StrEnum):
    MET = "met"
    PARTIAL = "partial"
    MISSING = "missing"


class Gap(BaseModel):
    obligation: Claim
    status: GapStatus
    system_evidence: str = Field(description="Verbatim excerpt of the system description, or empty if none")
    action: str = Field(description="Concrete next step for the bank")


class GapAnalysis(BaseModel):
    gaps: list[Gap]


class Critique(BaseModel):
    approved: bool
    issues: list[str]
    follow_up_queries: list[str] = Field(description="At most 3 searches that would fix the issues")


class Answer(BaseModel):
    answered: bool = Field(description="False if the supplied provisions do not answer the question")
    answer: str = Field(description="Direct answer in at most three short sentences")
    claims: list[Claim]


class LegalAnswer(BaseModel):
    """What the user sees after the citation check."""

    answer: str = ""
    claims: list[Claim] = []
    related: list[str] = []
    personal_data: bool = False
    error: str = ""
