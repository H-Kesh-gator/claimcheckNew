"""Data shapes shared by the workflow, the API and the evaluation."""

from enum import Enum

from pydantic import BaseModel, Field


class Label(str, Enum):
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    NOT_ENOUGH_EVIDENCE = "not_enough_evidence"


class Severity(str, Enum):
    BLOCKER = "blocker"
    MAJOR = "major"
    MINOR = "minor"


class Status(str, Enum):
    BLOCKED = "blocked"
    NEEDS_CHANGES = "needs_changes"
    READY_FOR_REVIEW = "ready_for_human_review"


class Section(str, Enum):
    BOXED_WARNING = "boxed_warning"
    INDICATIONS = "indications_and_usage"
    DOSAGE = "dosage_and_administration"
    CONTRAINDICATIONS = "contraindications"
    WARNINGS = "warnings_and_cautions"
    ADVERSE_REACTIONS = "adverse_reactions"
    INTERACTIONS = "drug_interactions"
    SPECIFIC_POPULATIONS = "use_in_specific_populations"
    CLINICAL_STUDIES = "clinical_studies"


class Chunk(BaseModel):
    id: int
    section: Section
    text: str
    score: float = 0.0


class Claim(BaseModel):
    """One checkable statement and where it sits in the copy."""

    text: str
    start: int | None = None
    end: int | None = None


class Step(BaseModel):
    """One tool call made by an agent, kept so a reviewer can audit it."""

    tool: str
    args: dict
    outcome: str


class Verdict(BaseModel):
    claim: str
    label: Label
    section: Section | None = None
    quote: str | None = None
    reason: str = ""
    start: int | None = None
    end: int | None = None
    challenge: str | None = None  # what the second reviewer said, if it looked
    needs_review: bool = False  # a check failed or was disputed, so a human must look
    steps: list[Step] = Field(default_factory=list)
    tokens: int = 0


class Finding(BaseModel):
    """A problem in the copy, tied to one rule in rules.json."""

    rule: str
    severity: Severity
    title: str
    detail: str
    start: int | None = None
    end: int | None = None
    section: Section | None = None
    quote: str | None = None


class Rewrite(BaseModel):
    text: str
    passed: bool  # true only if the rewrite itself went through every check
    attempts: int
    remaining: list[Finding] = Field(default_factory=list)


class Report(BaseModel):
    id: str
    drug: str
    status: Status
    verdicts: list[Verdict]
    findings: list[Finding]
    not_checked: list[str]  # sentences no claim covers, so nothing is skipped silently
    rewrite: Rewrite | None = None
    checker: str
    latency_ms: int
    tokens: int
    cached: bool = False


class CheckRequest(BaseModel):
    drug: str = Field(min_length=1, max_length=120)
    copy_text: str = Field(min_length=10, max_length=8000)
    suggest_rewrite: bool = True


class ReviewRequest(BaseModel):
    """A human's decision on one claim."""

    claim_index: int = Field(ge=0)
    label: Label
    note: str = Field(default="", max_length=1000)
