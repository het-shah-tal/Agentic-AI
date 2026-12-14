"""Data contracts shared by the four agents and the graph."""
import re
from typing import Literal, TypedDict

from pydantic import BaseModel, Field, field_validator

Stage = Literal["research", "analysis", "writing"]
STAGES: tuple[Stage, ...] = ("research", "analysis", "writing")


class BlogRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=500)
    reference_urls: list[str] = Field(default_factory=list)  # Phase 2
    reference_text: str = ""  # Phase 2

    @field_validator("topic", mode="before")
    @classmethod
    def strip_topic(cls, value):
        return value.strip() if isinstance(value, str) else value


class SearchQuery(BaseModel):
    """Search the public web for evidence about the blog topic."""
    query: str = Field(min_length=1, max_length=500)


class Source(BaseModel):
    title: str
    url: str
    content: str


class KeyFact(BaseModel):
    claim: str = Field(min_length=1)
    source_url: str


class ResearchNotes(BaseModel):
    key_facts: list[KeyFact] = Field(min_length=1)
    examples: list[str]
    tradeoffs: list[str]
    open_questions: list[str]


class OutlineSection(BaseModel):
    heading: str = Field(min_length=1)
    points: list[str] = Field(min_length=1)
    source_urls: list[str]
    target_words: int = Field(gt=0)


class Analysis(BaseModel):
    thesis: str = Field(min_length=1)
    key_insights: list[str] = Field(min_length=1)
    outline: list[OutlineSection] = Field(min_length=3)


class BlogDraft(BaseModel):
    title: str = Field(min_length=1)
    content: str = Field(min_length=1)
    sources_used: list[str] = Field(min_length=1)

    @property
    def word_count(self) -> int:
        text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", self.content)
        return len(re.findall(r"[\w]+(?:['’-][\w]+)*", text))

    @property
    def linked_urls(self) -> set[str]:
        return set(re.findall(r"\]\((https?://[^\s)]+)\)", self.content))


class StageReview(BaseModel):
    stage: Stage
    score: int = Field(ge=0, le=100)
    approved: bool
    feedback: str
    blocking_issues: list[str]


class ReviewBatch(BaseModel):
    reviews: list[StageReview]


class Attempt(TypedDict):
    number: int
    output: dict
    depends_on: dict[str, int]
    score: int | None
    approved: bool
    feedback: str
    blocking_issues: list[str]


class BlogState(TypedDict, total=False):
    request: dict
    history: dict[str, list[Attempt]]
    selected: dict[str, int]
    review_counts: dict[str, int]
    notes: list[str]
    status: Literal["running", "approved", "best_effort", "failed"]
    error: str
