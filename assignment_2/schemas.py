"""Data contracts and LangGraph state for the multi-agent debate."""

import re
from typing import Literal, TypedDict

from pydantic import BaseModel, Field

RoundName = Literal["opening", "rebuttal", "closing", "verdict"]
Speaker = Literal["retrieve_memory", "pro", "con", "verdict", "end"]

WORD_LIMITS: dict[str, dict[str, int]] = {
    "opening": {"target": 200, "min": 170, "max": 230},
    "rebuttal": {"target": 100, "min": 80, "max": 120},
    "closing": {"target": 75, "min": 50, "max": 100},
}

TURN_SCHEDULE: tuple[tuple[RoundName, Literal["pro", "con"]], ...] = (
    ("opening", "pro"), ("opening", "con"),
    ("rebuttal", "pro"), ("rebuttal", "con"),
    ("closing", "pro"), ("closing", "con"),
)


def count_words(text: str) -> int:
    return len(re.findall(r"[\w]+(?:['’-][\w]+)*", text))


class MemoryDecision(BaseModel):
    use_memory: bool = Field(description="True when past debates may share domain or tradeoffs.")
    search_query: str = Field(default="", description="Short semantic query for past debates.")
    reason: str = Field(min_length=1, description="One concise sentence explaining the decision.")


class DebateMemorySummary(BaseModel):
    topic: str = Field(min_length=1)
    pro_points: list[str] = Field(min_length=2, max_length=5, description="3-5 concise Pro arguments.")
    con_points: list[str] = Field(min_length=2, max_length=5, description="3-5 concise Con arguments.")
    winner: Literal["Pro", "Con"]
    outcome_summary: str = Field(min_length=1, description="1-2 sentences explaining why the winner won.")


class TurnRecord(TypedDict):
    speaker: Literal["pro", "con"]
    round: Literal["opening", "rebuttal", "closing"]
    text: str
    word_count: int
    target_words: int


class DebateState(TypedDict, total=False):
    topic: str
    round: RoundName
    next_speaker: Speaker
    transcript: list[TurnRecord]
    word_limits: dict[str, dict[str, int]]
    memory_checked: bool
    memory_decision: dict
    retrieved_memory: list[dict]
    verdict: str
    winner: str
    saved_memory: dict
    notes: list[str]
