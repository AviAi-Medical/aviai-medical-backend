from typing import Optional
from pydantic import BaseModel, field_validator

GESTURES = ("none", "explain", "open", "side", "chest")


class SimulationState(BaseModel):
    """Patient's current mood / attitude / trust towards the interviewer."""
    mood: str
    attitude: str
    rapport_level: int  # 1 (hostile / closed) .. 5 (open / trusting)


class LLMResponse(BaseModel):
    voice_instructions: str
    avatar_instructions: str
    response: str
    # Body gesture the avatar plays on this reply. Unknown or missing values fall back to "none"
    # so a sloppy LLM reply never breaks a turn.
    gesture: str = "none"
    state: Optional[SimulationState] = None

    @field_validator("avatar_instructions", mode="before")
    @classmethod
    def _clean_avatar(cls, v):
        # Frontend expects one lowercase word; it maps unknown words to neutral itself
        return str(v or "").strip().lower() or "neutral"

    @field_validator("gesture", mode="before")
    @classmethod
    def _clean_gesture(cls, v):
        v = str(v or "").strip().lower()
        return v if v in GESTURES else "none"
