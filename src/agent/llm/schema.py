from typing import Optional
from pydantic import BaseModel


class SimulationState(BaseModel):
    """Patient's current mood / attitude / trust towards the interviewer."""
    mood: str
    attitude: str
    rapport_level: int  # 1 (hostile / closed) .. 5 (open / trusting)


class LLMResponse(BaseModel):
    voice_instructions: str
    avatar_instructions: str
    response: str
    state: Optional[SimulationState] = None
