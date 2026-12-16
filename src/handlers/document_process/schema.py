from typing import Any, Dict, Optional
from pydantic import BaseModel


class DocumentLLMResp(BaseModel):
    scenario_name: str
    scenario_summary: str = ""
    character_name: str = ""
    gender: str = ""
    # Structured patient record: patient_identity / medical_history / medications
    scenario_data: Dict[str, Any]


class DocumentExtractResp(BaseModel):
    scenario_name: str
    scenario_summary: str
    character_name: str
    gender: str
    # Structured record to send back when creating the scenario
    scenario_data: Dict[str, Any]
    # Rendered text of scenario_data (for display / legacy clients)
    scenario: Optional[str] = ""
