from datetime import datetime
from typing import Optional
from pydantic import BaseModel, computed_field

from scenario.record import character_identity

class ScenarioResponse(BaseModel):
    scenario_id: str
    scenario_name: str
    category: str
    scenario_data: dict
    created_by: str
    created_at: datetime
    times_chosen: int = 0

    class Config:
        from_attributes = True

    # Read-only, derived from scenario_data so there is a single source of truth
    @computed_field
    @property
    def character_name(self) -> Optional[str]:
        return character_identity(self.scenario_data)["character_name"]

    @computed_field
    @property
    def character_gender(self) -> Optional[str]:
        return character_identity(self.scenario_data)["character_gender"]


_scenario_data_example = {
    "patient_identity": {
        "title": "Mrs.",
        "full_name": "Annette Stark",
        "age": 47,
        "date_of_birth": "1978-09-01",
        "gender": "Female",
        "height_cm": 165,
        "weight_kg": 65,
        "marital_status": "Married"
    },
    "medical_history": {
        "diagnosed_conditions": [
            "Irritable bowel syndrome",
            "Hypertension",
            "Hyperlipidaemia"
        ],
        "allergies": {"status": "No known drug allergies"}
    },
    "medications": [
        {"name": "Amlodipine", "dosage": "5 mg", "route": "Oral", "frequency": "Once daily", "indication": "Hypertension"},
        {"name": "Atorvastatin", "dosage": "20 mg", "route": "Oral", "frequency": "Nightly", "indication": "Hyperlipidaemia"},
        {"name": "Ibuprofen", "dosage": None, "frequency": "Occasionally", "indication": "Headaches"}
    ],
    "simulation_state": {
        "initial_mood": "anxious",
        "initial_attitude": "guarded but cooperative",
        "rapport_level": 3,
        "triggers": {
            "increases_trust": ["introduces self", "explains purpose", "empathic statements"],
            "decreases_trust": ["leading or rushed questions", "interrupting", "judgemental tone"]
        }
    }
}

scenario_example = {
    "scenario_id": "123e4567-e89b-12d3-a456-426614174000",
    "scenario_name": "Annette Stark - Medication Review",
    "category": "cognitive_interview",
    "character_name": "Annette Stark",
    "character_gender": "Female",
    "scenario_data": _scenario_data_example,
    "created_by": "user_001",
    "created_at": "2024-06-07T12:30:45",
    "times_chosen": 0
}

# POST /scenario/ body. scenario_data is the whole record; it is rendered to prompt text at runtime.
create_request_example = {
    "scenario_name": "Annette Stark - Medication Review",
    "category": "cognitive_interview",
    "prompt_id": "your-prompt-template-id",
    "scenario_data": _scenario_data_example,
}
