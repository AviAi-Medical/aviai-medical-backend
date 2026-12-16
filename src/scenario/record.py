"""Structured patient record: validation + rendering into prompt text.

Expected shape (extra keys are allowed and rendered too):

{
  "patient_identity": {"title", "full_name", "age", "date_of_birth", "gender",
                       "height_cm", "weight_kg", "marital_status"},
  "medical_history":  {"diagnosed_conditions": [...], "allergies": {"status": ...}},
  "medications":      [{"name", "dosage", "route", "frequency", "indication"}, ...]
}
"""
from typing import Any, Optional

SECTION_TITLES = {
    "patient_identity": "Patient Identity",
    "medical_history": "Medical History",
    "medications": "Current Medications",
}

# Appended to the system prompt whenever a structured record is present.
RECORD_FIDELITY_RULES = """
[Patient Record Rules - HIGHEST PRIORITY]
The Scenario Context above is your complete and authoritative patient record.
- Your name, title, age, date of birth, gender, height, weight and marital status are EXACTLY as written in Patient Identity. Never use any other name, date or number.
- Only state conditions, allergies and medications that appear in the record, with the exact name, dose, route and frequency given.
- If the record says a value is "not specified" (e.g. a medication dose), say you are not sure of it. Do NOT invent a value.
- If asked about a medication, condition or allergy that is not in the record, say you do not take / have it, or that you don't know. Never add extra medications or diagnoses.
- Express facts in your own natural words, but never change them.
""".strip()


MIN_RAPPORT, MAX_RAPPORT = 1, 5

DEFAULT_SIMULATION_STATE = {
    "mood": "neutral",
    "attitude": "polite and cooperative",
    "rapport_level": 3,
}

# Appended to the system prompt. The live state is injected every turn via {sim_state}.
SIMULATION_RULES = """
[Simulation Behaviour - how your mood and attitude change]
You are a simulated patient. Your mood, attitude and trust (rapport_level 1-5) respond to how the interviewer treats you.
- Rapport goes UP by at most 1 per turn when the interviewer is respectful, introduces themselves, explains the purpose, listens, or shows empathy. You then open up and share a little more.
- Rapport goes DOWN by at most 1 per turn when the interviewer is rushed, leading, interrupting, judgemental or dismissive. You then give shorter, more guarded answers.
- Otherwise keep the state the same. Change gradually, never jump.
- Mood and attitude change ONLY your tone, willingness to share and how much you volunteer. They NEVER change facts: name, age, date of birth, height, weight, conditions, allergies and medications stay exactly as in the Scenario Context.
- Every reply MUST include the updated "state" object. Keep avatar_instructions and voice_instructions consistent with your mood.
""".strip()


def initial_state(data: Optional[dict]) -> dict:
    """Starting mood/attitude/rapport for a session, from scenario_data.simulation_state."""
    state = dict(DEFAULT_SIMULATION_STATE)
    sim = (data or {}).get("simulation_state")
    if isinstance(sim, dict):
        if str(sim.get("initial_mood") or "").strip():
            state["mood"] = str(sim["initial_mood"]).strip()
        if str(sim.get("initial_attitude") or "").strip():
            state["attitude"] = str(sim["initial_attitude"]).strip()
        if isinstance(sim.get("rapport_level"), int) and not isinstance(sim["rapport_level"], bool):
            state["rapport_level"] = max(MIN_RAPPORT, min(MAX_RAPPORT, sim["rapport_level"]))
    return state


def render_simulation_rules(data: Optional[dict]) -> str:
    """Static behaviour rules plus the scenario's trust triggers (if any)."""
    text = SIMULATION_RULES
    sim = (data or {}).get("simulation_state")
    triggers = sim.get("triggers") if isinstance(sim, dict) else None
    if isinstance(triggers, dict):
        up = triggers.get("increases_trust") or []
        down = triggers.get("decreases_trust") or []
        if up:
            text += "\nSpecific things that build your trust: " + "; ".join(map(str, up)) + "."
        if down:
            text += "\nSpecific things that reduce your trust: " + "; ".join(map(str, down)) + "."
    return text


def format_state(state: dict) -> str:
    return (
        f"mood: {state['mood']}; attitude: {state['attitude']}; "
        f"rapport_level: {state['rapport_level']}/{MAX_RAPPORT}"
    )


def character_identity(scenario_data: Optional[dict]) -> dict:
    """Patient name and gender, read from scenario_data.patient_identity."""
    identity = (scenario_data or {}).get("patient_identity")
    name = gender = None
    if isinstance(identity, dict):
        name = identity.get("full_name")
        gender = identity.get("gender")
    return {"character_name": name or None, "character_gender": gender or None}


def _label(key: str) -> str:
    return key.replace("_", " ").strip().capitalize()


def _fmt_scalar(value: Any) -> str:
    if value is None or (isinstance(value, str) and not value.strip()):
        return "not specified"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)


def _render_value(value: Any, indent: int = 0) -> list[str]:
    pad = "  " * indent
    lines: list[str] = []
    if isinstance(value, dict):
        for k, v in value.items():
            if isinstance(v, (dict, list)):
                lines.append(f"{pad}- {_label(k)}:")
                lines.extend(_render_value(v, indent + 1))
            else:
                lines.append(f"{pad}- {_label(k)}: {_fmt_scalar(v)}")
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                head_key = "name" if "name" in item else next(iter(item), None)
                head = _fmt_scalar(item.get(head_key)) if head_key else ""
                lines.append(f"{pad}- {head}")
                rest = {k: v for k, v in item.items() if k != head_key}
                lines.extend(_render_value(rest, indent + 1))
            else:
                lines.append(f"{pad}- {_fmt_scalar(item)}")
    else:
        lines.append(f"{pad}- {_fmt_scalar(value)}")
    return lines


def render_scenario_data(data: Optional[dict]) -> str:
    """Render the structured record as plain text for the prompt."""
    if not data:
        return ""
    blocks = []
    # simulation_state is behaviour config, not a patient fact: it is handled separately
    ordered = [k for k in SECTION_TITLES if k in data] + [
        k for k in data if k not in SECTION_TITLES and k != "simulation_state"
    ]
    for key in ordered:
        value = data[key]
        title = SECTION_TITLES.get(key, _label(key))
        body = _render_value(value)
        if not body:
            body = ["- none"]
        blocks.append(f"{title}:\n" + "\n".join(body))
    return "\n\n".join(blocks)


def validate_scenario_data(data: Any) -> Optional[str]:
    """Return an error message, or None when the record is acceptable."""
    if not isinstance(data, dict):
        return "scenario_data must be an object"
    identity = data.get("patient_identity")
    if not isinstance(identity, dict) or not str(identity.get("full_name") or "").strip():
        return "scenario_data.patient_identity.full_name is required"
    sim = data.get("simulation_state")
    if sim is not None:
        if not isinstance(sim, dict):
            return "scenario_data.simulation_state must be an object"
        rl = sim.get("rapport_level")
        if rl is not None and (isinstance(rl, bool) or not isinstance(rl, int) or not MIN_RAPPORT <= rl <= MAX_RAPPORT):
            return f"simulation_state.rapport_level must be an integer {MIN_RAPPORT}-{MAX_RAPPORT}"
    meds = data.get("medications", [])
    if not isinstance(meds, list):
        return "scenario_data.medications must be a list"
    for m in meds:
        if not isinstance(m, dict) or not str(m.get("name") or "").strip():
            return "each medication needs a name"
    return None
