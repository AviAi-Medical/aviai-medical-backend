import httpx
import re
from agent.config import LLM_MODEL, LLM_BASE_URL, LLM_API_KEY
from .schema import DocumentLLMResp

CHAT_URL = f"{LLM_BASE_URL.rstrip('/')}/chat/completions"

SYSTEM_PROMPT = """You are scenario-DocExtractor. You extract a structured patient record from a document.
You MUST return a JSON object with exactly these fields:
- "scenario_name": a short name for the scenario
- "scenario_summary": a one or two sentence summary of the scenario
- "character_name": the full name of the patient
- "gender": "male" or "female"
- "scenario_data": an object with this structure:
  {
    "patient_identity": {
      "title": string|null, "full_name": string, "age": number|null,
      "date_of_birth": "YYYY-MM-DD"|null, "gender": string|null,
      "height_cm": number|null, "weight_kg": number|null, "marital_status": string|null
    },
    "medical_history": {
      "diagnosed_conditions": [string],
      "allergies": {"status": string}
    },
    "medications": [
      {"name": string, "dosage": string|null, "route": string|null,
       "frequency": string|null, "indication": string|null}
    ]
  }

Rules:
- Copy values EXACTLY as written in the document (names, dates, numbers, doses). Never guess or invent.
- If a value is not in the document, use null (or an empty list). Do not fill gaps.
- Convert height/weight to cm/kg if given in other units.
- OPTIONAL: only if the document describes the patient's mood or attitude in the interview, add "simulation_state": {"initial_mood": string, "initial_attitude": string, "rapport_level": integer 1-5, "triggers": {"increases_trust": [string], "decreases_trust": [string]}}. If the document says nothing about it, OMIT simulation_state entirely.
- Include any other clearly structured information (e.g. social history, presenting complaint) as extra keys inside "scenario_data" using snake_case names, as strings or lists of strings.

Return ONLY the JSON object. No extra text."""


def _strip_markdown_json(text: str) -> str:
    """
    Removes ```json ... ``` fences if the model ignores instructions.
    """
    text = text.strip()

    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    return text.strip()


async def extract_metadata(text: str) -> DocumentLLMResp:
    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Extract the structured patient record from the following document:\n\n{text}"},
        ],
        "stream": False,
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }
    headers = {"Authorization": f"Bearer {LLM_API_KEY}"}

    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post(CHAT_URL, json=payload, headers=headers)
        r.raise_for_status()

    data = r.json()

    raw_content = data["choices"][0]["message"]["content"]

    # ✅ CRITICAL FIX
    clean_json = _strip_markdown_json(raw_content)

    return DocumentLLMResp.model_validate_json(clean_json)
