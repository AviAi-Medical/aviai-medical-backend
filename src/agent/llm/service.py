import json
import re
from langchain_core.runnables.history import RunnableWithMessageHistory

from agent.history.service import get_session_history
from agent.prompt.templates import STATIC_PROMPT
from rich.console import Console
from agent.llm.schema import LLMResponse, SimulationState
from scenario.record import DEFAULT_SIMULATION_STATE, MAX_RAPPORT, MIN_RAPPORT, format_state

console = Console()

class LLMService:
    """
    High-level LLM service that handles:
    - history-aware invocation
    - session handling
    - output sanitization
    """

    def __init__(
        self,
        chat_chain: RunnableWithMessageHistory,
        session_id: str,
        initial_state: dict | None = None
    ):
        self.chat_chain = chat_chain
        self.session_id = session_id
        # live mood / attitude / rapport, updated after every turn
        self.state = dict(initial_state or DEFAULT_SIMULATION_STATE)

    def _update_state(self, new_state: SimulationState | None) -> SimulationState:
        """Apply the model's proposed state, limiting rapport to a 1-step change per turn."""
        if new_state is not None:
            current = self.state["rapport_level"]
            step = max(-1, min(1, new_state.rapport_level - current))
            self.state = {
                "mood": new_state.mood.strip() or self.state["mood"],
                "attitude": new_state.attitude.strip() or self.state["attitude"],
                "rapport_level": max(MIN_RAPPORT, min(MAX_RAPPORT, current + step)),
            }
        return SimulationState(**self.state)

    def parse_response(self, response: str) -> LLMResponse:
        """
        Parse and clean the LLM response.

        Args:
            response (str): raw LLM response
        """
        default_response = LLMResponse(
            response="I'm sorry, I didn't quite understand that. Could you please repeat?",
            avatar_instructions="neutral",
            voice_instructions="neutral"
        )

        try:
            # 1. Extract content safely
            content = response.content if hasattr(response, "content") else str(response)

            # 2. Fix smart quotes and special characters
            content = content.replace('\u201c', '"').replace('\u201d', '"')
            content = content.replace('\u2018', "'").replace('\u2019', "'")
            content = content.replace('\u2026', '...')
            content = content.replace("'", "'")  # Replace curly apostrophe

            # 3. Fix newlines inside JSON strings (invalid JSON)
            # Replace literal newlines with spaces, preserving escaped \n
            content = re.sub(r'(?<!\\)\n', ' ', content)
            content = re.sub(r'\s+', ' ', content)

            # 4. Find start of JSON object
            start = content.find('{')
            if start == -1:
                raise ValueError("No JSON object found")

            # 5. Ensure JSON has closing brace (fix truncated responses)
            json_content = content[start:]
            if json_content.count('{') > json_content.count('}'):
                json_content = json_content.rstrip() + '}'

            # 6. Parse only the first JSON object, ignoring trailing garbage
            decoder = json.JSONDecoder(strict=False)
            data, _ = decoder.raw_decode(json_content, 0)

            # 7. Validate and return
            if not isinstance(data, dict) or "response" not in data:
                raise ValueError("Invalid JSON structure")

            data.setdefault("avatar_instructions", "neutral")
            data.setdefault("voice_instructions", "neutral")

            # A malformed state must not discard an otherwise good reply
            try:
                state = SimulationState(**data["state"]) if isinstance(data.get("state"), dict) else None
            except Exception:
                state = None
            data["state"] = None

            result = LLMResponse(**data)
            result.state = state
            return result

        except Exception as e:
            console.log(f"[red]Parse error: {e}[/red]")

            # Fallback: extract fields using regex
            try:
                content = response.content if hasattr(response, "content") else str(response)

                # Extract all three fields
                resp_match = re.search(r'"response"\s*:\s*"((?:[^"\\]|\\.)*)"', content, re.DOTALL)
                voice_match = re.search(r'"voice_instructions"\s*:\s*"((?:[^"\\]|\\.)*)"', content, re.DOTALL)
                avatar_match = re.search(r'"avatar_instructions"\s*:\s*"((?:[^"\\]|\\.)*)"', content, re.DOTALL)
                gesture_match = re.search(r'"gesture"\s*:\s*"([^"]*)"', content)

                if resp_match:
                    resp_text = resp_match.group(1)
                    # Clean up escape sequences
                    resp_text = resp_text.replace('\\n', ' ').replace('\\r', ' ')
                    resp_text = re.sub(r'\s+', ' ', resp_text).strip()

                    voice_text = voice_match.group(1) if voice_match else "neutral"
                    avatar_text = avatar_match.group(1) if avatar_match else "neutral"

                    console.log(f"[green]Fallback extraction successful[/green]")
                    return LLMResponse(
                        response=resp_text,
                        avatar_instructions=avatar_text,
                        voice_instructions=voice_text,
                        gesture=gesture_match.group(1) if gesture_match else "none"
                    )
            except Exception as fallback_error:
                console.log(f"[red]Fallback failed: {fallback_error}[/red]")

            return default_response


    def get_response(self, text: str) -> LLMResponse:
        """
        Generate a response from the LLM with conversation history.

        Args:
            text (str): user input

        Returns:
            str: cleaned assistant response
        """
        response = self.chat_chain.invoke(
            {"input": text, "sim_state": format_state(self.state)},
            config={"session_id": self.session_id},
        )

        content = response.content if hasattr(response, "content") else str(response)
        console.log(f"[cyan]Response content: {content}[/cyan]")

        # Handle empty or invalid responses from LLM
        if not content or content.strip() in ["", "{}", "null", "None"]:
            console.log(f"[red]LLM returned empty/invalid response, using default[/red]")
            console.log(f"Response metadata: {getattr(response, 'response_metadata', None)}")
            # Drop this exchange: an empty assistant message makes later requests fail
            del get_session_history(self.session_id).messages[-2:]
            return LLMResponse(
                response="I'm sorry, could you please repeat your question?",
                avatar_instructions="neutral",
                voice_instructions="Speak with a calm, professional tone",
                state=SimulationState(**self.state)
            )

        llm_response = self.parse_response(response)
        llm_response.state = self._update_state(llm_response.state)
        return llm_response

        