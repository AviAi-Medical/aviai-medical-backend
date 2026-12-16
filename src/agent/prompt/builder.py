from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from agent.prompt.service import PromptService
from agent.prompt.templates import STATIC_PROMPT, OUTPUT_JSON_RULES
from scenario.record import (
    RECORD_FIDELITY_RULES,
    format_state,
    initial_state,
    render_scenario_data,
    render_simulation_rules,
)
from database.model import Session as DBSession
from rich.console import Console

console = Console()
class PromptBuilder:
    """
    Builds a LangChain ChatPromptTemplate for chat with history.
    """

    def __init__(
        self,
        db: DBSession,  # Add database session
        prompt_id: str = "",
        scenario_data: dict | None = None
    ):
        # The structured record is the source of truth for the scenario context
        scenario_text = render_scenario_data(scenario_data)
        # Fetch prompts from DB if prompt_id is provided, else use default templates
        if prompt_id:
            prompt_service = PromptService(db)
            prompt_template = prompt_service.get_prompt(prompt_id)

            if prompt_template:
                static_prompt_template = prompt_template.content
                console.print(f"[green]✓ Using prompt from DB: {prompt_template.template_name} (ID: {prompt_id})[/green]")
                console.print(f"[dim]Prompt length: {len(static_prompt_template)} chars[/dim]")
            else:
                # Fallback to default template if prompt not found
                console.print(f"[yellow]⚠ Prompt ID '{prompt_id}' not found, using default STATIC_PROMPT[/yellow]")
                static_prompt_template = STATIC_PROMPT
        else:
            # Use default template if no prompt_id provided
            console.print(f"[dim]No prompt_id provided, using default STATIC_PROMPT[/dim]")
            static_prompt_template = STATIC_PROMPT

        # Fill placeholders using safe string replacement (not .format())
        # This prevents issues when prompt templates contain JSON examples with curly braces
        self.system_prompt = static_prompt_template
        # Older prompts stored in the DB may still contain these placeholders: blank them
        self.system_prompt = self.system_prompt.replace("{personal_characteristics}", "")
        self.system_prompt = self.system_prompt.replace("{attitude_in_interview}", "")
        self.system_prompt = self.system_prompt.replace("{rule_interview}", "")
        self.system_prompt = self.system_prompt.replace("{scenario_text}", scenario_text)
        if not scenario_text.strip():
            console.print("[bold red]✗ Scenario text is EMPTY - the AI has no patient record and will invent one[/bold red]")

        # Safety net: a DB prompt without {scenario_text} would silently drop the patient
        # record and the model would invent one. Always make sure it is present.
        if scenario_text.strip() and scenario_text.strip() not in self.system_prompt:
            console.print("[yellow]⚠ Prompt template has no {scenario_text} placeholder - appending the patient record[/yellow]")
            self.system_prompt += "\n\n[Scenario Context]\n" + scenario_text

        # Applies to structured records and to text-only records (same "Patient Identity:" layout)
        if scenario_data or scenario_text.strip():
            self.system_prompt += "\n\n" + RECORD_FIDELITY_RULES
        self.system_prompt += "\n\n" + render_simulation_rules(scenario_data)

        # Print exactly what the model will receive (before brace-escaping), once per interview
        self._log_full_prompt(self.system_prompt, scenario_data)

        # Escape any remaining curly braces for LangChain template compatibility
        # LangChain interprets {} as template variables, so we need {{ and }} for literal braces
        self.system_prompt = self.system_prompt.replace("{", "{{").replace("}", "}}")

    @staticmethod
    def _log_full_prompt(system_prompt: str, scenario_data: dict | None) -> None:
        # markup=False: the prompt contains [Square Brackets] that rich would treat as markup
        bar = "=" * 30
        console.print(f"{bar} FULL PROMPT: SYSTEM MESSAGE 1 {bar}", style="bold magenta", markup=False)
        console.print(system_prompt, markup=False, highlight=False)
        console.print(f"{bar} FULL PROMPT: SYSTEM MESSAGE 2 (output rules) {bar}", style="bold magenta", markup=False)
        console.print(OUTPUT_JSON_RULES.replace("{{", "{").replace("}}", "}"), markup=False, highlight=False)
        console.print(f"{bar} FULL PROMPT: SYSTEM MESSAGE 3 (sent every turn) {bar}", style="bold magenta", markup=False)
        console.print("[Your Current State]\n" + format_state(initial_state(scenario_data)) + "  (updates each turn)", markup=False, highlight=False)
        console.print(f"{bar} END FULL PROMPT {bar}", style="bold magenta", markup=False)

    def build(self) -> ChatPromptTemplate:
        """
        Returns a ChatPromptTemplate equivalent to:

        system -> history -> user input
        """
        return ChatPromptTemplate.from_messages(
            [
                ("system", self.system_prompt),
                ("system", OUTPUT_JSON_RULES),
                MessagesPlaceholder(variable_name="history"),
                # live mood/attitude/rapport, refreshed every turn (not stored in history)
                ("system", "[Your Current State]\n{sim_state}"),
                ("human", "{input}"),
            ]
        )