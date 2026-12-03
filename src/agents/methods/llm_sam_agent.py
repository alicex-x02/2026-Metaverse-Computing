"""Future LLM editing with registered SAM regions."""

from src.agents.methods.llm_agent import LlmAgentMethod
from src.experiments.schemas import ExperimentResult, MethodContext


class LlmSamMethod(LlmAgentMethod):
    method_id = "llm_sam"

    def prepare(self, context: MethodContext) -> None:
        raise NotImplementedError("SAM grounding has no selected implementation.")

    def run(self, context: MethodContext) -> ExperimentResult:
        raise NotImplementedError("SAM grounding has no selected implementation.")
