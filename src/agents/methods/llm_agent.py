"""Offline adapter to the existing Semantic Editing Agent."""

from scripts.run_semantic_editing import run
from src.agents.methods.base import ExperimentMethod
from src.experiments.artifacts import load_json
from src.experiments.registry import read_yaml
from src.experiments.schemas import ExperimentResult, MethodContext
from src.minecraft.block_data import BlockData


class LlmAgentMethod(ExperimentMethod):
    method_id = "llm"

    def prepare(self, context: MethodContext) -> None:
        if context.config.mode not in {"mock", "observation"}:
            raise NotImplementedError("Live LLM execution is disabled in the experiment framework.")

    def run(self, context: MethodContext) -> ExperimentResult:
        config = read_yaml(context.root / context.config.agent_config)
        config.update(scene=context.scene.scene_id, source_dir=str(context.working_input))
        # The older runner assumes a single JPEG dataset directory and six matched photos.
        config["features"]["original_image_input"] = False
        if context.model is not None:
            config.update(max_iterations=context.model.max_iterations, max_tool_calls=context.model.max_tool_calls)
        output = context.working_input.parent / "agent"
        observation = context.config.mode == "observation"
        run(config, output, stage="observation" if observation else "edit",
            live_perception=False, live_editing=False, root=context.root)
        if observation:
            return ExperimentResult(final=context.initial, actions=[], model_usage={"requests": 0, "cost_usd": None},
                                    validation={"agent": "observation_only"})
        return ExperimentResult(
            final=BlockData.load_npz(output / "after_block_data.npz"),
            actions=load_json(output / "executed_actions.json"),
            model_usage={"requests": 0, "cost_usd": None},
            validation={"agent": load_json(output / "validation_report.json")},
        )
