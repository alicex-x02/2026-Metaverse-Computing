"""Method adapter for the functional and legacy semantic editors."""

import shutil

from scripts.run_semantic_editing import run
from src.agents.functional_agent import FunctionalAgent
from src.agents.global_agent import GlobalAgent
from src.agents.iterative_semantic_agent import IterativeAgent
from src.agents.methods.base import ExperimentMethod
from src.agents.semantic_first_agent import SemanticFirstAgent
from src.experiments.artifacts import load_json, write_json
from src.experiments.registry import read_yaml
from src.experiments.schemas import ExperimentResult, MethodContext
from src.minecraft.block_data import BlockData


class LlmAgentMethod(ExperimentMethod):
    method_id = "llm"

    def prepare(self, context: MethodContext) -> None:
        if context.config.semantic_agent is not None:
            if context.config.mode == "live" and not context.live_opt_in:
                raise ValueError("Live execution requires explicit opt-in.")
            return
        if context.config.mode not in {"mock", "observation"}:
            raise NotImplementedError("Live LLM execution is disabled in the experiment framework.")

    def run(self, context: MethodContext) -> ExperimentResult:
        if context.config.semantic_agent is not None:
            agent_class = {"v3": GlobalAgent, "v4": SemanticFirstAgent, "v5": IterativeAgent}.get(
                context.config.agent_version, FunctionalAgent)
            agent = agent_class(context)
            try:
                return agent.run()
            except Exception:
                decision = getattr(agent, "decision", None)
                if decision is not None:
                    write_json(context.output_dir / "failed_model_usage.json", decision.usage())
                if context.config.agent_version == "v4":
                    shutil.copytree(agent.output, context.output_dir / "diagnostics",
                                    ignore=shutil.ignore_patterns("api_usage.jsonl"))
                raise
            finally:
                log = agent.output / "api_usage.jsonl"
                if log.is_file() and log != context.output_dir / log.name:
                    shutil.copyfile(log, context.output_dir / log.name)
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

    def export(self, result, context, output_dir) -> None:
        super().export(result, context, output_dir)
        source = context.working_input.parent / "agent"
        if context.config.agent_version == "v4":
            # The method already persisted API usage directly in the experiment directory.
            for entry in source.iterdir():
                if entry.name == "api_usage.jsonl":
                    continue
                if entry.is_dir():
                    shutil.copytree(entry, output_dir / entry.name)
                else:
                    shutil.copyfile(entry, output_dir / entry.name)
        if (source / "environment_observation.json").is_file():
            shutil.copytree(source, output_dir, dirs_exist_ok=True)
