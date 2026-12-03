"""Deterministic no-edit baseline."""

import shutil
from pathlib import Path

from src.agents.methods.base import ExperimentMethod
from src.experiments.schemas import ExperimentResult, MethodContext


class BaselineMethod(ExperimentMethod):
    method_id = "baseline"

    def run(self, context: MethodContext) -> ExperimentResult:
        return ExperimentResult(final=context.initial, actions=[], model_usage={"requests": 0, "cost_usd": 0})

    def export(self, result: ExperimentResult, context: MethodContext, output_dir: Path) -> None:
        super().export(result, context, output_dir)
        # Retain the source NPZ bytes as well as the unchanged block states.
        shutil.copyfile(context.working_input / "block_data.npz", output_dir / "block_data.npz")
