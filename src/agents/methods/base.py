"""Common experiment method lifecycle and export."""

import shutil
from abc import ABC, abstractmethod
from pathlib import Path

from src.experiments.schemas import ExperimentResult, MethodContext
from src.geometry.editing_preview import render_view
from src.minecraft.block_data import write_schematic


class ExperimentMethod(ABC):
    method_id: str

    def prepare(self, context: MethodContext) -> None:
        """Validate or prepare a private workspace before run."""

    @abstractmethod
    def run(self, context: MethodContext) -> ExperimentResult:
        """Execute the method with a private copy of the initial geometry."""

    def export(self, result: ExperimentResult, context: MethodContext, output_dir: Path) -> None:
        if result.final is None:
            raise ValueError("A completed method must return BlockData.")
        result.final.save_npz(output_dir / "block_data.npz")
        write_schematic(result.final, output_dir / "building.schem")
        render_view(result.final, "isometric", output_dir / "preview.png", context.palette)
        for name in ("agent_trace.jsonl", "api_usage.jsonl", "observation.json", "semantic_regions.json"):
            src = context.working_input.parent / "agent" / name
            if src.is_file():
                shutil.copyfile(src, output_dir / name)
