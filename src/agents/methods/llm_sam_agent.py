"""Run the same functional editor with registered voxel-mask candidates."""

from src.agents.grounding.base import GroundingInput
from src.agents.methods.llm_agent import LlmAgentMethod
from src.experiments.schemas import MethodContext
from src.geometry.gaussian_voxelization import sha256_file


class LlmSamMethod(LlmAgentMethod):
    method_id = "llm_sam"

    def prepare(self, context: MethodContext) -> None:
        super().prepare(context)
        if context.config.agent_version in {"v4", "v5"}:
            return
        provider = context.grounding_provider
        if provider is None or context.config.semantic_agent is None:
            raise ValueError("Method 03 requires validated masks and a functional Agent configuration.")
        context.grounded_regions = tuple(provider.ground(GroundingInput(
            context.reference_images, context.input_ply, context.camera_metadata, context.coordinate_transform,
            ("wall", "roof"), context.initial, sha256_file(context.working_input / "block_data.npz"),
        )))
