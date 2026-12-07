"""Configuration and method boundary for offline experiments."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from src.minecraft.block_data import BlockData

Slug = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{0,79}$")]
Axis = Literal["+X", "-X", "+Y", "-Y", "+Z", "-Z"]
Resolution = Literal[32, 64, 128]
Backend = Literal["cpu", "auto", "gpu"]
ROI = tuple[tuple[float, float, float], tuple[float, float, float]]


class StrictConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Scene(StrictConfig):
    scene_id: Slug
    display_name: str
    input_ply: Path
    source_type: str
    source_url: str | None = None
    license: str | None = None
    reference_images: list[Path] = Field(default_factory=list)
    cameras: Path | None = None
    coordinate_system: Path | None = None
    roi: ROI | None = None
    up_axis: Axis | None = None
    supported_resolutions: list[Resolution] = Field(default_factory=lambda: [32, 64, 128])
    status: Literal["available", "pending_input"] = "pending_input"
    metadata: dict = Field(default_factory=dict)


class ModelProfile(StrictConfig):
    profile_id: Slug
    provider: str
    model_id: str | None = None
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] = "medium"
    max_output_tokens: int = Field(default=1600, gt=0)
    max_tool_calls: int = Field(default=24, ge=8)
    max_iterations: int = Field(default=2, ge=1, le=3)
    api_budget_usd: float = Field(default=1, ge=0)
    supported_features: list[str] = Field(default_factory=list)
    availability_status: Literal["pending_verification", "verified", "unavailable"] = "pending_verification"


class BestModel(StrictConfig):
    selected_profile: Slug | None = None
    status: Literal["pending_evaluation", "selected"] = "pending_evaluation"
    selection_experiment: str | None = None
    selection_metric: str | None = None
    resolved_model_id: str | None = None
    selection_scene: str | None = None
    selection_rationale: str | None = None
    provisional: bool = True
    estimated_cost_usd: float | None = None
    selection_status: Literal["pending", "provisional", "confirmed"] = "pending"
    evidence: dict[str, str] = Field(default_factory=dict)
    actual_model_id: str | None = None
    agent_version: Literal["v1", "v2"] = "v1"
    selection_run_ids: list[str] = Field(default_factory=list)
    rubric_version: str | None = None


class MethodConfig(StrictConfig):
    method: Literal["baseline", "llm", "llm_sam"]
    mode: Literal["baseline", "live", "mock", "observation"] = "baseline"
    model: Slug | None = None
    scene_registry: Path = Path("data/scenes/registry.yml")
    model_registry: Path = Path("configs/models/registry.yml")
    best_model: Path = Path("configs/models/best_model.yml")
    gaussian_config: Path = Path("configs/gaussian_conversion.yml")
    agent_config: Path = Path("configs/semantic_editing.yml")
    semantic_agent: Path | None = None
    grounding: Literal["sam"] | None = None
    sam_manifest: Path | None = None
    live_budget_phase: Slug | None = None
    focus_run: Path | None = None
    max_iterations: Literal[1, 3, 5, 10] | None = None
    early_stopping: bool = True
    resume_checkpoint: Path | None = None
    shared_perception: Path | None = None
    agent_version: Literal["v1", "v2", "v3", "v4", "v5"] = "v1"


class MatrixMethod(StrictConfig):
    id: Literal["baseline", "llm", "llm_sam"]
    models: list[Slug] = Field(default_factory=list)
    config: Path | None = None


class MatrixConfig(StrictConfig):
    scenes: list[Slug] = Field(min_length=1)
    resolutions: list[Resolution] = Field(min_length=1)
    backend: Backend = "cpu"
    methods: list[MatrixMethod] = Field(min_length=1)
    repeats: int = Field(default=1, ge=1)
    seed: int | None = None


@dataclass
class MethodContext:
    root: Path
    scene: Scene
    initial: BlockData
    working_input: Path
    input_ply: Path
    coordinate_transform: dict
    reference_images: tuple[Path, ...]
    camera_metadata: Path | None
    config: MethodConfig
    model: ModelProfile | None
    grounding_provider: object | None
    seed: int | None
    output_dir: Path
    palette: dict
    live_opt_in: bool = False
    voxel_correspondence: Path | None = None
    campaign_id: str = "kirke-live-pilot-v1"
    budget_phase: str = "comparison"
    grounded_regions: tuple = ()


@dataclass
class ExperimentResult:
    final: BlockData | None = None
    status: Literal["completed", "blocked", "not_implemented", "failed"] = "completed"
    actions: list | None = None
    runtime_seconds: float | None = None
    model_usage: dict | None = None
    validation: dict = field(default_factory=dict)
    error: str | None = None
