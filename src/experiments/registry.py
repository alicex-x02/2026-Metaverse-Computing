"""Read scene and model registries without consulting external services."""

from pathlib import Path

import yaml

from src.experiments.schemas import BestModel, MethodConfig, ModelProfile, Scene

ROOT = Path(__file__).resolve().parents[2]


def read_yaml(path: Path) -> dict:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in {path}: {error}") from error
    if not isinstance(value, dict):
        raise TypeError(f"Expected a YAML mapping in {path}")
    return value


def scene_settings(root: Path, config: MethodConfig, scene_id: str, input_dir: Path | None) -> tuple[Scene, dict]:
    registry = read_yaml(root / config.scene_registry)
    row = registry.get("scenes", {}).get(scene_id)
    if row is None and input_dir is None:
        raise ValueError(f"Unknown scene {scene_id!r}. Register it or specify --input-dir.")
    if row is None:
        row = {"display_name": scene_id, "input_ply": input_dir / "point_cloud.ply", "source_type": "local"}
    scene = Scene.model_validate({"scene_id": scene_id, **row})
    if scene.scene_id != scene_id:
        raise ValueError("Scene registry key and scene_id differ.")
    p = (root / scene.input_ply).resolve()
    if input_dir is not None:
        directory = input_dir.resolve()
        p = directory / "point_cloud.ply"
        if p != (root / scene.input_ply).resolve():
            # An override may be an entirely different reconstruction.
            scene = Scene(scene_id=scene_id, display_name=scene.display_name, input_ply=p, source_type="local_override")
    scene.input_ply = p
    scene.status = "available" if p.is_file() else "pending_input"
    return scene, registry.get("legacy_conversions", {}).get(scene_id, {})


def model_settings(root: Path, config: MethodConfig, requested: str | None) -> tuple[ModelProfile | None, str | None]:
    if requested is None:
        return None, None
    profiles = read_yaml(root / config.model_registry)["profiles"]
    use_best = requested == "best"
    if use_best:
        best = BestModel.model_validate(read_yaml(root / config.best_model))
        if best.status != "selected" or not all((best.selected_profile, best.selection_experiment,
                                                 best.selection_metric)):
            return None, "Best model selection is pending evaluation."
        requested = best.selected_profile
    if requested not in profiles:
        return None, f"Unknown model profile: {requested}."
    profile = ModelProfile.model_validate({"profile_id": requested, **profiles[requested]})
    if profile.profile_id != requested:
        raise ValueError("Model registry key and profile_id differ.")
    if use_best and (profile.availability_status != "verified" or not profile.model_id):
        return None, "The selected best profile has no verified model ID."
    if use_best and best.resolved_model_id and best.resolved_model_id != profile.model_id:
        return None, "The registry model ID differs from the selected best model record."
    return profile, None
