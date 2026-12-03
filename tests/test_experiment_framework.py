from pathlib import Path

import numpy as np
import pytest
import yaml
from test_gaussian_integration import write_demo_fixture

from scripts import run_semantic_editing
from scripts.compare_experiments import collect, compare
from scripts.run_experiment_matrix import run_matrix
from src.agents.grounding.base import GroundedRegion, GroundingInput
from src.agents.grounding.sam_adapter import SamAdapter
from src.experiments import artifacts
from src.experiments.artifacts import load_json, sha256_file
from src.experiments.registry import ROOT, read_yaml
from src.experiments.runner import execute_plan, plan_run
from src.experiments.schemas import MatrixConfig
from src.minecraft.block_data import BlockData, read_schematic


def put(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "project"
    for name in ("configs/gaussian_conversion.yml", "configs/semantic_editing.yml", "configs/models/registry.yml",
                 "configs/models/best_model_v1.yml", "configs/experiments/baseline.yml", "configs/experiments/llm.yml",
                 "configs/experiments/llm_sam.yml", "configs/agents/semantic_agent.yml", "configs/agents/editing_policy.yml"):
        put(root / name, read_yaml(ROOT / name))
    put(root / "data/scenes/registry.yml", {"scenes": {
        "new-scene": {"display_name": "Fixture", "source_type": "synthetic",
                      "input_ply": "inputs/fixture/point_cloud.ply", "roi": [[0, 0, 0], [8, 5, 5]]},
        "waiting": {"display_name": "Pending", "source_type": "pending", "input_ply": "inputs/pending/point_cloud.ply"},
    }})
    write_demo_fixture(root / "inputs/fixture")
    return root


def test_baseline_roundtrip_repeat_cache_and_summary(workspace, monkeypatch):
    out = workspace / "results"
    first = plan_run("new-scene", "baseline", 32, "cpu", root=workspace)
    before_ply = sha256_file(first.scene.input_ply)
    run1, = execute_plan(first, out, repeats=3)
    assert run1["status"] == "completed"
    assert run1["initial_reuse"] == "converted"
    p1 = Path(run1["run_dir"])
    m1 = load_json(p1 / "input_manifest.json")
    assert sha256_file(p1 / "block_data.npz") == m1["initial_block_data_sha256"]
    data = BlockData.load_npz(p1 / "block_data.npz")
    assert data.to_mock_world().blocks == read_schematic(p1 / "building.schem").to_mock_world().blocks
    assert load_json(p1 / "metrics.json")["occupancy_iou_against_initial"] == 1
    assert load_json(p1 / "metrics.json")["model_usage"]["cost_usd"] == 0

    def disallow(*args, **kwargs):
        pytest.fail("same fingerprint called the converter a second time")

    monkeypatch.setattr(artifacts, "convert", disallow)
    run2, = execute_plan(first, out)
    assert run1["run_dir"] != run2["run_dir"]
    assert run2["initial_reuse"] == "cache"
    assert Path(run1["run_dir"]).is_dir()
    assert sha256_file(first.scene.input_ply) == before_ply
    summary = workspace / "report"
    assert compare(out, summary, {"scene_id": "new-scene"})["runs"] == 2
    report = load_json(summary / "summary.json")
    assert report["groups"][0]["repeats"] == 2
    assert report["groups"][0]["metrics"]["final_block_count"]["sample_variance"] == 0
    assert len(list(summary.glob("preview-*.png"))) == 1


def test_new_scene_and_changed_source_have_distinct_identity(workspace):
    plan = plan_run("new-scene", "baseline", 32, "cpu", root=workspace)
    other = plan_run("unlisted", "baseline", 32, "cpu", input_dir=plan.scene.input_ply.parent, root=workspace)
    assert other.status == "ready"
    assert other.fingerprint != plan.fingerprint  # Unlisted input uses the whole scene without the registered ROI.
    source = plan.scene.input_ply
    payload = source.read_bytes()
    source.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
    changed = plan_run("new-scene", "baseline", 32, "cpu", root=workspace)
    assert changed.fingerprint != plan.fingerprint
    assert changed.initial.spec["ply_sha256"] != plan.initial.spec["ply_sha256"]


def test_matrix_model_profiles_and_best_status(workspace):
    put(workspace / "configs/models/best_model_v1.yml", {"status": "pending_evaluation"})
    cfg = read_yaml(ROOT / "configs/experiments/example_matrix.yml")
    cfg.update(scenes=["new-scene", "waiting"])
    output = workspace / "matrix"
    matrix = run_matrix(MatrixConfig.model_validate(cfg), output, dry_run=True, root=workspace)
    assert len(matrix["combinations"]) == 10
    assert sum(row["status"] == "ready" for row in matrix["combinations"]) == 1
    assert not output.exists()
    plan_a = plan_run("new-scene", "llm", 32, "cpu", model="gpt_a", root=workspace)
    plan_b = plan_run("new-scene", "llm", 32, "cpu", model="gpt_b", root=workspace)
    assert plan_a.model.profile_id != plan_b.model.profile_id and plan_a.fingerprint == plan_b.fingerprint
    unavailable = plan_run("new-scene", "llm_sam", 32, "cpu", root=workspace)
    assert unavailable.status == "blocked" and "pending evaluation" in " ".join(unavailable.requirements)
    attempt, = execute_plan(unavailable, output)
    run = Path(attempt["run_dir"])
    assert load_json(run / "metrics.json")["model_usage"] is None
    assert not (run / "building.schem").exists()
    assert not (output / "_initial").exists()

    models = read_yaml(workspace / "configs/models/registry.yml")
    models["profiles"]["gpt_b"].update(model_id="fixture-model", availability_status="verified")
    put(workspace / "configs/models/registry.yml", models)
    put(workspace / "configs/models/best_model_v1.yml", {
        "selected_profile": "gpt_b", "status": "selected", "selection_experiment": "fixture-selection",
        "selection_metric": "fixture-metric",
    })
    selected = plan_run("new-scene", "llm_sam", 32, "cpu", root=workspace)
    assert selected.status == "not_implemented" and selected.model.profile_id == "gpt_b"
    assert selected.describe()["actual_model_id"] is None
    rows, groups = collect(output, {"model": "best"})
    assert len(rows) == 1 and groups == []


def test_observation_adapter_never_constructs_a_client(workspace, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("offline observation constructed a live client")

    monkeypatch.setattr(run_semantic_editing, "OpenAIClient", forbidden)
    cfg = workspace / "observation.yml"
    put(cfg, {"method": "llm", "mode": "observation", "model": "gpt_b"})
    plan = plan_run("new-scene", "llm", 32, "cpu", config_path=cfg, root=workspace)
    response, = execute_plan(plan, workspace / "results")
    assert response["status"] == "completed"
    run = Path(response["run_dir"])
    assert (run / "observation.json").is_file()
    assert load_json(run / "metrics.json")["model_usage"] == {"requests": 0, "cost_usd": None}
    assert load_json(run / "run_config.json")["resolved_model_id"] is None
    assert not (run / "api_usage.jsonl").exists()


def test_grounding_indices_bound_to_expected_initial_geometry(tmp_path):
    data = BlockData(np.array([[0, 0, 0]]), np.array([0]), ("minecraft:stone",), (2, 2, 2))
    ctx = GroundingInput((), tmp_path / "point_cloud.ply", None, {}, ("wall",), data, "initial", {0: (0, 1, 0)})
    region = GroundedRegion("wall-1", "wall", (), np.array([0]), np.array([[0, 1, 0]]), .8, {}, "registered", "initial")
    region.check_registration(ctx, 1)
    region.voxel_coordinates = np.array([[3, 0, 0]])
    with pytest.raises(ValueError, match="local coordinates"):
        region.check_registration(ctx, 1)
    with pytest.raises(NotImplementedError, match="No registered MobileSAM results"):
        SamAdapter().ground(ctx)
