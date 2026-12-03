import json
from pathlib import Path

from src.agents.functional_agent import (
    Critique,
    FunctionalAgent,
    LiveDecision,
    Plan,
    Step,
)
from src.agents.functional_tools import Command, EditPolicy, Patch
from src.agents.semantic_editing import Alignment, Component, Observation, mock_summary
from src.experiments.registry import ROOT, read_yaml
from src.experiments.schemas import MethodConfig, MethodContext, ModelProfile, Scene
from src.geometry.editing_preview import render_view
from src.minecraft.block_data import BlockData
from src.minecraft.mock_world import MockWorld


def synthetic_context(output: Path) -> tuple:
    world = MockWorld()
    for x in range(3, 12):
        for y in range(7):
            for z in range(4, 12):
                world.set_block((x, y, z), "minecraft:stone_bricks")
    for z in (2, 3):
        world.set_block((7, 0, z), "minecraft:stone_bricks")
    for y in (1, 2):
        world.set_block((7, y, 4), "minecraft:oak_planks")
        world.blocks.pop((7, y, 5))
    window = {(x, y, 4) for x in (5, 6) for y in (3, 4)}
    for p in window:
        world.set_block(p, "minecraft:glass")
    world.blocks.pop((9, 3, 11))
    world.set_block((5, 7, 9), "minecraft:stone_bricks")
    world.set_block((13, 5, 12), "minecraft:stone_bricks")
    initial = BlockData.from_mock_world(world, (15, 9, 15))
    working = output / "input"
    working.mkdir(parents=True, exist_ok=False)
    reference = working / "synthetic_reference.png"
    colors = {"minecraft:stone_bricks": [115, 116, 114], "minecraft:glass": [170, 200, 205]}
    render_view(initial, "isometric", reference, colors)
    scene = Scene(scene_id="synthetic-functional", display_name="Packed shell fixture", input_ply=working / "missing.ply",
                  source_type="synthetic", metadata={"reference_type": "synthetic_voxel_example"})
    ctx = MethodContext(root=ROOT, scene=scene, initial=initial, working_input=working, input_ply=scene.input_ply,
                        coordinate_transform={}, reference_images=(reference,), camera_metadata=None,
                        config=MethodConfig(method="llm", mode="mock", semantic_agent=Path("configs/agents/semantic_agent.yml")),
                        model=None, grounding_provider=None, seed=None, output_dir=output, palette=colors)
    from src.agents.grounding.geometry_provider import geometry_candidates

    regions = {key: value for key, value in geometry_candidates(initial).items() if key == "I001"}
    regions.update({
        "WALL": Patch({(8, y, 4) for y in (2, 3, 4)}, "wall", "wall"),
        "REPAIR": Patch({(9, 3, 11)}, "small_gap", "wall"),
        "FLOAT": Patch({(13, 5, 12)}, "isolated", "isolated"),
        "DOOR": Patch({(7, y, 4) for y in (1, 2)}, "door", "door"),
        "WINDOW": Patch(window, "window", "window"),
        "ROOF": Patch({(5, 6, 8)}, "roof", "roof"),
        "SLAB": Patch({(10, 6, 8)}, "slab", "slab"),
        "RAIL": Patch({(5, 6, 10), (6, 6, 10)}, "railing", "railing"),
    })
    semantic, _ = mock_summary([], None)
    all_labels = {patch.label for patch in regions.values() if patch.label != "interior"}
    semantic.semantic_components = [
        Component(label=label, shape="fixture", apparent_material="synthetic test material",
                  evidence=Observation(description="Synthetic ground truth", status="observed", confidence=1, image_ids=["S1"]))
        for label in sorted(all_labels)
    ]
    alignments = [Alignment(component=patch.label, region_ids=[key], supporting_image_ids=["S1"],
                            evidence="Synthetic fixture mask", status="inferred", confidence=1)
                  for key, patch in regions.items() if key != "I001"]
    steps = [
        Step(stage="appearance", command=Command(tool="inspect_region", region_id="WALL")),
        Step(stage="appearance", command=Command(tool="replace_region_material", region_id="WALL", block_id="minecraft:bricks")),
        Step(stage="structure", command=Command(tool="remove_isolated_blocks", region_id="FLOAT")),
        Step(stage="structure", command=Command(tool="repair_surface", region_id="REPAIR", block_id="minecraft:stone_bricks")),
        Step(stage="functional", command=Command(tool="place_door", region_id="DOOR", position=[7, 1, 4],
                                               facing="north", block_id="minecraft:oak_door")),
        Step(stage="functional", command=Command(tool="replace_window_with_panes", region_id="WINDOW",
                                               block_id="minecraft:glass_pane")),
        Step(stage="functional", command=Command(tool="refine_sloped_roof", region_id="ROOF", facing="south",
                                               block_id="minecraft:stone_brick_stairs")),
        Step(stage="functional", command=Command(tool="place_slab", region_id="SLAB", half="bottom",
                                               block_id="minecraft:stone_brick_slab")),
        Step(stage="functional", command=Command(tool="place_railing", region_id="RAIL", block_id="minecraft:oak_fence")),
        Step(stage="hollowing", command=Command(tool="hollow_interior", region_id="I001")),
    ]
    feedback = [Critique(verdict="refine", observations=["Synthetic reversible change"], steps=[
        Step(stage="appearance", command=Command(tool="replace_region_material", region_id="WALL",
                                                block_id="minecraft:white_concrete")),
        Step(stage="appearance", command=Command(tool="rollback_last_edit")),
    ])]
    return ctx, regions, Plan(alignments=alignments, steps=steps), semantic, feedback


def run_fixture(output: Path):
    ctx, regions, plan, semantic, feedback = synthetic_context(output)
    agent = FunctionalAgent(ctx, regions=regions, demonstration=plan, mock_perception=semantic, mock_feedback=feedback)
    return agent.run(), agent


def test_synthetic_feedback_functional_export_and_hollowing(tmp_path):
    result, agent = run_fixture(tmp_path)
    v = result.validation["agent"]
    assert v["valid"]
    assert v["functional_blocks"]["valid_door_count"] == 1
    assert v["functional_blocks"]["valid_window_region_count"] == 1
    assert v["functional_blocks"]["functional_stairs_count"] == 1
    assert v["functional_blocks"]["valid_slab_count"] == 1
    assert v["functional_blocks"]["valid_railing_count"] == 2
    assert v["interior"]["removed_interior_blocks"] > 0
    assert v["navigation"]["external_to_interior_reachable"]
    assert v["navigation"]["entrances"][0]["closed"]["reachable"] is False
    assert agent.editor.blocks[(8, 3, 4)] == "minecraft:bricks"
    assert (agent.output / "pipeline_comparison.png").is_file()
    assert json.loads((agent.output / "semantic_agent_metrics.json").read_text())["rollback_count"] == 1


def test_live_budget_ceiling_reserves_count_and_generation_without_calling_api(tmp_path, monkeypatch):
    ctx, *_ = synthetic_context(tmp_path)
    ctx.live_opt_in = True
    profile_data = read_yaml(ROOT / "configs/models/registry.yml")["profiles"]["gpt_c"]
    ctx.model = ModelProfile(profile_id="gpt_c", **{**profile_data, "api_budget_usd": 0.001})

    class NoRequests:
        def __init__(self, *args):
            pass

        def generate(self, *args, **kwargs):
            raise AssertionError("A request exceeded the allowed budget")

    monkeypatch.setattr("src.agents.functional_agent.OpenAIClient", NoRequests)
    policy = EditPolicy.model_validate(read_yaml(ROOT / "configs/agents/editing_policy.yml"))
    live = LiveDecision(ctx, policy, tmp_path)
    import pytest

    with pytest.raises(ValueError, match="ceiling reached"):
        live.request("planning", "fixture", Plan, ())
    assert live.reserved == 0 and not live.calls
