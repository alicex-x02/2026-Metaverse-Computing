import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from scripts.run_semantic_editing import run
from src.agents.editing_tools import TOOLS, EditingTools, make_candidates, tool_schemas
from src.agents.semantic_editing import Edit, EditPlan, LivePlanner
from src.geometry.block_observation import BlockGeometry
from src.geometry.editing_preview import render_view
from src.minecraft.block_data import BlockData, read_schematic, write_schematic
from src.minecraft.mock_world import MockWorld

CONFIG = Path(__file__).resolve().parents[1] / "configs/semantic_editing.yml"


def cube() -> BlockData:
    world = MockWorld()
    for pos in np.ndindex(6, 6, 6):
        if 0 in pos or 5 in pos:
            world.set_block(pos, "minecraft:smooth_stone")
    return BlockData.from_mock_world(world, (6, 6, 6))


@pytest.fixture
def tools(tmp_path):
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    data = cube()
    regions, masks = make_candidates(BlockGeometry(data))
    return EditingTools(data, regions, masks, config["palette"], config, tmp_path)


def test_partition_and_material_replacement_and_rollback(tools):
    occupied_masks = [tools.masks[r.region_id] for r in tools.regions.values() if r.editable]
    assert sum(map(len, occupied_masks)) == len(set.union(*occupied_masks))
    assert set.union(*occupied_masks) == tools.exterior
    region = next(iter(tools.regions))
    result = tools.call("replace_region_material", {"region_id": region, "block_id": "minecraft:bricks"})
    assert result.ok and result.data["changed"] == len(tools.masks[region])
    assert tools.validate_geometry_preservation()["exterior_preservation"] == 1.0
    assert {p for p, state in tools.world.blocks.items() if state == "minecraft:bricks"} == tools.masks[region]
    assert tools.call("rollback_last_edit", {}).data["rolled_back"] == len(tools.masks[region])
    assert tools.world.blocks == tools.initial


def test_refined_candidates_partition_exterior(tools):
    regions, masks = make_candidates(tools.geometry, refine=True)
    occupied = [set(map(tuple, masks[region.region_id])) for region in regions if region.editable]
    assert set.union(*occupied) == tools.exterior
    assert sum(map(len, occupied)) == len(tools.exterior)
    assert any(region.candidate_kind in {"raised_cap", "roof_plateau"} for region in regions)


def test_protection_state_and_explicit_entrance(tools):
    args = {"position": [0, 0, 0], "block_id": "minecraft:air"}
    assert not tools.call("set_block", args).ok
    assert not tools.call("set_block", {"position": [-1, 0, 0], "block_id": "minecraft:bricks"}).ok
    assert not tools.call("set_block", {"position": [0, 0, 0], "block_id": "minecraft:oak_log[axis=w]"}).ok
    assert not tools.call("set_block", {"position": [0, 0, 0], "block_id": "minecraft:nonexistent"}).ok
    assert tools.world.blocks == tools.initial

    size = tools.source.dimensions
    selected = next(r for r in tools.regions.values() if r.candidate_kind == "wall_neg_x")
    tools.config["features"]["geometry_preservation_constraint"] = False
    tools.config["editable_geometry_regions"] = [selected.region_id]
    fresh = EditingTools(tools.source, list(tools.regions.values()),
                         {key: np.array(sorted(values)) for key, values in tools.masks.items()},
                         tools.palette, tools.config, tools.output)
    params = {"region_id": selected.region_id, "parameters": {"bounding_box": {"min": [0, 1, 2], "max": [0, 2, 2]}}}
    assert fresh.call("create_entrance", params).ok
    assert fresh.validate_openings() == {"valid": True, "checked": 1, "clear_two_blocks_high": [True]}
    assert fresh.blocks().dimensions == size
    assert fresh.get_edit_diff()["removed"] == 2
    assert fresh.validate_geometry_preservation()["protected_violations"] == 0
    assert fresh.call("rollback_last_edit", {}).data["rolled_back"] == 2


def test_tool_schema_and_reachability(tools):
    assert {item["name"] for item in tool_schemas()} == set(TOOLS)
    result = tools.call("validate_reachability", {"start": [1, 1, 1], "end": [4, 1, 4]})
    assert result.ok and result.data["reachable"]
    assert not tools.call("validate_reachability", {"start": [0, 1, 1], "end": [4, 1, 4]}).data["reachable"]
    assert not tools.call("inspect_region", {"region_id": "R001", "extra": 1}).ok
    assert not tools.call("unknown", {}).ok
    assert tools.call("get_cross_section", {"axis": "y", "index": 2}).data["occupied_count"] == 20
    assert tools.call("get_floorplan", {"level": 2}).data["remaining_axes"] == ["x", "z"]


def test_pixel_projection_and_export(tools, tmp_path):
    data = tools.source
    path = tmp_path / "front.png"
    info = render_view(data, "front", path, tools.colors())
    point = np.array([2, 2, 0])
    pixel = (point @ np.array(info["basis_xyz"]))[:2] * info["scale"] * [1, -1] + info["pixel_origin"]
    with np.load(path.with_suffix(".pixels.npz"), allow_pickle=False) as pixels:
        code = pixels["block_index"][round(pixel[1]), round(pixel[0])]
    assert tuple(np.unravel_index(code - 1, data.dimensions)) == tuple(point)
    data.offset = (4, 9, -1)
    path = tmp_path / "export.schem"
    write_schematic(data, path)
    restored = read_schematic(path)
    assert restored.dimensions == data.dimensions and restored.offset == data.offset
    assert restored.to_mock_world().blocks == data.to_mock_world().blocks


def test_mock_pipeline_end_to_end(tmp_path):
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    config.update(source_dir="source", image_dir="images", reference_selection="selection")
    for folder in ("source", "images", "selection"):
        (tmp_path / folder).mkdir()
    data = cube()
    data.save_npz(tmp_path / "source/block_data.npz")
    write_schematic(data, tmp_path / "source/building.schem")
    for i in range(6):
        name = f"photo{i}.jpg"
        Image.new("RGB", (32, 24), (i * 5, 50, 80)).save(tmp_path / "images" / name)
        (tmp_path / "selection" / f"{i:02d}_{name}").touch()
    destination = tmp_path / "edited"
    run(config, destination, root=tmp_path)
    metrics = json.loads((destination / "evaluation_metrics.json").read_text())
    assert metrics["valid"] and metrics["api_requests_this_run"] == 0
    assert metrics["before"]["blocks"] == metrics["after"]["blocks"]
    assert metrics["diff"]["material_changed"] > 0
    assert read_schematic(destination / "after_building.schem").material_distribution() == metrics["after"]["materials"]
    assert (destination / "before_after_comparison.png").is_file()
    assert Image.open(destination / "before_after_comparison.png").size == (1650, 892)
    assert all((destination / f"after_{view}.png").is_file() for view in ("front", "back", "left", "right", "top", "isometric"))
    compile((destination / "generated_edit.py").read_text(), "generated_edit.py", "exec")


def test_live_executor_mock_rejects_unplanned_edits_and_observes_results(tools):
    region = next(iter(tools.regions))
    other = next(name for name in tools.regions if name != region)

    class FakeClient:
        calls = 0

        def tool_turn(self, agent, prompt, specifications, budget):
            self.calls += 1
            if self.calls == 1:
                return [
                    {"name": "replace_region_material", "arguments": {"region_id": other, "block_id": "minecraft:bricks"}},
                    {"name": "inspect_region", "arguments": {"region_id": region}},
                ]
            assert "Pair outside approved plan" in prompt and "material_counts" in prompt
            return [{"name": "replace_region_material",
                     "arguments": {"region_id": region, "block_id": "minecraft:bricks"}}]

    plan = EditPlan(edits=[Edit(target_region=region, semantic_label="base", intention="differentiate base",
                               evidence=["fixture"], block_id="minecraft:bricks", expected_effect="color contrast",
                               modifies_geometry=False, confidence=0.5, priority=1)])
    client = FakeClient()
    report, _ = LivePlanner(client, "structure_analysis", 1).execute(plan, tools)
    assert client.calls == 2 and report["valid"]
    assert {p for p, state in tools.world.blocks.items() if state == "minecraft:bricks"} == tools.masks[region]
