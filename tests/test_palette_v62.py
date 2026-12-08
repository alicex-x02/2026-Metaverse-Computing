import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image
from skimage.color import deltaE_ciede2000, rgb2lab

from src.agents.frozen_material_agent_v62 import Plan, loaded, replace, validate_plan
from src.agents.grounding.canonicalization_v6 import array_mask, local_states
from src.agents.material_retrieval_v62 import retrieve, sample, scores
from src.minecraft.block_data import BlockData, read_schematic, write_schematic
from src.minecraft.palette_v62 import (
    ASSETS,
    FACES,
    Assets,
    build,
    classify,
    validate_client,
    variants,
    verify_registry,
)


@pytest.mark.parametrize(("first", "second", "expected"), [
    ((50, 2.6772, -79.7751), (50, 0, -82.7485), 2.0425),
    ((50, 3.1571, -77.2803), (50, 0, -82.7485), 2.8615),
    ((50, 2.8361, -74.0200), (50, 0, -82.7485), 3.4412),
    ((50, -1.3802, -84.2814), (50, 0, -82.7485), 1.0000),
])
def test_ciede2000_reference_pairs(first, second, expected):
    assert float(deltaE_ciede2000(first, second)) == pytest.approx(expected, abs=5e-5)


def jar(tmp_path):
    target = tmp_path/"client.jar"
    with ZipFile(target, "w") as archive:
        archive.writestr("version.json", '{"id":"1.19.2"}')
        shape = {"from": [0, 0, 0], "to": [16, 16, 16],
                 "faces": {face: {"texture": "#top" if face == "up" else "#side"} for face in FACES}}
        archive.writestr(ASSETS+"models/block/framing.json", json.dumps({"elements": [shape]}))
        archive.writestr(ASSETS+"models/block/test.json", json.dumps({"parent": "block/framing",
                         "textures": {"side": "#brick", "brick": "block/brick", "top": "block/top"}}))
        archive.writestr(ASSETS+"blockstates/bricks.json", '{"variants":{"":{"model":"minecraft:block/test"}}}')
        for name, rgba in (("brick", (150, 72, 53, 255)), ("top", (100, 115, 133, 255))):
            buffer = io.BytesIO()
            Image.new("RGBA", (16, 16), rgba).save(buffer, format="PNG")
            archive.writestr(ASSETS+f"textures/block/{name}.png", buffer.getvalue())
    digest = hashlib.sha1(target.read_bytes()).hexdigest()
    return target, digest


def test_verified_model_texture_hierarchy_and_asset_errors(tmp_path):
    target, digest = jar(tmp_path)
    assert validate_client(target, "1.19.2", digest) == digest
    with pytest.raises(ValueError, match="version"):
        validate_client(target, "1.19", digest)
    with pytest.raises(ValueError, match="SHA"):
        validate_client(target, "1.19.2", "invalid")
    with ZipFile(target) as archive:
        assets = Assets(archive)
        row = assets.appearance("minecraft:bricks", {})
        assert row["cube"] and row["faces"]["up"] == "block/top"
        assert row["face_stats"]["south"]["rgb"] == [150., 72., 53.]
        assert row == assets.appearance("minecraft:bricks", {})
        with pytest.raises(KeyError):
            assets.appearance("minecraft:missing", {})


def test_duplicate_asset_rejected_and_palette_cache_reproducible(tmp_path):
    target, digest = jar(tmp_path)
    reports = tmp_path/"generated"/"reports"
    reports.mkdir(parents=True)
    (reports/"blocks.json").write_text('{"minecraft:bricks":{"states":[{"id":1,"default":true}]}}', encoding="utf-8")
    (reports/"registries.json").write_text('{"minecraft:block":{"entries":{"minecraft:bricks":{}}}}', encoding="utf-8")
    behavior = tmp_path/"prismarine-1.19-blocks.json"
    behavior.write_text('[{"name":"bricks","defaultState":1,"minStateId":1,"maxStateId":1}]', encoding="utf-8")
    opts = {"version":"1.19.2","client_sha1":digest,"server_sha1":"fixture","family_patterns":{"brick":"bricks"},
            "behavior_sha256":hashlib.sha256(behavior.read_bytes()).hexdigest()}
    first, manifest = build(target, reports, tmp_path/"cache",opts)
    second, cached = build(target, reports, tmp_path/"cache",opts)
    assert first == second and not manifest["cache_hit"] and cached["cache_hit"]
    assert cached["artifact_hashes"] == manifest["artifact_hashes"]
    with ZipFile(target, "a") as handle, pytest.warns(UserWarning, match="Duplicate name"):
        handle.writestr(ASSETS+"blockstates/bricks.json", "{}")
    with ZipFile(target) as handle, pytest.raises(ValueError, match="duplicate"):
        Assets(handle)


def test_variants_registry_and_eligibility():
    assert variants({"variants": {"axis=x": {"model": "test"}, "": {"model": "fallback"}}}, {"axis": "x"}) == [{"model": "test"}]
    assert variants({"multipart": [{"when": {"OR": [{"lit": "true"}, {"facing": "north"}]},
                                   "apply": {"model": "lit"}}]}, {"lit": "true"}) == [{"model": "lit"}]
    blocks = {"minecraft:bricks": {"states": [{"id": 1, "default": True}]}}
    verify_registry(blocks, {"minecraft:block": {"entries": {"minecraft:bricks": {}}}})
    with pytest.raises(ValueError):
        verify_registry({"not valid": blocks["minecraft:bricks"]}, {"minecraft:block": {"entries": {"not valid": {}}}})
    opts = {"family_patterns": {"brick": "bricks"}}
    cube = {"cube": True, "alpha_min": 255, "tinted": False, "animated": False, "variant_count": 1}
    assert classify("minecraft:bricks", 1, cube, opts)["eligible"]
    assert "transparent" in classify("minecraft:glass", 1, {**cube,"alpha_min": 0}, opts)["reasons"]
    assert "gravity" in classify("minecraft:sand", 1, cube, opts)["reasons"]
    assert "fluid" in classify("minecraft:water", 16, cube, opts)["reasons"]
    assert "non_cube" in classify("minecraft:bricks", 1, {**cube, "cube": False}, opts)["reasons"]


def test_robust_sample_and_equal_group_distance():
    image = Image.new("RGB", (750,750), (255,255,255))
    image.paste((120, 80, 60), (10, 10, 101, 101))
    row, _, mask = sample(image, [[(12,12),(92,12),(92,92),(12,92)]])
    assert row["trimmed_median_rgb"] == [120,80,60] and int(mask.sum()) == 81**2
    dark = {"lab": rgb2lab([.15,.15,.15]).tolist(), "trimmed_pixels": 2}
    light = {"lab": rgb2lab([.85,.85,.85]).tolist(), "trimmed_pixels": 200}
    result = scores(dark, {"a": dark, "b": light}, ["a","b"])
    assert result["color_score"] == pytest.approx(result["worst"]/2)
    assert result["sample_weighted"] > result["color_score"]


def test_diversity_and_rejected_candidates():
    opts = {"faces": {"wall": {"north": 1}}, "compatibility": {"wall": {"brick": 0, "concrete": 8}}, "top_k": 10}
    refs = {"wall": {"lab": [52, 10, 10], "trimmed_pixels": 100, "luma_std": 4.}}
    def row(value, family, eligible):
        return {"family": family, "eligible": eligible, "reasons": [] if eligible else ["transparency"],
                "face_stats": {"north": {"rgb": [120,120,120], "lab": [value,10,10], "luma_std": 4., "edge_strength": 1.}}}
    palette = {"minecraft:c": row(52, "concrete", True), "minecraft:b": row(55, "brick", True),
               "minecraft:a": row(59, "brick", True), "minecraft:glass": row(52, "brick", False)}
    result = retrieve(palette, refs, "wall", ["wall"], opts, "minecraft:a")
    assert result["color_best"] == "minecraft:c" and result["semantic_best"] == "minecraft:b"
    assert "minecraft:a" in {x["block"] for x in result["shortlist"]}
    assert result["closest_excluded"][0]["block"] == "minecraft:glass"


def test_schema_and_hallucinated_out_of_shortlist():
    groups = {"wall": ["main_wall"], "roof": ["main_roof"], "foundation": ["foundation"]}
    historical = {roles[0]: "minecraft:bricks" for roles in groups.values()}
    groups_opts = {"groups": groups}
    tables = {group: {"shortlist": [{"block": "minecraft:bricks", "eligible": True}]} for group in groups}
    common = {"block": "minecraft:bricks", "ranking": ["minecraft:bricks"], "color_evidence": "color",
              "texture_evidence": "texture", "suitability": "masonry", "confidence": "high",
              "changes_historical": False, "reason": "test"}
    plan = Plan(selections=[{**common,"group": group} for group in groups])
    assert len(validate_plan(plan, tables, historical, groups_opts)) == 3
    plan.selections[0].ranking = ["minecraft:fake"]
    with pytest.raises(ValueError, match="shortlist"):
        validate_plan(plan, tables, historical, groups_opts)


def test_frozen_coords_protection_idempotence_and_expanded_schematic(tmp_path):
    coords = np.array([[1, 2, 1], [2, 2, 1], [2, 3, 1], [3, 3, 1]])
    shape = (5, 5, 4)
    base = BlockData(coords, np.zeros(len(coords), np.int32), ("minecraft:bricks",), shape, (0,0,1))
    bound = array_mask(shape, [tuple(p) for p in coords[:3]])
    exclude = array_mask(shape, {(2,2,1), (2,3,1)})
    source = SimpleNamespace(data=base, masks={"roof": bound}, excluded=exclude)
    block = "minecraft:waxed_oxidized_cut_copper"
    result, edits = replace(source, {"roof": block}, {block})
    assert np.array_equal(result.coordinates, coords) and len(edits) == 1
    assert all(value == "minecraft:bricks" for p,value in local_states(result).items() if p != (1,2,1))
    source.data = result
    assert replace(source, {"roof": block}, {block})[1] == []
    with pytest.raises(ValueError):
        replace(source, {"roof": "minecraft:fake"}, {block})
    file = tmp_path/"building.schem"
    write_schematic(result, file, data_version=3120)
    assert local_states(read_schematic(file)) == local_states(result)


def test_real_archived_coordinates_and_overlap():
    if not Path("outputs/reports/agent-v6-1/run_index.json").is_file():
        pytest.skip("Historical local assets unavailable.")
    source = loaded()
    assert len(source.data.coordinates) == 7972
    assert source.hashes["block_data.npz"].startswith("5bc7250d")
    assert int((source.masks["raised_wall"] & source.excluded).sum()) >= 18
