import numpy as np
import pytest

from scripts.lift_sam_masks import vote
from src.agents.grounding.base import GroundingInput
from src.agents.grounding.sam_adapter import SamAdapter
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.experiments.budget import BudgetLedger
from src.minecraft.block_data import BlockData


def test_failed_requests_keep_persistent_reservation(tmp_path):
    folder = tmp_path / "ledger"
    ledger = BudgetLedger(folder)
    accepted = {"phase": "debug", "operation": "planning", "model": "gpt-6-luna", "run": "test"}
    uncertain = ledger.reserve(amount=.3, **accepted)
    ledger.settle(uncertain, amount=None, generation=None, rows=[])
    with pytest.raises(ValueError, match="before any HTTP request"):
        BudgetLedger(folder).reserve(amount=.11, **accepted)
    token = ledger.reserve(amount=.09, **accepted)
    ledger.settle(token, amount=.01, generation=.003, rows=[])
    summary = load_json(folder / "usage_summary.json")
    assert summary["accounted_usd"] == .31
    assert summary["known_generation_estimate_usd"] == .003
    assert summary["unknown_or_in_progress_pairs"] == 1


def test_mask_vote_excludes_background_and_hidden_voxels():
    raster = np.array([[0, 1, 1, 2], [0, 1, 2, 2]])
    mask = np.array([[True, True, True, True], [True, False, False, False]])
    visible, positive = vote(raster, mask, size=3)
    assert visible.tolist() == [True, True, False]
    assert positive.tolist() == [True, False, False]
    with pytest.raises(ValueError, match="Invalid raster"):
        vote(raster, mask, size=1)


def test_sam_adapter_requires_original_voxel_bundle_and_masks(tmp_path):
    data = BlockData(np.array([[0, 0, 0]]), np.array([0]), ("minecraft:stone",), (2, 2, 2))
    ply = tmp_path / "cloud.ply"
    ply.touch()
    table = {"source_coordinate_transform.json": {"axis": "Y"}, "segmentation.json": {},
             "grounding_validation.json": {"valid": True}}
    for name, value in table.items():
        write_json(tmp_path / name, value)
    transform_hash = sha256_file(tmp_path / "source_coordinate_transform.json")
    write_json(tmp_path / "views.json", {"coordinate_transform_sha256": transform_hash})
    coordinate_file = tmp_path / "wall.npz"
    np.savez_compressed(coordinate_file, coordinates=data.coordinates)
    masks = []
    for view in ("front", "back"):
        mask = tmp_path / f"{view}.png"
        mask.write_bytes(view.encode())
        masks.append({"path": mask.name, "view": view, "sha256": sha256_file(mask), "sam_predicted_iou": .9})
    initial_hash = "fixture"
    manifest = tmp_path / "grounding_manifest.json"
    write_json(manifest, {"version": 1, "kind": "registered_voxel_mask", "dimensions": [2, 2, 2],
                          "initial_block_data_sha256": initial_hash, "ply_sha256": sha256_file(ply),
                          "coordinate_transform_sha256": transform_hash,
                          "segmentation_sha256": sha256_file(tmp_path / "segmentation.json"),
                          "validation_sha256": sha256_file(tmp_path / "grounding_validation.json"),
                          "regions": [{"region_id": "SAM_wall", "label": "wall", "voxel_count": 1,
                                       "registration_status": "registered", "coordinates": coordinate_file.name,
                                       "coordinates_sha256": sha256_file(coordinate_file), "masks": masks}]})
    context = GroundingInput((), ply, None, table["source_coordinate_transform.json"], ("wall",), data, initial_hash)
    adapter = SamAdapter(manifest)
    region, = adapter.ground(context)
    assert region.voxel_coordinates.tolist() == [[0, 0, 0]]
    assert region.gaussian_indices.size == 0
    context.initial_hash = "wrong"
    with pytest.raises(ValueError, match="different initial build"):
        adapter.ground(context)
    context.initial_hash = initial_hash
    (tmp_path / "front.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact checksum failed"):
        adapter.ground(context)
