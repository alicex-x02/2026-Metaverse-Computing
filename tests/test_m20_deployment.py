from pathlib import Path

import numpy as np
import pytest

from scripts.deploy_m20 import CONFIG, build_plan, camera, enclosed, path_cells, views
from scripts.verify_m20_saved import palette_indices
from src.experiments.artifacts import read_yaml


def test_camera_uses_minecraft_yaw_and_pitch():
    assert camera((0, 10, 0), (0, 10, 1)) == [0, 10, 0, 0.0, -0.0]
    assert camera((0, 10, 0), (1, 10, 0))[3] == -90
    assert camera((0, 20, 0), (0, 10, 10))[4] == 45
    with pytest.raises(ValueError, match="must differ"):
        camera((0, 0, 0), (0, 0, 0))


def test_staging_matches_archive_dimensions_and_m20_layout():
    if not Path("outputs/reports/agent-v6-2/run_index.json").exists():
        pytest.skip("Local historical artifacts required for the live exhibition.")
    plan = build_plan(read_yaml(CONFIG))
    assert len(plan["slots"]) == 10
    assert sum(slot["section"] == "primary" for slot in plan["slots"]) == 6
    assert all(slot["size"] == [64, 58, 26] and slot["source_blocks"] == 7972 for slot in plan["slots"])
    full, semantic = (next(slot for slot in plan["slots"] if slot["condition"] == "v62-"+variant)
                      for variant in ("full", "semantic"))
    assert semantic["identical_to"] == full["slot"]
    for slot in plan["slots"]:
        x, z = slot["xz"]
        w, h, d = slot["size"]
        slot["origin"] = [x, -60, z]
        slot["bbox"] = [[x, -60, z], [x+w-1, -60+h-1, z+d-1]]
    plan["ground_y"] = -60
    assert all(y == -61 and not any(enclosed(x,z,slot) for slot in plan["slots"]) for x,y,z in path_cells(plan))
    poses = views(plan)
    assert {"overview", "v62-tower", "v62-roof", "v62-brick-wall"} <= poses.keys()
    assert all(-64 < pose[1] < 320 for pose in poses.values())


def test_minecraft_1192_padded_section_decoding():
    words = [0] * 342
    words[0] = (3 << 5) | (17 << (11*5))
    words[1] = 5
    decoded = palette_indices(20, words).ravel()
    assert decoded[1] == 3 and decoded[11] == 17 and decoded[12] == 5
    assert np.all(palette_indices(1, []) == 0)
    with pytest.raises(ValueError, match="packing"):
        palette_indices(20, [0])
