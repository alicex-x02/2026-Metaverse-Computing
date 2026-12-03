import numpy as np
from test_gaussian_integration import _write_ply

from src.agents.functional_tools import Patch
from src.agents.grounding.geometry_provider import ground
from src.agents.observation.gaussian_query import GaussianQuery
from src.agents.semantic_editing import Alignment


def test_unknown_region_and_source_id_do_not_grant_edit_permission():
    region = Patch({(1, 2, 3)}, "window", "window")
    alignment = Alignment(component="window", region_ids=["bad", "W1"], supporting_image_ids=["invented"],
                          evidence="not real", status="inferred", confidence=1.0)
    outcomes = ground({"W1": region}, [alignment], {"S1"}, {"window"})
    assert all(item["registration_status"] == "unresolved" for item in outcomes)
    assert region.confidence == 0
    alignment.supporting_image_ids = ["S1"]
    assert ground({"W1": region}, [alignment], {"S1"}, {"window"})[-1]["registration_status"] == "geometry_inferred"


def test_gaussian_query_records_approximate_or_stored_correspondence(tmp_path):
    p = tmp_path / "point_cloud.ply"
    _write_ply(p, np.array([[.4, .5, .6], [1.2, .4, .5]]), np.full((2, 3), .4))
    transform = {"raw_to_grid": np.eye(4).tolist()}
    approximate = GaussianQuery(p, transform, (3, 3, 3)).query({(0, 0, 0)})
    assert approximate["status"] == "approximate_coordinate_transform" and approximate["count"] == 1
    assert .39 < approximate["rgb"]["mean"][0] < .41
    stored = tmp_path / "voxel_data.npz"
    np.savez(stored, raw_to_grid=np.eye(4), gaussian_indices=[0, 1], voxel_indices=[0, 1],
             coordinates=[[0, 0, 0], [1, 0, 0]])
    result = GaussianQuery(p, transform, (3, 3, 3), stored).query({(1, 0, 0)})
    assert result["status"] == "stored_correspondence" and result["count"] == 1
