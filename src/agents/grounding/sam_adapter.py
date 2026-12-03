"""Load validated MobileSAM masks registered to the initial voxel artifact."""

from pathlib import Path

import numpy as np

from src.agents.grounding.base import GroundedRegion, GroundingInput, GroundingProvider
from src.experiments.artifacts import load_json
from src.geometry.gaussian_voxelization import sha256_file


class SamAdapter(GroundingProvider):
    def __init__(self, manifest: Path | None = None, *, require_automatic: bool = False):
        self.manifest = manifest
        self.require_automatic = require_automatic

    def ground(self, context: GroundingInput) -> list[GroundedRegion]:
        if self.manifest is None:
            raise NotImplementedError("No registered MobileSAM results were supplied.")
        body = load_json(self.manifest)
        root = self.manifest.parent
        if (body["version"] != (2 if self.require_automatic else 1) or body["kind"] != "registered_voxel_mask"
                or body["dimensions"] != list(context.initial.dimensions)
                or body["initial_block_data_sha256"] != context.initial_hash
                or body["ply_sha256"] != sha256_file(context.gaussian_ply)):
            raise ValueError("MobileSAM regions belong to a different initial build or PLY.")
        inference = self._checked("segmentation.json", body["segmentation_sha256"])
        validation = self._checked("grounding_validation.json", body["validation_sha256"])
        if load_json(validation)["valid"] is not True:
            raise ValueError("MobileSAM grounding validation did not pass.")
        # Compare parsed transforms so inconsequential JSON whitespace cannot affect registration.
        views = load_json(root / "views.json")
        automatic = None
        if self.require_automatic:
            from scripts.generate_sam_prompts import VERSION
            from scripts.lift_automatic_sam import REVISION, WEIGHTS

            automatic = load_json(self._checked("prompt_provenance.json", body["prompt_provenance_sha256"]))
            self._checked("views.json", body["views_sha256"])
            self._checked("prompt_candidates.npz", body["candidate_sha256"])
            segmentation = load_json(inference)
            if (automatic["version"] != VERSION or automatic["views_sha256"] != body["views_sha256"]
                    or automatic["initial_block_data_sha256"] != context.initial_hash
                    or segmentation["revision"] != REVISION or segmentation["checkpoint_sha256"] != WEIGHTS
                    or segmentation["prompt_source"] != "automatic_geometry"):
                raise ValueError("Automatic MobileSAM inference or prompt provenance does not match.")
        transform = root / "source_coordinate_transform.json"
        if (sha256_file(transform) != body["coordinate_transform_sha256"]
                or views["coordinate_transform_sha256"] != body["coordinate_transform_sha256"]
                or load_json(transform) != context.coordinate_transform):
            raise ValueError("MobileSAM grounding transform differs from the current initial transform.")
        occupied = {tuple(row) for row in context.initial.coordinates}
        regions = []
        seen = set()
        for row in body["regions"]:
            if row["label"] not in context.semantic_labels:
                continue
            archive = self._checked(row["coordinates"], row["coordinates_sha256"])
            with np.load(archive, allow_pickle=False) as handle:
                coords = handle["coordinates"]
            valid_shape = coords.ndim == 2 and coords.shape[1] == 3 and coords.dtype.kind in "iu"
            unique = {tuple(p) for p in coords} if valid_shape else set()
            views = sorted({item["view"] for item in row["masks"]})
            if (row["region_id"] in seen or row["registration_status"] != "registered"
                    or not valid_shape or not len(coords) or len(unique) != len(coords)
                    or not unique <= occupied or len(coords) != row["voxel_count"]
                    or len(views) < (1 if self.require_automatic else 2)):
                raise ValueError("MobileSAM region has invalid occupancy, count or view support.")
            masks = tuple(self._checked(item["path"], item["sha256"]) for item in row["masks"])
            auto_evidence = {}
            if automatic:
                key = row["geometry_candidate_id"]
                for view in views:
                    prompt = automatic["records"][f"{view}:{key}"]
                    if not prompt["automatic"] or prompt["manual_intervention"]:
                        raise ValueError("V2 requires automatic prompts without manual intervention.")
                auto_evidence = {"automatic_prompt": True, "geometry_candidate_id": key,
                                 "single_view_voxels": row["single_view_voxels"],
                                 "multi_view_supported_voxels": row["multi_view_supported_voxels"],
                                 "compatible_types": row["compatible_types"]}
            seen.add(row["region_id"])
            regions.append(GroundedRegion(
                row["region_id"], row["label"], masks, np.empty(0, dtype=int), coords, None,
                {"method": "MobileSAM ViT-T", "space": "registered_voxel_mask", "views": views,
                 "voxel_count": len(coords), "sam_predicted_iou": [item["sam_predicted_iou"] for item in row["masks"]],
                 "alignment_component": row["label"], "reference_registration": "unavailable", **auto_evidence},
                "registered", context.initial_hash,
            ))
        if not regions:
            raise ValueError("No usable registered MobileSAM regions.")
        return regions

    def _checked(self, name: str, expected: str) -> Path:
        root = self.manifest.parent.resolve()
        path = (root / name).resolve()
        if not path.is_relative_to(root) or sha256_file(path) != expected:
            raise ValueError("MobileSAM artifact checksum failed.")
        return path
