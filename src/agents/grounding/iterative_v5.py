"""Bounded MobileSAM inference and state-aware evidence fusion."""

from collections import defaultdict
from itertools import combinations

import numpy as np

from src.agents.grounding.semantic_v4 import filter_mask, read_binary, save_binary
from src.agents.observation.registered_v5 import CAMERAS
from src.experiments.artifacts import sha256_file


def sam_candidates(folder, entry, view, prompt):
    files = [{"path": entry["mask"], "sha256": entry["mask_sha256"]}, *entry.get("alternatives", [])]
    outcomes = []
    seen = set()
    for item in files:
        path = folder / item["path"]
        digest = sha256_file(path)
        if digest != item["sha256"]:
            raise ValueError("Saved MobileSAM mask hash mismatch.")
        if digest in seen:
            continue
        seen.add(digest)
        raw = read_binary(path)
        x, y, _ = prompt["points"][0]
        if not raw.any():
            accepted, reason = None, "empty_mask"
        elif raw.shape == view.pixels.shape and not raw[y, x]:
            accepted, reason = None, "positive_point_outside_mask"
        elif raw.shape == view.pixels.shape and any(raw[ny, nx] for nx, ny, sign in prompt["points"] if not sign):
            accepted, reason = None, "negative_point_inside_mask"
        else:
            accepted, reason = filter_mask(raw, view, prompt, entry["opening"])
        outcomes.append({**item, "reason": reason, "accepted": accepted is not None})
        if accepted is not None:
            path = folder / f"{entry['label']}_accepted.png"
            save_binary(path, accepted)
            return accepted, outcomes
    return None, outcomes


def camera_agreement(names):
    for a, b in combinations(sorted(names), 2):
        x, y = np.asarray(CAMERAS[a]), np.asarray(CAMERAS[b])
        if np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)) <= .87:
            return True
    return False


def fuse(records, geometry, occupied, occupancy_hash, state_hash, protected):
    geo_seen = set()
    sam_votes = defaultdict(set)
    for row in records:
        if occupancy_hash != row["occupancy_sha256"]:
            continue
        geo_seen.update(set(map(tuple, row["geometry"])))
        # Appearance-sensitive SAM evidence is recomputed after any material change.
        if row["state_sha256"] == state_hash:
            for p in row["sam"]:
                sam_votes[tuple(p)].add(row["view"])
    sam = set(sam_votes) & occupied
    geo = geo_seen & geometry
    agreement = sam & geometry
    corroborated = {p for p, names in sam_votes.items() if camera_agreement(names)}
    potential = sam - geometry
    independent = potential & corroborated - protected
    return {"geo": geo, "sam": sam, "agreement": agreement, "potential": potential,
            "independent": independent, "multi_view": corroborated,
            "directions": {",".join(map(str, p)): sorted(v) for p, v in sam_votes.items()}}
