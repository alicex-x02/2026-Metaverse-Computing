"""Select registered coarse surface observations and lift matched CPU SAM evidence."""

from collections import defaultdict

import numpy as np
from scipy import ndimage

from src.agents.grounding.canonicalization_v6 import array_mask
from src.agents.grounding.iterative_v5 import camera_agreement, sam_candidates
from src.agents.grounding.semantic_v4 import MobileSAM, bmask
from src.agents.observation.registered_v5 import Observer
from src.experiments.artifacts import write_json

WALL_VIEWS = ("front", "back", "left", "right", "isometric", "opposite_isometric")
ROOF_VIEWS = ("top", "isometric", "opposite_isometric", "raised_roof")


def projected_prompt(view, coords):
    codes = np.ravel_multi_index(np.asarray(sorted(coords)).T, view.dimensions) + 1
    match = np.isin(view.pixels, codes)
    yy, xx = np.where(match)
    if len(yy) < 20 or np.ptp(xx) < 4 or np.ptp(yy) < 4:
        return None
    distance = ndimage.distance_transform_edt(np.pad(match, 1))[1:-1, 1:-1]
    y, x = np.unravel_index(distance.argmax(), match.shape)
    h, w = match.shape
    return {"box": [max(0, int(xx.min()) - 4), max(0, int(yy.min()) - 4), min(w - 1, int(xx.max()) + 4),
                    min(h - 1, int(yy.max()) + 4)], "points": [[int(x), int(y), 1]]}


def collect(folder, current, identity, palette, domains, prior, memory, choices, sam_revision):
    observer = Observer(folder, current, palette, identity)
    observations, prompts, frames, by_view = {}, {}, {}, {}
    geometry_votes, sam_votes = defaultdict(lambda: defaultdict(set)), defaultdict(lambda: defaultdict(set))
    for role, anchor in domains.seed.items():
        target = domains.eligible[role] & ~prior[role]
        if not choices.get(role) or not target.any() or not anchor.any():
            continue
        unresolved = set(map(tuple, np.argwhere(target).tolist()))
        candidates = ROOF_VIEWS if role.endswith("roof") else WALL_VIEWS
        used = set(memory["tasks"][role]["views"])
        inventory = observer.inventory([view for view in candidates if view not in used], unresolved)
        ranked = sorted(inventory, key=lambda name: (-inventory[name]["visible_target_proxy"], name))
        chosen = []
        for camera in ranked:
            if not inventory[camera]["visible_target_proxy"] or (chosen and not camera_agreement([chosen[0], camera])):
                continue
            if len(chosen) == 2:
                break
            identifier = f"o{len(observations)+1:02}"
            hints = set(map(tuple, np.argwhere(anchor | target).tolist()))
            _, registered, _, info = observer.observe(camera, identifier, hints, detail=False)
            prompt = projected_prompt(registered, hints)
            if prompt is None:
                continue
            chosen.append(camera)
            geometry = registered.lift(bmask(registered.pixels.shape, prompt["box"]))
            for cell in geometry:
                if domains.eligible[role][cell]:
                    geometry_votes[role][cell].add(camera)
            info.update(role=role, prompt=prompt, inventory=inventory[camera],
                        selection_reason="greatest visible unresolved geometry with a distinct angle")
            observations[identifier] = info
            prompts[identifier] = {identifier: prompt}
            frames[identifier] = registered
            by_view[identifier] = camera
        memory["tasks"][role]["views"].extend(chosen)
    write_json(observer.observations / "views.json", observer.manifest)
    inference = MobileSAM(sam_revision).segment(observer.observations, prompts,
                  prompt_source="v6_archived_component_seed_and_registered_geometry") if sam_revision else {"masks": []}
    attempts = []
    for item in inference["masks"]:
        identifier = item["label"]
        info = observations[identifier]
        if any(item[key] != info[key] for key in ("image_sha256", "visibility_sha256", "camera_sha256")):
            raise ValueError("SAM response does not correspond to the exact registered observation.")
        frame = frames[identifier]
        mask, rows = sam_candidates(observer.observations, {**item, "opening": False}, frame, info["prompt"])
        attempts.append({"role": info["role"], "observation": identifier, "view": by_view[identifier],
                         "accepted": mask is not None, "attempts": rows})
        if mask is None:
            continue
        for cell in frame.lift(mask):
            if domains.eligible[info["role"]][cell]:
                sam_votes[info["role"]][cell].add(by_view[identifier])
    shape = domains.visible.shape
    def verified(votes):
        return array_mask(shape, {p for p, views in votes.items() if camera_agreement(views)})

    geometry = {role: verified(points) for role, points in geometry_votes.items()}
    sam = {role: verified(points) for role, points in sam_votes.items()}
    direct = {role: array_mask(shape, points) for role, points in sam_votes.items()}
    write_json(folder / "observation_index.json", observations)
    write_json(folder / "sam_inference.json", {**inference, "filter_results": attempts})
    return geometry, sam, direct, observations, {"seconds": inference.get("runtime_seconds", 0),
                                                "accepted": sum(row["accepted"] for row in attempts),
                                                "rejected": sum(not row["accepted"] for row in attempts)}
