"""Complete coarse component masks over the exterior without changing occupancy."""

from collections import Counter
from dataclasses import dataclass
from math import log2

import numpy as np
from scipy import ndimage

from src.agents.grounding.candidate_regions import surface_candidates
from src.agents.material_registry_v6 import ROLES
from src.experiments.artifacts import load_json
from src.geometry.block_observation import BlockGeometry
from src.geometry.spatial_scale import NATIVE_SCALE, SpatialScale
from src.minecraft.block_data import BlockData, split_block_state
from src.minecraft.functional_blocks import full_support, registry
from src.minecraft.interior import virtual_interior_mask

SURFACE_NEIGHBORS = ndimage.generate_binary_structure(3, 2)
FACE_NEIGHBORS = ndimage.generate_binary_structure(3, 1)


def array_mask(shape, coordinates):
    mask = np.zeros(shape, dtype=bool)
    indices = np.asarray(sorted(coordinates), dtype=np.int32).reshape(-1, 3)
    mask[tuple(indices.T)] = True
    return mask


def local_states(data):
    return {tuple(point): data.palette[index] for point, index in zip(
        data.coordinates.tolist(), data.palette_indices.tolist(), strict=True)}


@dataclass
class Domains:
    seed: dict
    eligible: dict
    protected: dict
    visible: np.ndarray
    scope: np.ndarray
    conflicts: np.ndarray
    gaps: np.ndarray


def original_seeds(source):
    rows = load_json(source.seed / "grounding_results.json")["fused"]
    registry_rows = load_json(source.seed / "component_registry.json")
    masks = {role: set() for role in ROLES}
    for key, row in rows.items():
        role = registry_rows[key]["structural_role"]
        if role in masks:
            masks[role].update(map(tuple, row["accepted"]))
    return masks


def build_domains(source):
    data = source.data
    s = SpatialScale(getattr(source, "pitch_ratio", 1.0))
    geom = BlockGeometry(data)
    occupied = geom.occupied
    shape = occupied.shape
    side = array_mask(shape, map(tuple, data.coordinates[geom.faces[:, [0, 1, 4, 5]].any(1)]))
    up = array_mask(shape, map(tuple, data.coordinates[geom.faces[:, 3]]))
    components, _ = ndimage.label(occupied)
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    principal = components == sizes.argmax()
    shell = geom.surface & principal
    levels = np.arange(shape[1])[None, :, None]
    top = np.where(principal, levels, -1).max(axis=1)
    high = ndimage.median_filter(top, size=s.kernel(3), mode="nearest")
    steps = ndimage.maximum_filter(top, size=s.kernel(3)) - ndimage.minimum_filter(top, size=s.kernel(3))
    roof_slope = (steps >= s.distance(1)) & (steps <= s.distance(6))
    lower, upper = (int(np.min(data.coordinates[:, 1])), int(np.max(data.coordinates[:, 1])))
    roof_start = lower + max(s.distance(2), int(.22 * (upper - lower)))
    base_stop = lower + max(s.distance(1), int(.05 * (upper - lower)))
    old = original_seeds(source)
    seed = {role: array_mask(shape, points) & principal for role, points in old.items()}
    footprint = (seed["raised_wall"] | seed["raised_roof"]).any(axis=1)
    raised = ndimage.binary_dilation(footprint, iterations=s.distance(1))[:, None, :]
    depth = top[:, None, :] - levels
    roof = shell & (levels >= roof_start) & ((depth == 0) | ((depth <= s.distance(1)) & roof_slope[:, None, :] & side))
    roof &= (abs(top - high) <= s.distance(3))[:, None, :]
    wall = shell & side & (levels > base_stop) & (depth > s.distance(1))
    # The inherited semantic seed surfaces remain fixed anchors, including a few steep roof edges.
    eligible = {"main_wall": (wall & ~raised) | seed["main_wall"],
                "main_roof": (roof & ~raised) | seed["main_roof"],
                "raised_wall": (wall & raised) | seed["raised_wall"],
                "raised_roof": (roof & raised) | seed["raised_roof"]}
    # Adopt a possible base only where its exposed side is under the footprint of a seeded wall.
    wall_foot = (seed["main_wall"] | seed["raised_wall"]).any(axis=1)
    wall_foot = ndimage.binary_dilation(wall_foot, iterations=s.distance(1))[:, None, :]
    patches = surface_candidates(data, source.render_palette, virtual_interior_mask(data), scale=s)
    base_proposals = array_mask(shape, set().union(*(p.cells for p in patches.values() if p.kind == "foundation")))
    eligible["foundation"] = shell & side & wall_foot & (levels <= base_stop) & (depth >= s.distance(3))
    seed["foundation"] = base_proposals & eligible["foundation"]
    # Only supported glazed frame candidates qualify. Raw glass scattered over roofs is baseline color noise.
    framed = {cell for p in patches.values() if p.kind == "window" and (p.geometry_metadata or {}).get("frame_support")
              for cell in p.cells}
    states = local_states(data)
    actual = {loc for loc, state in states.items() if split_block_state(state)[1]
              or (not full_support(state) and state != "minecraft:glass") or state.endswith("_pane")}
    glazed = {p for p in framed if states.get(p) == "minecraft:glass" and side[p] and depth[p] > s.distance(1)
              and p[1] > base_stop}
    unknown = {loc for loc, state in states.items() if split_block_state(state)[0] not in registry()}
    finial_context = any(row["semantic_type"] == "decorative_element" and row["presence"] == "present"
                         for row in source.semantics.values())
    pinnacle = (levels == upper) & up & raised & (depth == 0) if finial_context else np.zeros(shape, dtype=bool)
    if int(pinnacle.sum()) > s.area(4):
        pinnacle[:] = False
    protected = {"functional_or_stateful": array_mask(shape, actual), "plausible_framed_glazing": array_mask(shape, glazed),
                 "unknown": array_mask(shape, unknown), "possible_apex_detail": pinnacle, "outside_main_component": occupied & ~principal}
    exclude = np.logical_or.reduce(list(protected.values()))
    # An original seed may adjudicate a weak competing proposal; two strong claims remain unresolved.
    counts = np.sum(list(seed.values()), axis=0)
    for role, domain in eligible.items():
        domain &= ((counts == 0) | seed[role]) & ~exclude
    conflicts = (np.sum(list(eligible.values()), axis=0) > 1) | (counts > 1)
    for role, domain in eligible.items():
        domain &= ~conflicts
        seed[role] &= domain
    gaps = ~occupied & ndimage.binary_dilation(occupied, FACE_NEIGHBORS)
    return Domains(seed, eligible, protected, geom.surface, principal, conflicts, gaps)


def reachable(seed, eligible, steps):
    return ndimage.binary_dilation(seed, structure=SURFACE_NEIGHBORS, iterations=steps, mask=eligible) & eligible


def global_semantic_mask_completion(domains, prior, multiview, sam, steps, bound, scale=NATIVE_SCALE):
    """Extend only within disjoint surface domains and bounded seed connectivity."""
    if not 0 < steps <= bound:
        raise ValueError("Mask completion requires a finite positive seed distance.")
    output, sam_only = {}, {}
    for role, seed in domains.seed.items():
        permitted = domains.eligible[role]
        near = reachable(seed, permitted, bound)
        votes = multiview.get(role, np.zeros_like(seed))
        start = seed | prior[role]
        grown = reachable(start, permitted, steps) & near
        # Weakly observed exposed voxels enter only when attached to the already grounded surface.
        observed = votes & reachable(grown, permitted, scale.distance(1)) & near
        supported = sam.get(role, np.zeros_like(seed)) & reachable(grown | observed, permitted, scale.distance(2)) & near
        sam_only[role] = supported & ~(grown | observed | start)
        output[role] = (start | grown | observed | supported) & permitted
    return output, sam_only


def replace_materials(data, masks, choices, protected):
    """Build an exact authorized write set and reject a malformed transaction."""
    known = local_states(data)
    editable = {}
    for role, mask in masks.items():
        block = choices.get(role)
        if block is None:
            continue
        if not full_support(block) or block == "minecraft:glass" or split_block_state(block)[1]:
            raise ValueError("Unsafe canonical replacement state.")
        for point in map(tuple, np.argwhere(mask).tolist()):
            if point not in known or protected[point] or point in editable:
                raise ValueError("Canonicalization would write air, protected geometry or a conflicting cell.")
            editable[point] = block
    updated = {**known, **editable}
    edits = [{"xyz": list(p), "before": value, "after": updated[p]} for p, value in known.items() if updated[p] != value]
    palette = tuple(dict.fromkeys(updated.values()))
    index = {material: i for i, material in enumerate(palette)}
    result = BlockData(data.coordinates.copy(), np.asarray([index[value] for value in updated.values()], dtype=np.int32),
                       palette, data.dimensions, data.offset)
    validate_change(data, result, editable)
    return result, edits


def validate_change(before, after, editable):
    original, result = local_states(before), local_states(after)
    if (before.dimensions, before.offset) != (after.dimensions, after.offset) or original.keys() != result.keys():
        raise ValueError("Material-only transaction changed the occupied coordinates.")
    if any(result[p] != editable.get(p, value) for p, value in original.items()):
        raise ValueError("Material-only transaction changed an unauthorized block.")


def component_metrics(original, data, domains, masks, choices, coverage_threshold):
    states, initial = local_states(data), local_states(original)
    rows, residues = {}, {}
    protection = np.logical_or.reduce(list(domains.protected.values()))
    for role, mask in masks.items():
        block = choices.get(role)
        cells = list(map(tuple, np.argwhere(mask).tolist()))
        before = Counter(initial[p] for p in cells)
        after = Counter(states[p] for p in cells)
        proxy_size = int(domains.eligible[role].sum())
        match = after[block] if block is not None else None
        residual = {p for p in cells if block is not None and states[p] != block}
        residues[role] = array_mask(mask.shape, residual)
        label, count = ndimage.label(residues[role])
        sizes = np.bincount(label.ravel())[1:] if count else np.array([], dtype=int)
        nearby = ndimage.binary_dilation(domains.eligible[role], FACE_NEIGHBORS)
        coverage = len(cells) / proxy_size if proxy_size else None
        ratio = match / len(cells) if match is not None and cells else None
        rows[role] = {"initially_grounded": int(domains.seed[role].sum()), "newly_inferred": int((mask & ~domains.seed[role]).sum()),
                      "validated": len(cells), "protected_nearby": int((nearby & protection).sum()),
                      "editable": len(cells) if block is not None else 0, "canonical": match,
                      "residual": len(residual), "unclassified_candidate": proxy_size - len(cells),
                      "before": dict(before), "after": dict(after), "unique": len(after),
                      "dominant_ratio": max(after.values()) / len(cells) if cells else None,
                      "entropy_bits": -sum((n / len(cells)) * log2(n / len(cells)) for n in after.values()) if cells else None,
                      "small_residual_clusters": int((sizes <= 4).sum()), "coverage_proxy": coverage,
                      "consistency": ratio, "status": ("deferred" if block is None else "covered_under_proxy"
                          if ratio == 1 and coverage is not None and coverage >= coverage_threshold else "incomplete")}
    return rows, residues
