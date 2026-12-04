"""Assemble exact occupied surface masks and keep ambiguous ownership explicit."""

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from src.minecraft.functional_blocks import kind, shift

MATERIAL_ROLES = {"main_wall": "wall", "raised_wall": "wall", "main_roof": "roof", "raised_roof": "roof"}
EDIT_TYPES = {"main_wall": {"wall"}, "raised_wall": {"wall", "tower"}, "main_roof": {"roof"},
              "raised_roof": {"roof", "spire", "dome"}}
ADJACENT = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


def bbox(cells):
    if not cells:
        return None
    array = np.asarray(sorted(cells))
    return [array.min(0).tolist(), array.max(0).tolist()]


@dataclass
class SurfaceGroup:
    geometry: dict = field(default_factory=dict)
    sam: dict = field(default_factory=dict)
    protected: set = field(default_factory=set)
    conflicts: set = field(default_factory=set)

    @property
    def geometry_cells(self):
        return set().union(*self.geometry.values())

    @property
    def sam_cells(self):
        return set().union(*self.sam.values())

    @property
    def candidate(self):
        return self.geometry_cells | self.sam_cells

    @property
    def accepted(self):
        return self.candidate - self.protected - self.conflicts


class Assembly:
    def __init__(self, editor):
        self.editor = editor
        patches = editor.regions
        occupied = set(editor.initial)
        points = np.asarray(sorted(occupied))
        min_y, max_y = points[:, 1].min(), points[:, 1].max()
        threshold = min_y + max(3, int((max_y-min_y)*.55))
        raised_footprint = np.zeros((editor.data.dimensions[0], editor.data.dimensions[2]), dtype=bool)
        high = points[points[:, 1] >= threshold]
        raised_footprint[high[:, 0], high[:, 2]] = True
        if raised_footprint.sum() > .55 * len({(x, z) for x, _, z in occupied}):
            raised_footprint[:] = False  # Flat or uniformly tall buildings need no invented raised instance.
        padded = ndimage.binary_dilation(raised_footprint, iterations=1)

        self.groups = {key: SurfaceGroup() for key in MATERIAL_ROLES}
        openings = set().union(*(p.cells for p in patches.values() if p.kind in {"window", "door"}))
        original_functional = {p for p, state in editor.initial.items()
                               if kind(state).endswith(("_pane", "_door", "_stairs", "_slab", "_fence", "_wall"))}
        self.protected_openings = openings | original_functional
        self.protected_openings |= {shift(p, delta) for p in self.protected_openings for delta in ADJACENT}
        self.foundation = set().union(*(p.cells for p in patches.values() if p.kind == "foundation"))
        self.sam_registry = {}
        for key, patch in patches.items():
            if patch.kind not in {"wall", "roof"} or patch.registered_mask:
                continue
            for raised in (False, True):
                name = ("raised_" if raised else "main_") + patch.kind
                subset = {p for p in patch.cells & occupied if bool(padded[p[0], p[2]]) == raised}
                if subset:
                    self.groups[name].geometry[key] = subset
        for key, patch in patches.items():
            if not patch.registered_mask:
                continue
            metadata = patch.registered_mask
            origin = metadata.get("geometry_candidate_id")
            source = patches.get(origin)
            same_geometry = patch.cells & (source.cells if source else set())
            for group in self.groups.values():
                if origin in group.geometry:
                    overlap = same_geometry & group.geometry[origin]
                    if overlap:
                        group.sam[key] = overlap
            self.sam_registry[key] = {
                "hypothesis": patch.kind, "origin": origin, "orientation": (source.geometry_metadata or {}).get("orientation")
                if source else None, "views": metadata["views"], "voxels": len(patch.cells),
                "multi_view_voxels": metadata.get("multi_view_supported_voxels"),
                "sam_predicted_iou": metadata.get("sam_predicted_iou"),
                "source_overlap_voxels": len(same_geometry), "direct_coverage": len(same_geometry) / max(1, len(source.cells))
                if source else None, "bounds": bbox(patch.cells), "materials": self.histogram(patch.cells),
                "preview": f"sam_previews/{key}.png", "reference_registration": "unavailable",
                "groups": [name for name, group in self.groups.items() if key in group.sam],
            }
        claims = Counter(p for group in self.groups.values() for p in group.candidate)
        self.conflicting = {p for p, count in claims.items() if count > 1}
        for group in self.groups.values():
            group.conflicts = group.candidate & self.conflicting
            group.protected = group.candidate & (self.protected_openings | self.foundation)

    def histogram(self, cells, blocks=None):
        states = self.editor.blocks if blocks is None else blocks
        return dict(Counter(kind(states[p]) for p in cells if p in states))

    def summaries(self):
        return {
            key: {"compatible_types": sorted(EDIT_TYPES[key]), "candidate_voxels": len(group.candidate),
                  "editable_voxels": len(group.accepted), "bbox": bbox(group.accepted),
                  "orientation": sorted({str(self.editor.regions[r].geometry_metadata.get("orientation"))
                                         for r in group.geometry if self.editor.regions[r].geometry_metadata}),
                  "materials": self.histogram(group.accepted), "geometry_regions": list(group.geometry),
                  "sam_regions": list(group.sam), "protected": len(group.protected), "conflicts": len(group.conflicts),
                  "uncertainty": "inferred surface identity, no registered publisher pose"}
            for key, group in self.groups.items()
        }

    def inspect(self, tool, identifier):
        if tool == "list_sam_regions":
            return self.sam_registry
        if tool in {"list_component_regions", "inspect_component_coverage"}:
            return self.summaries()[identifier]
        if tool in {"inspect_sam_region", "get_sam_geometry_overlap", "get_sam_region_preview"}:
            return self.sam_registry[identifier]
        raise KeyError(tool)
