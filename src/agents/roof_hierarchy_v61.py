"""Hierarchical roles and immutable shared or overridden roof materials."""

ROLES = {
    "main_wall": ("building.wall.main_wall", "wall"),
    "main_roof": ("building.roof.main_roof", "conventional"),
    "raised_wall": ("building.wall.tower_wall", "wall"),
    "raised_roof": ("building.roof.steep_roof.spire_roof", "steep"),
    "foundation": ("building.foundation.foundation_base", "foundation"),
}
ROOF_ROLES = ("main_roof", "raised_roof")


def inherited_materials(original, parent=None, overrides=None):
    choices = dict(original)
    overrides = overrides or {}
    if not overrides.keys() <= set(ROOF_ROLES):
        raise ValueError("M-18 material overrides are limited to roof roles.")
    for role in ROOF_ROLES:
        choices[role] = overrides.get(role, parent or choices[role])
    return choices


def registry(source, choices, seeds, completed, unresolved, variant, provenance):
    records = {}
    for role, (path, policy) in ROLES.items():
        entry = source.entries.get(role)
        if entry is None:
            continue
        if getattr(source, "generic_hierarchy", False) and role in ("raised_roof", "raised_wall"):
            path = "building.roof.raised_roof" if role == "raised_roof" else "building.wall.raised_wall"
            if role == "raised_roof" and not getattr(source, "steep_roof", False):
                policy = "conventional"
        parent, subtype = path.rsplit(".", 1)
        records[path] = {"stable_component_id": path, "parent": parent, "subtype": subtype,
                         "architectural_instance_id": entry["id"], "reference_appearance": entry["appearance"],
                         "geometry_policy": policy, "material_family": entry["appearance"]["material_family"],
                         "canonical_block": choices[role], "seed_coordinates": seeds[role],
                         "completed_coordinates": completed[role], "unresolved_coordinates": unresolved[role],
                         "boundary_confidence": "geometry_proxy" if policy == "steep" else "inherited_geometry_proxy",
                         "evidence": {"publisher": entry["evidence_ids"], "grounding": provenance, "variant": variant},
                         "status": "partial" if unresolved[role] else "covered_within_candidate_domain"}
    optional = {"roof": ("building.roof.secondary_roof", "secondary_roof"),
                "door": ("building.opening.door", "door"), "window": ("building.opening.window", "window"),
                "decorative_element": ("building.decorative_element.apex_detail", "apex_detail")}
    used = {entry["id"] for entry in source.entries.values()}
    for key, item in source.semantics.items():
        category = item["semantic_type"]
        if key not in used and category in optional:
            path, subtype = optional[category]
            records[f"{path}:{key}"] = {"stable_component_id": f"{path}:{key}",
                "parent": path.rsplit(".", 1)[0], "subtype": subtype, "architectural_instance_id": key,
                "reference_appearance": item["appearance"], "material_family": item["appearance"]["material_family"],
                "geometry_policy": "deferred", "canonical_block": None, "seed_coordinates": [],
                "completed_coordinates": [], "unresolved_coordinates": [], "boundary_confidence": "unverified",
                "status": "deferred", "evidence": {"publisher": item["evidence_ids"]}}
    return records
