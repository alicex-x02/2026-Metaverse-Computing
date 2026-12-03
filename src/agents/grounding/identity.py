"""Canonical scene components and exact component-to-region alignment."""

from typing import Literal

from pydantic import Field

from src.agents.semantic_editing import Observation, SemanticSummary, Structured

SemanticType = Literal["building", "wall", "roof", "tower", "spire", "dome", "window", "door", "entrance",
                       "stairs", "foundation", "column", "railing", "slab", "floor", "interior", "other"]


class PerceivedComponent(Structured):
    semantic_type: SemanticType
    display_name: str
    shape: str
    apparent_material: str
    evidence: Observation


class PerceptionV2(SemanticSummary):
    semantic_components: list[PerceivedComponent] = Field(max_length=16)


class RegionAlignment(Structured):
    component_id: str
    region_id: str
    semantic_type: SemanticType
    evidence_ids: list[str]
    confidence: float = Field(ge=0, le=1)
    reason: str


def component_registry(semantic: PerceptionV2) -> dict[str, dict]:
    return {
        key: {"component_id": key, **component.model_dump(mode="json"),
              "description": component.evidence.description, "evidence_ids": component.evidence.image_ids}
        for i, component in enumerate(semantic.semantic_components, 1) if (key := f"C{i:03d}")
    }


def align(regions, components, proposals, source_ids, view_ids, policy) -> list[dict]:
    results = []
    for proposal in proposals:
        patch = regions.get(proposal.region_id)
        component = components.get(proposal.component_id)
        evidence = set(proposal.evidence_ids)
        reason = None
        if component is None:
            reason = "unknown_component_id"
        elif patch is None:
            reason = "unknown_region_id"
        elif proposal.semantic_type != component["semantic_type"] or proposal.semantic_type not in (
            patch.geometry_metadata or {}
        ).get("compatible_types", [patch.label]):
            reason = "semantic_type_mismatch"
        elif (component["evidence"]["status"] == "unknown"
              or not evidence & source_ids & set(component["evidence_ids"])
              or not evidence <= source_ids | view_ids
              or (patch.geometry_metadata and not evidence & set(patch.geometry_metadata["views"]))):
            reason = "insufficient_evidence"
        elif proposal.confidence < policy.material_confidence:
            reason = "insufficient_confidence"
        elif patch.component and patch.component["component_id"] != proposal.component_id:
            reason = "region_already_assigned"
        if reason is None:
            patch.component = component
            patch.confidence = proposal.confidence
            patch.evidence = tuple(sorted(evidence))
        results.append({**proposal.model_dump(mode="json"), "state": "rejected" if reason else "grounded",
                        "reason_code": reason, "registration_status": "unresolved" if reason else
                        "registered_voxel_mask" if patch.registered_mask else "geometry_inferred"})
    return results
