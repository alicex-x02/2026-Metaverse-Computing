"""Structured architectural observations and appearance resolution for V4."""

from typing import Annotated, Literal

from pydantic import Field, model_validator

from src.experiments.schemas import StrictConfig

Category = Literal["building", "wall", "roof", "window", "door", "chimney", "tower", "spire", "dome",
                   "column", "beam", "frame", "foundation", "stairs", "balcony", "railing", "decorative_element"]
ONTOLOGY = Category.__args__
VIEWS = ("front", "back", "left", "right", "isometric", "top")
Family = Literal["brick_masonry", "stone_masonry", "plaster", "painted_surface", "timber", "roof_tile",
                 "metal_like_roofing", "glass", "concrete", "unknown"]
Tone = Literal["pale", "mid", "dark", "unknown"]
Hue = Literal["white", "gray", "cool_gray", "red_brown", "orange_red", "brown", "green", "other", "unknown"]
Point = Annotated[list[float], Field(min_length=2, max_length=2)]


class Appearance(StrictConfig):
    material_family: Family
    observed_color: str
    tone: Tone
    hue: Hue
    opacity_requirement: Literal["opaque", "transparent", "translucent", "unknown"]
    texture_character: Literal["masonry", "smooth", "boards", "tile", "sheet", "glazing", "unknown"]
    uncertainty: Literal["low", "medium", "high"]


class Instance(StrictConfig):
    name: str
    shape: str
    structural_role: Literal["main_wall", "raised_wall", "main_roof", "raised_roof", "opening", "foundation", "other"]
    appearance: Appearance
    evidence_ids: list[str]


class Observation(StrictConfig):
    category: Category
    presence: Literal["present", "absent", "uncertain", "not_observable"]
    instances: list[Instance]
    reason: str


class Perception(StrictConfig):
    building_type: str
    components: list[Observation]

    @model_validator(mode="after")
    def complete(self):
        if sorted(x.category for x in self.components) != sorted(ONTOLOGY):
            raise ValueError("Each ontology category must be assessed exactly once.")
        for row in self.components:
            if row.presence == "present" and not row.instances:
                raise ValueError(f"Present category without an instance: {row.category}.")
            if row.presence in {"absent", "not_observable"} and row.instances:
                raise ValueError(f"Unsupported instance for {row.category}.")
        return self


class Localization(StrictConfig):
    instance_id: str
    view: Literal["front", "back", "left", "right", "isometric", "top"]
    box: list[float] = Field(min_length=4, max_length=4)
    positive: Point
    negative: list[Point] = Field(max_length=3)
    confidence: Literal["high", "medium", "low"]
    evidence: str

    @model_validator(mode="after")
    def valid_coordinates(self):
        x0, y0, x1, y1 = self.box
        x, y = self.positive
        if not (0 <= x0 < x < x1 <= 1 and 0 <= y0 < y < y1 <= 1):
            raise ValueError("Coordinates must be normalized and the positive point must be inside the box.")
        if any(not (0 <= nx <= 1 and 0 <= ny <= 1) or [nx, ny] == self.positive for nx, ny in self.negative):
            raise ValueError("Invalid negative point.")
        return self


class Localizations(StrictConfig):
    observations: list[Localization] = Field(max_length=27)
    unresolved: list[str]


class Intent(StrictConfig):
    instance_id: str
    operation: Literal["material_replacement", "functional_block_replacement", "structural_shape_refinement",
                       "defer", "retain"]
    material: str
    evidence_ids: list[str]
    reason: str


class Plan(StrictConfig):
    intents: list[Intent] = Field(max_length=28)


class Review(StrictConfig):
    observations: str
    unresolved: list[str]
    refinements: list[Intent] = Field(max_length=2)


def registry(report, source_ids):
    entries, tasks = {}, []
    for index, category in enumerate(ONTOLOGY, 1):
        found = next(row for row in report.components if row.category == category)
        parent = f"C{index:03}"
        for number, instance in enumerate(sorted(found.instances, key=lambda x: (x.name.casefold(), x.shape)), 1):
            if not instance.evidence_ids or not set(instance.evidence_ids) <= source_ids:
                raise ValueError(f"Invalid publisher evidence for {category}.")
            key = f"{parent}_I{number:03}"
            entries[key] = {**instance.model_dump(mode="json"), "component_id": parent, "instance_id": key,
                            "semantic_type": category, "presence": found.presence}
            if found.presence == "present" or (category in {"window", "door"} and number == 1):
                tasks.append({"instance_id": key, "component_id": parent, "semantic_type": category,
                              "description": instance.name, "shape": instance.shape,
                              "appearance": instance.appearance.model_dump(),
                              "views": list(VIEWS), "priority": "high" if category in
                              {"wall", "roof", "tower", "spire", "window", "door"} else "normal",
                              "status": "search_pending"})
    return entries, tasks


MATERIALS = {
    "brick_masonry": {"pale": ["smooth_stone", "light_gray_concrete"], "red_brown": ["bricks"],
                      "orange_red": ["bricks"]},
    "stone_masonry": {"pale": ["smooth_stone", "light_gray_concrete", "white_concrete"],
                      "gray": ["stone_bricks", "smooth_stone"], "cool_gray": ["polished_andesite"]},
    "plaster": {"pale": ["white_concrete", "light_gray_concrete"]},
    "painted_surface": {"pale": ["white_concrete", "light_gray_concrete"]},
    "concrete": {"pale": ["light_gray_concrete", "white_concrete"], "gray": ["light_gray_concrete"]},
    "metal_like_roofing": {"gray": ["polished_andesite", "light_gray_concrete"],
                          "cool_gray": ["polished_andesite", "light_gray_concrete"]},
    "roof_tile": {"gray": ["polished_andesite"], "cool_gray": ["polished_andesite"],
                  "orange_red": ["bricks"], "red_brown": ["bricks"]},
    "timber": {"brown": ["oak_planks"]},
}


def material_candidates(entry, palette):
    evidence = entry["appearance"]
    if (not entry["evidence_ids"] or entry["presence"] != "present" or evidence["uncertainty"] == "high"
            or evidence["opacity_requirement"] != "opaque" or entry["structural_role"] not in
            {"main_wall", "raised_wall", "main_roof", "raised_roof", "foundation"}):
        return []
    families = MATERIALS.get(evidence["material_family"], {})
    preferences = families.get(evidence["hue"], families.get(evidence["tone"], []))
    return [f"minecraft:{value}" for value in preferences if f"minecraft:{value}" in palette]
