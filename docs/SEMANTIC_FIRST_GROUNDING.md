# Semantic-first 3D grounding

The publisher reference from [SuperSplat](https://superspl.at/scene/e832997f) has no verified pose. Localization uses six registered orthographic renders whose exact per-pixel indexed XYZ mapping exposes only the frontmost cell. View direction, basis, origin, scale, image size, source PLY and initial BlockData checksums remain in the local registered bundle.

The boxes condition uses exact visible IDs inside LLM boxes, filtered for a relevant exposed face. The SAM condition filters actual inference masks before following the same registered IDs. For coherent large components, a validated seed may license completion against the existing V3 surface group. The report keeps directly observed support and geometry-inferred expansion separate.

The SAM-only candidate set is direct support minus V3 geometry. A new editable surface cell requires agreement from distinct cameras, a supported role and clearance from protected or conflicting cells. Single-view candidates are recorded and excluded from independent edits. The report keeps the proposed subset, overlaps, completed surface and committed delta separately. Exact segmentation IoU and physical material accuracy require independent labels.
