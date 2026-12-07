# Iterative MobileSAM grounding

MobileSAM ViT-T runs in the existing CPU environment. The pipeline preserves original and alternative masks and classifies point disagreement, leakage and insufficient occupancy. It can choose a different returned candidate after applying the same gate. If no candidate survives, a task may request a new registered camera in a later iteration. It cannot retry unchanged evidence. A valid geometry cue can still support a bounded edit after a failed SAM attempt, with that edit marked as geometry fallback.

To recognize multiple-view support, directions must differ by about 30 degrees or more. Two crops from the same camera provide one direction. A source-state match is required for saved SAM masks, while unchanged occupancy permits reuse of geometry-only support. SAM-only candidate voxels are checked separately from geometry agreement. The reference pose is unregistered, so the publisher image contributes semantics and appearance only.
