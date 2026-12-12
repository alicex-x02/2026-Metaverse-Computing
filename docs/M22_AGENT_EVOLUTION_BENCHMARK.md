# M-22 Agent evolution benchmark

[M-22.1 recovery snapshot](M22_1_FAILED_CONDITION_RECOVERY.md) records the final 45/45 validation after the original 43/45 first pass.

[Experiment and reproduction](M22_GENERALIZATION_EXPERIMENT.md) · [Failure analysis](M22_GENERALIZATION_FAILURE_ANALYSIS.md)

| Method | Existing policy exercised |
| --- | --- |
| Baseline | Frozen CPU geometry and original palette mapping. |
| V1 | First semantic perception, editing plan, and Critic feedback. |
| V2 | Risk-aware tools and validated component IDs. |
| V3 | Geometry-driven component groups and global edits. |
| V4 | Semantic-first inventory, registered boxes, and geometry-gated surface assignments. |
| V5 | Iterative grounding and planning with memory, active views, rollback, and sealed checkpoints. |
| V6 | Existing material registry and component mask completion from the first sealed V5 grounding checkpoint. |
| V6.1 | Existing hierarchical roof policy with an optional supported steep role and roof material evidence. |
| V6.2 | Existing CIEDE2000, game-texture descriptors and architectural shortlist with a Luna decision on frozen V6.1 masks. |

Occupancy and block-state differences are exact against each scene's signed Baseline. The per-method material counts describe the entire structure. They do not assign aesthetic value to uniformity. Each CIEDE2000 cell compares observed photograph color with Java block texture appearance in the same frozen evaluation mask for each scene. Masks are inherited algorithmic predictions, and every method uses the same denominator where the palette resolves states. No independent 3D semantic annotation or human scores are available. Scenes without defensible shared masks have missing appearance values.

The fixed V6 palette and V6.1 roof shortlist were used for every building. V6.2 uses the pinned Minecraft 1.19.2 cache with 933 registered IDs, 930 resolved descriptors and 102 eligible static architectural blocks. Photo samples follow the same luminance-trimming and appearance calculation. Separate roles retain separate shortlists when supported. A shell or material metric does not measure reconstruction accuracy against real 3D geometry.

Primary cross-scene aggregation gives each held-out building equal weight. Voxel-weighted geometry is available separately. A closure with no accepted change remains a completed condition when its final schematic validates. Blank metrics indicate unavailable evidence.

On the three held-out buildings with completed V6.2 outputs, the paired mean CIEDE2000 dropped from **22.00 to 6.95**. V6.2 had the lowest reported distance among completed methods on those scenes' common evaluation regions. The paired result covers two Museum roles and one roof role each for House Low Density and Exterior. It does not measure the appearance of the unregistered whole facade or prove that the texture is architecturally correct. All 43 published conditions retained exact baseline occupancy.

| Held-out building | Baseline | V6.1 | V6.2 | Common roles |
| --- | ---: | ---: | ---: | ---: |
| Spandet Kirke | 15.11 | 6.25 | — | 3 |
| Museum School House | 16.44 | 10.80 | 10.35 | 2 |
| House Low Density | 22.81 | 19.86 | 6.46 | 1 |
| Exterior Capture 001 House | 26.74 | 28.57 | 4.05 | 1 |

Earlier methods sometimes gave a better color fit in intermediate comparisons. House Low Density V5 had a lower color error than V6, by 0.96 CIEDE2000. Exterior V6 had a lower roof color error than V6.1, by 4.87. Spandet V6.1 remains the strongest validated late result for that church under this evaluation.

[Per-condition metrics](m22/per_condition_metrics.csv) · [Per-building status](m22/per_building_summary.csv) · [Method aggregates](m22/method_summary.csv) · [Paired comparisons](m22/paired_comparisons.csv) · [Appearance denominators](m22/material_metrics.csv) · [Qualitative rubric](m22/qualitative_evaluation_rubric.md)

<!-- M22-FIGURES -->

## Observed edits and appearance

V6.2 lowered the common-mask color distance in 3/3 scoreable held-out scene comparisons. Paired V6.2 appearance scores cover 3 of the four held-out buildings. Earlier methods with a lower distance in individual pairs include Seem Kirke V3 vs V5, House (low density) V3 vs V5, House (low density) V5 vs V6, Exterior Capture 001 House V6 vs V6.1.

The table shows changed block states on shared occupied coordinates.

| Scene | V1 | V2 | V3 | V4 | V5 | V6 | V6.1 | V6.2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seem Kirke | 0 | 47 | 3210 | 2114 | 3242 | 4935 | 5053 | 5262 |
| Spandet Kirke, Danmark. | 0 | 0 | 303 | 889 | 303 | 3452 | 3510 | — |
| Museum school house | 0 | 314 | 816 | 730 | 730 | 12013 | 12013 | 12287 |
| House (low density) | 0 | — | 189 | 0 | 410 | 3015 | 3139 | 3235 |
| Exterior Capture 001 House | 0 | 0 | 837 | 42 | 625 | 21637 | 21643 | 21656 |

![baseline vs v62 all buildings](results/media/m22-generalization/multiple-or-unrecorded/baseline/none/64/views/1c5478c7009d/baseline_vs_v62_all_buildings.png)

![reference color error comparison](results/media/m22-generalization/multiple-or-unrecorded/unrecorded/unrecorded/multiple-or-unrecorded/reference/8274e67ed4d3/reference_color_error_comparison.png)

![geometry preservation comparison](results/media/m22-generalization/multiple-or-unrecorded/unrecorded/unrecorded/multiple-or-unrecorded/comparison/6177e29eb436/geometry_preservation_comparison.png)

![component grounding comparison](results/media/m22-generalization/multiple-or-unrecorded/unrecorded/unrecorded/multiple-or-unrecorded/grounding/82e5e03c150e/component_grounding_comparison.png)
