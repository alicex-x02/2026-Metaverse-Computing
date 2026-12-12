# M-22 multi-building generalization

[M-22.1 recovery snapshot](M22_1_FAILED_CONDITION_RECOVERY.md) records the final 45/45 validation after the original 43/45 first pass.

The controlled matrix covers five architectural Gaussian scenes, nine historical methods, the archived 64-block CPU Baseline per scene, Luna, and the Geometry or Boxes branch appropriate to each version. Seem Kirke is the development scene. The four held-out scenes are Spandet Kirke, Museum School House, House Low Density, and Exterior Capture 001 House.

[Agent evolution benchmark](M22_AGENT_EVOLUTION_BENCHMARK.md) · [Failure analysis](M22_GENERALIZATION_FAILURE_ANALYSIS.md) · [Publisher provenance and CC BY 4.0 terms](ARCHITECTURAL_3DGS_DATASET.md) · [Full image gallery](results/galleries/m22-generalization/README.md)

## Inputs and reproduction

Audited SHA-256 seals cover downloaded PLY content, reference images, frozen initial artifacts, baseline schematics and the historical reuse candidates. The four held-out geometry quality gates were carried forward with their original limitations and fingerprints. The signed camera registration is between rendered block views and voxel positions. The publisher photo remains an unregistered visual reference.

1. Run `python -m scripts.m22_audit` before the first trial in a fresh artifact tree. It recovers the M-13 sources and 17 compatible historical conditions.
2. Run `python -m scripts.run_m22_early` and `python -m scripts.m22_late` for dry-run estimates. The initial 16 early starts and up to 12 late decisions have a combined generation and ordinary token-count upper estimate of $0.96712. The persistent ledger enforces the $1 M-22 cap and $5.80 cumulative working cap.
3. With prior authorization and a settled original budget ledger, run `python -m scripts.run_m22_early --live --scene <id>` for one audited scene at a time. Existing completed rows are skipped. Late decisions require validated checkpoints and reference-supported masks.
4. Run `python -m scripts.study_m22_results --figures`. To plan or verify Minecraft galleries, use `python -m scripts.deploy_m22` and `python -m scripts.deploy_m22 --verify-saved`. The live mode checks the dedicated world's save identity and M-20 marker before writing.
5. Review the CSVs and per-scene images. The public metadata snapshot stores audit seals, metrics, failures and camera plans. PLYs, game binaries and world saves remain local.

Offline previews use a shared orthographic frame for each building. Native screenshots were captured separately in Minecraft Java 1.19.2 after GDMC block-state readback. Historical Seem exhibits are linked by payload to the independently checked M-20 and M-21 galleries.

The regression suite passed 146 tests in the reality2craft Conda environment. Ruff passed across src, tests, and scripts. All 26 new physical exhibits passed live readback and saved-region comparison after Minecraft returned to the title screen. The original 10 M-20 and four M-21 exhibits passed the same saved-region check.

[Matrix](m22/experiment_matrix.json) · [Input provenance](m22/input_provenance.json) · [Compatibility changes](m22/compatibility_changes.json) · [Budget](API_BUDGET_REPORT.md) · [Minecraft deployment index](m22/deployment_index.json) · [Video camera manifest](m22/video_camera_manifest.json)

<!-- M22-FIGURES -->

## Verified results

**43/45 conditions validated**, with 17 reused, 26 newly verified, and 2 failed or unavailable.

| Scene | Baseline | V1 | V2 | V3 | V4 | V5 | V6 | V6.1 | V6.2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Seem Kirke | reused | reused | reused | reused | reused | reused | reused | reused | reused |
| Spandet Kirke, Danmark. | reused | new | new | reused | new | new | new | new | failed |
| Museum school house | reused | new | new | reused | new | new | new | new | new |
| House (low density) | reused | new | failed | reused | new | new | new | new | new |
| Exterior Capture 001 House | reused | new | new | reused | new | new | new | new | new |

V6.2 lowered the common-mask color distance in 3/3 scoreable held-out scene comparisons. Paired V6.2 appearance scores cover 3 of the four held-out buildings. Earlier methods with a lower distance in individual pairs include Seem Kirke V3 vs V5, House (low density) V3 vs V5, House (low density) V5 vs V6, Exterior Capture 001 House V6 vs V6.1.

26 distinct physical M-22 exhibits passed live block readback. 26 matched saved Minecraft region data. Existing M-20 and M-21 exhibitions were audited separately.

M-22 accounted $0.1629049400 across 211 HTTP requests with 317,792 generation input and 134,173 output tokens. Estimated generation cost was $0.1064615250. Cumulative accounting is $2.1094465645, leaving $3.6905534355 under the working cap and $3.8905534355 under the authorized cap. Outstanding reservations: 0.

[Video candidates](m22/video_candidate_buildings.md) · [Saved world validation](m22/saved_world_validation.json)

![dataset overview](results/media/m22-generalization/multiple-or-unrecorded/unrecorded/unrecorded/multiple-or-unrecorded/comparison/3fd94e5ad307/dataset_overview.png)

![complete experiment matrix](results/media/m22-generalization/multiple-or-unrecorded/unrecorded/unrecorded/multiple-or-unrecorded/views/f478f31a4c51/complete_experiment_matrix.png)

![all buildings all versions](results/media/m22-generalization/multiple-or-unrecorded/unrecorded/unrecorded/multiple-or-unrecorded/views/52b54cacc8fc/all_buildings_all_versions.png)

![minecraft native scene pairs](results/media/m22-generalization/multiple-or-unrecorded/unrecorded/unrecorded/multiple-or-unrecorded/minecraft/eabad474b4e2/minecraft_native_scene_pairs.png)
