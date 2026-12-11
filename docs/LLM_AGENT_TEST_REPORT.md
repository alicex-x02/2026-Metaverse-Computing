# Semantic and Functional Agent test report

## Seem Kirke · 64-block offline run

The experiment used the existing E-04 immutable BlockData SHA-256 `88a8c2d0fdb11c84ce46e0b9dab29a600d490945e2b98be58ba5732253c22373`. Baseline reproduced 7,972 blocks. The functional offline run accepted the single SuperSplat reference render, emitted all stage snapshots, and recorded an approximate Gaussian query for a geometry-derived high surface. Its 7,388 centers are descriptive and do not establish semantic registration.

No door, window or protected interior was grounded confidently in this offline run. No blocks were added, removed or changed. Final block count remained 7,972, initial occupancy IoU was 1.0 and offline entrance reachability was unmeasured. This run is an exercise of inputs, stages, validation and export, not a measured semantic improvement.

## Synthetic functional workflow

The packed-shell fixture uses synthetic regions and image evidence. The scripted mock plan runs semantic grounding, exterior material refinement, isolated-block removal, a small exterior repair, functional placement and core clearing. The mock critic proposes a different wall material and rolls that transaction back. Actual committed edit records supply the results.

| Measurement | Result |
| --- | ---: |
| Valid door objects | 1 |
| Valid pane regions | 1 |
| Valid stairs / slabs / railing blocks | 1 / 1 / 2 |
| Removed interior blocks | 208 |
| Protected blocks removed by hollowing | 0 |
| Door closed / manually open | Unreachable / reachable |
| Shortest observed entrance path | 2 moves |
| Tool calls / rollbacks | 12 / 1 |
| Paid generations | 0 |

Both schematic and NPZ reload were verified. The orbit and stage comparison images are offline voxel projections, and functional details show the affected region and exact state rather than a Minecraft render.

## Regression coverage

Fixtures cover blocked entrance replacement, inconsistent door halves, pane joins, shaped and misoriented stairs, slab validity, full/empty/leaking interiors, protected roof and foundation, closed/open/blocked navigation, source correspondence, unknown region/evidence rejection, successful and rolled-back edits and request ceilings. All 71 pytest cases and Ruff passed, including the existing Gaussian, OBJ BlockData, mock Agent and experiment tests. `--live --dry-run` resolved GPT-6.2 Sol without generation. In-game verification and SAM remain untested.

Local fixture reports and comparison images are under `outputs/reports/semantic-functional/`. Seem Kirke stage comparisons and schematic are in the corresponding `outputs/experiments/demo-building/.../llm/gpt_c/` run folder.

## GitHub image archive

![pipeline comparison](results/media/semantic-functional/multiple-or-unrecorded/unrecorded/unrecorded/multiple-or-unrecorded/comparison/ecc901e25594/pipeline_comparison.png)

[All archived images for this experiment](results/galleries/semantic-functional/README.md) · [Source credits](results/CREDITS.md)
