# M-18 Seem Kirke roof refinement

Three CPU Boxes ablations used the same 7,972-block, resolution-64 Baseline and one archived publisher image. The BlockData SHA-256 was `88a8c2d0fdb11c84ce46e0b9dab29a600d490945e2b98be58ba5732253c22373` and the original PLY SHA-256 was `050caca30819e84ecb7ffb3eaf61a96ce514512ace34c25dff1e703080ae1132`. Geometry Only retained the original V6 palette. Material Only reused the V6 masks and changed only the roof registry. Full combined the two changes. No MobileSAM inference was used in the new runs. [Publisher source](https://superspl.at/scene/e832997f)

| Condition | Blocks changed vs Baseline | Historical spire (276) | Revised steep domain (359) | Historical same-owner coverage (5,956) | Runtime |
| --- | ---: | ---: | ---: | ---: | ---: |
| V6 Boxes archived | 4,935 | 229 (82.97%) | 91 (25.35%) | 5,839 (98.04%) | 15.35 s |
| V6.1 Geometry Only | 5,168 | 266 (96.38%) | 341 (94.99%) | 5,745 (96.46%) | 7.55 s |
| V6.1 Material Only | 4,942 | 229 (82.97%) | 91 (25.35%) | 5,839 (98.04%) | 1.47 s |
| V6.1 Full | 5,182 | 266 (96.38%) | 341 (94.99%) | 5,745 (96.46%) | 6.25 s |

Historical same-owner coverage fell because the old denominator counts many newly assigned roof cells as tower wall. Counting any accepted owner on the same frozen coordinates rose from 5,839 to 5,868 of 5,956. The frozen mismatch total by each arm's canonical materials was 111, 207, 115 and 208 respectively. This metric still asks the new roof cells for their historical brick material. In the revised Full envelope, 5,802/5,898 cells had the expected label and 94 had a different material. The 359-cell steep domain contains 128 historical candidates and 231 newly identified candidates. The 18 unresolved steep cells had 18 material mismatches. None had sufficient registered angular corroboration to change their historical tower-wall label. Twelve had no visible vote in the selected views. The conventional main roof held at 1,310/1,313 and the narrow foundation strip at 320/320.

The geometry conditions yielded 123 wall-to-roof changes, zero reverse transfers and 250 additional roof assignments relative to V6. Of these, 127 were previously unclassified. Eight more occupied voxels were protected at the possible apex stem above the historical protection set. The Full artifact retained 1,334 unprotected exterior voxels without a label, compared with 1,463 for V6. There were 38 unassigned cells in the transition diagnostic. Assigned masks had a 100% canonical material ratio. Area and coverage are deterministic proxies. Independent semantic segmentation accuracy was unavailable.

| Full round | Material edits in round | Revised roof assigned | Wall to roof, cumulative | New registered views |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 |
| 1 | 4,936 | 91 | 0 | 0 |
| 2 | 164 | 259 | 59 | 3 |
| 3 | 79 | 338 | 120 | 3 |
| 4 | 3 | 341 | 123 | 1 |
| 5 | 0 | 341 | 123 | 0 |

Both geometry conditions selected round 4 after reaching the five-round cap. Material Only selected round 1. Rounds used the previous accepted state and no paid calls. Resuming Full from its sealed round 3 checkpoint reproduced the same selected NPZ SHA-256. Every exported condition had exactly unchanged occupied coordinates, zero additions or removals, zero unauthorized writes and IoU 1.0.

The one shared Luna generation and its token count were conservatively accounted at $0.0007699175. Luna picked white concrete as a shared roof material. The result retains a visibly neutral tone compared to the publisher's pale blue-gray. [Roof evidence](REFERENCE_GUIDED_ROOF_MATERIALS.md) · [API ledger](API_BUDGET_REPORT.md)

Ten PNGs, the ablation data, run index and deployment index are under `outputs/reports/agent-v6-1/`. Final schematics are in the following versioned directories under its `runs/` folder.

- `m18-v61-geometry-only-261208T003918Z-536b4ccd/building.schem`
- `m18-v61-material-only-261208T003929Z-3aef24bd/building.schem`
- `m18-v61-full-261208T003935Z-7a793545/building.schem`

The checkpoint chains and selected schematics were reloaded and compared against recorded edits and protection masks. All three artifacts passed the existing Minecraft deployment catalog. All ten PNGs could be decoded. The full pytest suite passed 121 tests and Ruff passed. The historical audit verified 36 artifact hashes alongside the selected V6 checkpoint and frozen masks. Gameplay remains untested. The publisher image in the comparison has an unknown camera pose.

## GitHub image archive

![final comparison](results/media/agent-v6-1/demo-building/v6-1/unrecorded/64/comparison/a8d1e39af3a9/final_comparison.png)

[All archived images for this experiment](results/galleries/agent-v6-1/README.md) · [Source credits](results/CREDITS.md)
