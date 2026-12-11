# M-14 Seem Kirke V4 experiment

The experiment used the archived 64-resolution Seem Kirke input, 7,972 occupied cells and initial SHA-256 `88a8c2d0fdb11c84ce46e0b9dab29a600d490945e2b98be58ba5732253c22373`. The publisher image has no verified pose. Luna ran with medium reasoning. Both conditions in each pair shared the initial input, palette, publisher image, perception and localization, with separate planning and critique decisions. The historical Seem Kirke conditions were read from their archived files.

## Actual primary pair

| Condition | Material changes | Added | Removed | Valid doors or panes |
| --- | ---: | ---: | ---: | ---: |
| Archived Baseline | 0 | 0 | 0 | 0 |
| Archived V3 Luna geometry | 3,210 | 0 | 0 | 0 |
| Archived V3 Luna + MobileSAM | 3,210 | 0 | 0 | 0 |
| V4 Luna boxes | 2,114 | 0 | 0 | 0 |
| V4 Luna + MobileSAM | 1,329 | 0 | 0 | 0 |

Luna evaluated all 17 categories. It recorded 9 present, 7 absent and 1 frame category not observable, with 12 instances. Observations included the nave and tower walls, nave roof, three window hypotheses, entrance, tower, spire, foundation and finial. The categories reflect the model's observations, with no independent annotation for every absence.

The model provided 12 box/point hypotheses in the initial batches, all on the front view. Eleven met the prompt confidence and coordinate gate. MobileSAM attempted those 11 prompts and nine masks passed pixel checks. Some accepted masks still yielded no usable occupied surface or verified air opening. Both conditions changed the brick tower wall and opaque spire. Only the boxes condition found enough direct roof support to complete the broad roof. It changed 790 nave roof cells, versus 5 for the SAM condition. The initial wall box directly hit 252 occupied cells but failed to corroborate the V3 nave wall mask. The two conditions did not edit that wall on the primary pass. The visible nave roof retained cyan patches in the SAM run, and exact physical material accuracy was not measured.

No independently corroborated SAM-only cells became editable on the primary pair. Front-only prompts lack independent views, and the visible semantic relevance of a mask is distinct from pixel IoU. All primary conditions preserved occupied coordinates. Review of output images and transaction deltas showed no opening or out-of-scope material writes.

## Targeted follow-up pair

The follow-up reused the same perception and all original prompt observations. One new, bounded Luna request localized the open nave-wall and roof tasks on complementary registered cameras. It proposed a back view for the wall and an isometric view for the roof.

| Luna V4 condition | Nave wall | Nave roof | Tower wall | Spire | Total material changes | Runtime |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary boxes | 0 | 790 | 1,206 | 118 | 2,114 | 79.81 s |
| Primary MobileSAM | 0 | 5 | 1,206 | 118 | 1,329 | 31.25 s |
| Follow-up boxes | 1,089 | 790 | 1,206 | 118 | 3,203 | 47.53 s |
| Follow-up MobileSAM | 0 | 792 | 1,206 | 118 | 2,116 | 30.85 s |

In the follow-up, the boxes path used the rear facade cue to corroborate the existing nave-wall region and applied bricks. The SAM path rejected the new rear wall masks because the candidate masks disagreed with the model's points. It did accept the new isometric roof mask, allowing roof completion with polished andesite. This supports a practical benefit from adding viewpoints while showing that the current SAM gate can lose otherwise useful wall evidence. MobileSAM accepted 10 of 13 follow-up masks. Neither experiment accepted or committed an independent SAM-only edit. The four final geometries retained all 7,972 initial cells and had no added cells. Both matched comparisons and all schematic reloads passed. MobileSAM CPU runs took 2.937 s initially and 5.932 s for the follow-up. The first condition in each pair includes shared setup/request time. Peak RAM was not recorded.

Across instances, primary masks yielded 652 unique directly supported occupied cells, 164 cells in agreement with geometry, and 514 provisional SAM-only cells. The second run yielded 797 direct, 484 overlapping, 523 provisional SAM-only, and 5 cells seen from distinct views. Those five were not eligible independent SAM edits. The independent NPZ audit found zero protected or out-of-mask writes in all four exports. Each phase's `evaluation_summary.json` records the unique counts.

Terra was deferred because the observed bottleneck was registered point/region agreement and opening verification. The two Luna pairs already tested the complementary-view question, and none supported another functional experiment.

## Resolution and functionality

The offline 128 input contains 29,979 blocks, SHA-256 `9c718dcd5ca1a164f2308f13d586bea2a0b8db17c3a5bc3adb40e0b2f4da5212`. Geometry-only window candidates increased from 4 at 64 to 12 at 128, with zero door candidates at both. An additional offline audit projected the actual 64 semantic window and entrance prompt boxes between the registered orthographic voxel views. It found zero verified 128 window or door regions. This replay checks sensitivity to resolution, without assuming the publisher image is calibrated. No paid 128 pair was launched because it did not establish safe opening evidence.

Both resolutions had zero verified interior core cells or floor candidates. The 64 experiments generated no validated window pane, door, stair, slab or interior removal. Offline unit fixtures exercise a true two-block doorway, valid Block States, and removal with shell/support preservation. In-game navigation, physical material accuracy and exact mask IoU were not measured.

## Local files

The primary `outputs/reports/agent-v4/run_index.json` points to each historical and primary `building.schem`. `outputs/reports/agent-v4/focused/run_index.json` covers the second pair. Both folders hold the eight comparison PNGs. The matched registered renders, prompts and raw MobileSAM masks are indexed from each run's `shared_evidence.json`. `semantic_masks.npz` and `opening_cells.npz` store exact occupancy and air hypotheses. The transaction and completion JSON files distinguish permitted from committed changes. The offline replay is `resolution_128_opening_audit.json`. See the [budget report](API_BUDGET_REPORT.md) for API usage and [reproduction steps](AGENT_V4_ARCHITECTURE.md) for commands.

The offline preflight verified 36 historical artifact hashes and ran real MobileSAM on an archived geometry prompt. The full developer suite passed 103 tests and Ruff passed.

## GitHub image archive

![agent v4 comparison](results/media/agent-v4/demo-building/v4/unrecorded/multiple-or-unrecorded/comparison/a3869f9c15be/agent_v4_comparison.png)

[All archived images for this experiment](results/galleries/agent-v4/README.md) · [Source credits](results/CREDITS.md)
