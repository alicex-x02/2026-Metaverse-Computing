# M-21 Seem Kirke resolution evaluation

**R64 is the recommended demonstration result.** R128 has finer block sampling and a slightly larger connected fraction, but it did not demonstrate better architectural fidelity on the available reference. V6.2 generalized to the main roof, wall roles and foundation while retaining exact R128 occupancy. It did not validate the spire roof in R128. Neither resolution yielded a verified reference opening or a reachable supported interior.

## Controlled inputs and geometry

Both archived baselines were independently regenerated from the publisher's 226,795,353-byte local Graphdeco PLY (`050caca30819e84ecb7ffb3eaf61a96ce514512ace34c25dff1e703080ae1132`). The audit matched NPZ and schematic states, transforms, ROI, opacity, orientation and the same baseline atlas palette. Both filtered 960,991 source splats to 837,345 selected centers, with alpha ≥ 0.05, no scale filter, the original ROI, `−Y` raw up and zero Minecraft offset. The common physical frame is in relative scene units. The publisher image SHA-256 is `a9aeb83982a98fa2e5a288e2ea8e9b59f95cc38e4b873a216f9d385df0030f98`. Its camera pose and registered reference mesh were unavailable. [Publisher capture and license](https://superspl.at/scene/e832997f)

The CPU backend marks a cell occupied if it contains a selected Gaussian center. It aggregates SH DC RGB with opacity weights. It uses neither Gaussian scale and rotation for spatial support nor surface occupancy estimation. The coarse comparison projects the fine cell centers through the audited transforms into the exact R64 grid. Because both grids use the same origin and nested pitch, this is a control check that both grids still sample the same coarse extent. It cannot score geometry inside a coarse cell. Silhouette IoU on all three common projections and 3D occupancy IoU on that grid were 1.000. There were zero enclosed gaps on those coarse projections. Independent Chamfer distance and absolute surface accuracy are unavailable.

| Condition | Dimensions | Occupied | Face-connected components | Largest component | Isolated ratio | IoU with own baseline |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Baseline R64 | 64 × 58 × 26 | 7,972 | 247 | 96.79% | 2.97% | 1.000 |
| V6.2 Full R64 | 64 × 58 × 26 | 7,972 | 247 | 96.79% | 2.97% | 1.000 |
| Baseline R128 | 128 × 115 × 51 | 29,979 | 755 | 97.18% | 2.34% | 1.000 |
| V6.2 Full R128 | 128 × 115 × 51 | 29,979 | 755 | 97.18% | 2.34% | 1.000 |

R128 used half the pitch (0.247638 vs. 0.495276). Occupied volume fraction fell from 8.26% to 3.99%, and the fraction of blocks touching air rose from 94.92% to 97.30%. Fine-scale sparsity and the number of isolated cells rose from 237 to 703, even though their percentage fell. The largest component and coarse outline satisfied the declared gate. The separate Gaussian support variant was unnecessary for this gate and was not run.

## Grounding, roof, and appearance

R64 used its archived full result. R128 used cached Luna reference inventory and new Luna Boxes against registered views of its own immutable occupancy. The existing V5 memory, active-view and crop validation produced actual checkpoints 0–4. Existing V6 Boxes consumed the first sealed R128 grounding checkpoint, as with R64. It reached iteration 5 and selected the best supported state. V6.1 reached its stopping criterion without validating the steep-roof onset. An existing constructor defect in the no-onset path was corrected and the saved V6 result reused. No R64 voxel masks were projected into the R128 run. Physical thresholds scale with pitch or pitch squared. Confidence ratios and actual two-block door dimensions retain their original units.

The first sealed R128 Boxes observation supplied no `raised_roof` seed. At checkpoint 3 the Boxes proxy accepted 744 cells for that role. Selecting a later seed would change the historical checkpoint policy, so the primary comparison retained the first checkpoint. The result isolates a seed-selection limitation as well as the need to verify the steep-roof boundary. The 744 later cells are provisional Boxes support and do not establish a completed spire mask.

| Signal | R64 | R128 |
| --- | ---: | ---: |
| Predicted component mask coverage | 5,958 / 7,972 (74.74%) | 20,448 / 29,979 (68.21%) |
| Supported material roles | 5 / 5 | 4 / 5 |
| Spire roof cells assigned | 479 | 0 |
| Unresolved occupied surface cells | 1,352 | 7,869 |
| Protected occupied cells | 270 | 844 |
| Material state changes from baseline | 5,262 | 18,126 |

The V6.2 material policy reused the same verified Luna decision, reference evidence, shortlist, CIEDE2000 scores, architectural suitability and Minecraft Java 1.19.2 cache. The cache contained 933 registered block IDs, 930 texture-resolved IDs and 102 eligible candidates. Walls used bricks, the main roof used clay and the foundation used smooth stone. Clay remained the chosen spire material in the registry. R128 had no validated spire mask, so the R128 spire did not receive that canonical assignment. Eligible cells in every grounded role achieved 100% canonical consistency. Geometry was exactly equal to each baseline and protected cells were retained.

Equal-component target ΔE00 was 9.98 because the cached material decisions and reference crops were identical. This includes the unused R128 spire target. The voxel-weighted proxy changed from 10.07 to 10.41 as mask weights changed. These are reference fitting and predicted-mask consistency measurements. A single unregistered reference provides no independent segmentation labels or physical material measurements.

## Opening and interior evidence

The published render shows a row of dark arched nave windows, smaller tower openings and an entrance-like arch. The image alone does not establish whether the arch is an open entrance. The baseline-voxel diagnostic used cardinal facade projections, registered pixel-to-block maps, local crops, supported planes, surrounding frame checks and explicit proposal rejection. No 2D reference coordinate was projected into the Minecraft frame. With pitch-aware thresholds the diagnostic found four potential R64 window patches and one R128 patch, and zero supported door candidates at either scale. All failed occupancy or boundary validation. The unscaled R128 diagnostic had 12 window hypotheses under that detector's legacy cap, with zero verified. The detector is sensitive to threshold scale and raw glass color noise. Counts are hypotheses, without one-to-one registration to reference windows.

Enclosed air occupied seven R64 cells and 17 R128 cells (0.850 versus 0.258 cubic relative scene units). Both had zero enclosed cells with two-block head clearance and supporting floor. The exterior-connected supported-clearance counts include outside surfaces. Neither resolution yielded a verified path from an entrance to an interior. Functional windows, doors, inferred edits and interior modifications were omitted on this evidence.

## CPU, API and Minecraft

Three isolated timed center-voxelization passes gave 0.754 s median at R64 and 0.695 s at R128. With fixed PLY processing and such short passes, the difference does not indicate a strong runtime benefit. Peak RSS for the benchmark processes was 879,196 and 879,432 KiB including input decode and validation. The actual end-to-end CPU replays took 10.97 s and 12.11 s wall clock with 847,136 and 847,636 KiB peak RSS. The successful Luna Boxes trajectory took 148.54 s. The first localization exhausted its output tokens and was included in the ledger. M-21 used 28 HTTP requests and 14 generations including the incomplete result, 24,362 input and 13,250 output tokens, and $0.0139858950 conservatively accounted. [Budget ledger report](API_BUDGET_REPORT.md)

The successful R128 Boxes process peaked at 296,168 KiB RSS. Existing offline V6 Boxes took 27.97 s, V6.1 took 7.99 s, and the final cached V6.2 material pass took 1.83 s. The archived R64 run was reused, so the new run provides no paired end-to-end Agent speed comparison.

The four canonical artifacts were deployed in `Reality2Craft Experimen` through local GDMC 1.6.0-1.19.2, with host discovery from WSL. All 75,902 occupied cells and all air inside their boxes matched live GDMC read-back and the saved Anvil region files. There were zero missing cells, extra cells, incorrect block IDs or explicit state mismatches. The previously deployed M-20 buildings were checked again on disk and all 79,720 occupied cells still matched. Initial deployment and full live validation took 152.04 s with zero HTTP write errors.

| Condition | Origin | Placement and first verification |
| --- | --- | ---: |
| Baseline R64 | `(299, -60, 0)` | 7.26 s |
| Baseline R128 | `(399, -60, 0)` | 44.55 s |
| V6.2 Full R64 | `(299, -60, 87)` | 7.02 s |
| V6.2 Full R128 | `(399, -60, 87)` | 43.32 s |

Local experiment and figures are under `outputs/reports/m21-resolution-study/`. The `minecraft/` folder holds the exact teleport commands, world coordinates, block validation and native capture index. Creative flight and F2 can be used to reproduce a viewpoint. The game client's existing 12-chunk render distance was retained because available host memory during capture was about 1.2 GiB. Aerial views show some distance fog. The `figures/` folder contains comparable offline plots and labeled comparisons composed from native game captures. No world, source PLY, game assets or screenshots are needed in Git.

## Reproduction

The resolution gate and Boxes output-token ceiling are in `configs/m21_resolution_study.yml`. The threshold scaler in `src/geometry/spatial_scale.py` applies to any comparable scene frame. M-21's paid launcher remains scoped to the verified Seem Kirke archives.

1. Generate or verify the two CPU replays under `geometry_diagnostics/replay_r64` and `replay_r128` with `scripts.convert_gaussian_to_minecraft --backend cpu`, the recorded ROI and each resolution.
2. Run `python -m scripts.study_m21_geometry`. The corresponding `--benchmark` option measures each resolution without generating previews.
3. Use the existing sealed M-21 Luna Boxes run. To repeat paid grounding deliberately, use `scripts.run_experiment` with `--scene demo-building --method llm --agent-version v5 --resolution 128 --backend cpu --model gpt_a --budget-phase m21_resolution_boxes --max-iterations 5 --live` and an output directory outside historical results. The CLI requires the quality gate and an existing cumulative ledger.
4. Run `python -m scripts.run_m21_v62 --boxes <sealed-run-directory>` followed by `python -m scripts.study_m21_results`.
5. Run `python -m scripts.deploy_m21` for a plan, or pass `--live --saves <Prism-saves-directory>` while the approved world is open. Run `--verify-saved` after Minecraft saves. Use `scripts.capture_m20 --output outputs/reports/m21-resolution-study/minecraft --only <camera-names>` for native captures, then rerun the results script for the combined figures.

## GitHub image archive

![minecraft agent resolution](results/media/m21-resolution-study/demo-building/unrecorded/unrecorded/multiple-or-unrecorded/minecraft/dbfdafa1e0a3/minecraft_agent_resolution.png)

[All archived images for this experiment](results/galleries/m21-resolution-study/README.md) · [Source credits](results/CREDITS.md)
