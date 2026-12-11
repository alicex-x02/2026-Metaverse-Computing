# M-17 Seem Kirke component canonicalization

Seed-only, Boxes and MobileSAM ran on CPU with one shared live GPT-6 Luna Standard Responses decision at medium reasoning. All runs started from the archived 64-resolution Baseline with 7,972 occupied coordinates and SHA-256 `88a8c2d0fdb11c84ce46e0b9dab29a600d490945e2b98be58ba5732253c22373`. The local PLY matched its archived digest `050caca30819e84ecb7ffb3eaf61a96ce514512ace34c25dff1e703080ae1132`. The experiment used the single unregistered publisher image. [Seem Kirke source and license](https://superspl.at/scene/e832997f)

| Condition | Changed blocks | Accepted component voxels | Frozen candidate coverage | Remaining candidate mismatches | Selected / last round | Runtime |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seed-only | 3,681 | 4,446 | 74.65% | 1,365 | 1 / 1 | 2.20 s |
| Boxes | 4,935 | 5,839 | 98.04% | 111 | 4 / 5 | 15.35 s |
| MobileSAM | 4,935 | 5,839 | 98.04% | 111 | 4 / 5 | 52.38 s |

All selected component masks have 100% internal canonical-material consistency, zero mismatches and zero material entropy inside their assigned regions. The 5,956-cell common envelope comes from baseline geometry and remains fixed across runs. It measures candidate coverage. Independent segmentation accuracy was unavailable. After completion, 1,463 unprotected exterior voxels remain unassigned, including 117 inside the envelope. Six of those 117 already have the canonical block. The experiment protected 260 voxels and detected zero conflicting claims. The exact occupied coordinate sets match, occupancy IoU is 1.0, and unauthorized writes and rollbacks were zero.

| Role | Canonical block | Seed coverage | Completed coverage | Unassigned candidates |
| --- | --- | ---: | ---: | ---: |
| Main wall | bricks | 1,470 / 1,818 | 1,751 / 1,818 | 67 |
| Main roof | white_concrete | 847 / 1,313 | 1,310 / 1,313 | 3 |
| Tower wall | bricks | 1,677 / 2,229 | 2,229 / 2,229 | 0 |
| Spire | polished_andesite | 132 / 276 | 229 / 276 | 47 |
| Foundation | smooth_stone | 320 / 320 | 320 / 320 | 0 |

Completion covered 1,393 additional voxels and corrected 1,254 additional block states with the registry held fixed. Small mismatched clusters of up to four cells declined from 474 after seed replacement to 66 after completion. The frozen-mask wall entropy dropped from 2.706 bits at Baseline to 1.094 with seeds and 0.313 with completion. Spire entropy declined from 2.072 to 1.846 to 0.933 bits. Full distributions, dominant fractions and comparisons with historical builds are stored next to the plots.

| Round | Boxes edits | Boxes assigned | MobileSAM edits | MobileSAM assigned | Boxes / SAM candidate mismatches |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 | 5,046 / 5,046 |
| 1 | 3,681 | 4,446 | 3,681 | 4,446 | 1,365 / 1,365 |
| 2 | 1,171 | 5,748 | 1,180 | 5,761 | 194 / 185 |
| 3 | 69 | 5,825 | 60 | 5,825 | 125 / 125 |
| 4 | 14 | 5,839 | 14 | 5,839 | 111 / 111 |
| 5 | 0 | 5,839 | 0 | 5,839 | 111 / 111 |

Both full runs used eight registered observations in round 2 and seven in round 3. CPU MobileSAM inference took 26.099 s, and 15 prompts passed mask filtering. MobileSAM added 13 voxels beyond that round's geometry-only completion in round 2 and changed nine of them. Geometry caught up in round 3. The selected Boxes and MobileSAM NPZ digests match exactly. Both reached the fifth-turn ceiling after one no-progress turn, with a two-round patience setting.

The shared live request used 1,401 input tokens and 493 output tokens, including 219 reasoning tokens. One token-count request preceded it. The raw response used ontology category IDs. The local verifier mapped the aliases to the recorded instances by role from the settled response and preserved each material decision. No generation was replayed. The estimated generation cost was $0.00042155 and the conservatively accounted cost was $0.0006563425. [Cumulative budget](API_BUDGET_REPORT.md)

The eight PNGs, run index and deployment index are under `outputs/reports/agent-v6/`. The three schematic paths end in these versioned directories under its `runs/` folder.

- `m17-v6-seed-only-261207T062458Z-e6db2118/building.schem`
- `m17-v6-boxes-261207T062505Z-b7952b5a/building.schem`
- `m17-v6-mobilesam-261207T062525Z-26ba4e13/building.schem`

The analysis reloaded all checkpoint chains, verified each delta and protection mask, reloaded the schematic exports, decoded all eight PNGs and loaded all three builds through the existing Minecraft deployment catalog. The preflight and postflight matched 36 historical hashes and sealed V5 Luna and Astra checkpoints. The final full pytest suite passed 116 tests and Ruff passed. Minecraft gameplay remains untested. The voxel builds share visualization cameras, and the publisher image is shown with its unknown pose. See [remaining limitations](AGENT_V6_FAILURE_ANALYSIS.md).

## GitHub image archive

![final comparison](results/media/agent-v6/demo-building/v6/unrecorded/64/comparison/9975b39fa757/final_comparison.png)

[All archived images for this experiment](results/galleries/agent-v6/README.md) · [Source credits](results/CREDITS.md)
