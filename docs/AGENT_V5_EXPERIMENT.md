# M-15 Seem Kirke persistent refinement

The paired Luna experiments started from the same immutable 64-resolution Seem Kirke BlockData with 7,972 occupied cells, SHA-256 `88a8c2d0fdb11c84ce46e0b9dab29a600d490945e2b98be58ba5732253c22373`. Both reused one archived publisher perception and had the same tools, evidence policy, stopping rules and ceiling of five iterations. The publisher camera was unregistered. The two runs store separate active observations, edits, validators and critiques.

| Condition | Iteration 0 | Iteration 1 | Iteration 2 | Iteration 3 | Iterations 5 and 10 | Selected |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| V5 boxes | 640 | 3,021 | 3,021 | 3,021 | Not reached | 1 |
| V5 MobileSAM | 640 | 3,850 | 3,850 | 3,850 | Not reached | 1 |

The table reports the frozen deterministic palette-match proxy, not exact material accuracy. Iteration 1 committed 3,242 changes for boxes and 3,210 for MobileSAM. The latter used polished andesite on the main roof, the first structured palette candidate. Boxes chose light gray concrete there. Both completed the nave wall, tower wall and spire. The SAM proxy advantage reflects the selected roof material. Neither a single paired trajectory nor the score establishes a causal SAM advantage or independently measured material accuracy.

| Selected checkpoint | Nave wall | Main roof | Tower wall | Spire |
| --- | ---: | ---: | ---: | ---: |
| V5 boxes | 1,089 | 829 | 1,206 | 118 |
| V5 MobileSAM | 1,089 | 797 | 1,206 | 118 |

During iteration 1, both runs requested front, raised roof, isometric and top views. All four MobileSAM masks passed and shared geometry evidence, with 8.383 seconds of measured CPU inference. No independent SAM-only cells qualified or were edited. A geometry fallback exists in the shared policy; no committed edit in this pilot required it. Rounds 2 and 3 requested new registered crops for unresolved openings and committed zero changes. The boxes run exhausted feasible work. The SAM run stopped after two rounds without quality or valid new grounding. The two later checkpoints preserved the corresponding iteration 1 bytes.

## Resume and validation

A Windows file lock interrupted publication of the already sealed SAM iteration 1. The staged NPZ matched the seal, and the checkpoint was published after the lock cleared. A fresh continuation restored that exact checkpoint and executed only rounds 2 and 3. The original run and its API usage are retained. The continuation and independent report both verified the parent/input/output hash chain and reloaded all schematics. No model-call replay was needed for the filesystem repair. No structural regression required rollback in the live experiment. Exact rollback and filesystem recovery were exercised offline.

Both exports have 7,972 occupied cells, 0 additions and 0 removals, with occupancy IoU 1.0. The stricter opening check yielded no verified panes or doors and no usable interior route. A supplemental offline 128 inspection used the archived 29,979-block state, SHA-256 `9c718dcd5ca1a164f2308f13d586bea2a0b8db17c3a5bc3adb40e0b2f4da5212`. None of the local window checks there verified an opening. The absence of useful new evidence was the reason to defer a paid 128 pilot, ten-iteration extension and Terra confirmation. Peak RAM, independent mask IoU and in-game operation were not measured.

## Reproducibility and local files

The trajectory, active view, coordinate transform, SAM mask, component completion, change, functional, cost and final comparison panels are under `outputs/reports/agent-v5/`. `run_index.json` locates the completed runs. `deployment_index.json` identifies their checked selected NPZ and schematic files without modifying Minecraft. `iteration_metrics.csv` and each `iteration_NNN` directory hold attempted and actual edits, crop and camera identity, validations, memory and API usage. In the resumed run, `parent_path` points back to the original iteration 1. Use the [architecture commands](AGENT_V5_ARCHITECTURE.md) and [checkpoint instructions](CHECKPOINT_AND_ROLLBACK.md).

Offline preflight matched 36 historical hashes and used a real CPU MobileSAM crop with 241 visible mapped voxels. After the experiments, the historical hashes and four V4 final BlockData hashes still matched. The existing Minecraft artifact catalog accepted both V5 run entries and a schematic dry-run read back 7,972 blocks. See [coordinate audit](LOCALIZATION_COORDINATE_AUDIT.md), [failure analysis](AGENT_V5_FAILURE_ANALYSIS.md), and [API budget report](API_BUDGET_REPORT.md).

## GitHub image archive

![agent v5 comparison](results/media/agent-v5/demo-building/v5/unrecorded/multiple-or-unrecorded/comparison/aae5829342a5/agent_v5_comparison.png)

[All archived images for this experiment](results/galleries/agent-v5/README.md) · [Source credits](results/CREDITS.md)
