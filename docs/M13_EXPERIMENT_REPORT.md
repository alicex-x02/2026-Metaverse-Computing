# M-13 architectural generalization

The final dataset consists of historical Seem Kirke and four new SuperSplat buildings. The cancelled FUNES heritage members and McLaren Vale Cube are absent from the experimental matrix. See [sources and licenses](ARCHITECTURAL_3DGS_DATASET.md). All Baselines used the existing CPU center-occupancy converter and palette. Existing V1, V2 and V3 Agent code and the historical builds were preserved.

## CPU conversion and offline geometry

| Building | ROI Gaussian count after minimum alpha 0.05 | 64 blocks and time | 128 blocks and time | MobileSAM prompts / registered regions / unique direct voxels | Inference |
| --- | ---: | --- | --- | --- | ---: |
| Spandet Kirke | 902,077 | 8,627 / 15.20 s | 32,913 / 16.67 s | 29 / 8 / 1,997 | 14.55 s |
| House Low Density | 276,302 | 23,880 / 12.74 s | 85,040 / 20.05 s | 47 / 14 / 3,125 | 19.29 s |
| Museum School House | 404,855 | 22,938 / 10.19 s | 77,316 / 14.60 s | 45 / 13 / 6,378 | 19.78 s |
| Exterior Capture House | 2,816,510 | 56,354 / 33.27 s | 221,628 / 41.75 s | 33 / 11 / 6,128 | 15.60 s |

Manual XYZ ROI boxes are in [scene preprocessing](../configs/gaussian_architecture_m13.yml). All four verified raw Y-down from their projections and apply a proper -Y up rotation. Baseline times are converter wall times and include previews but exclude later grounding. Separate process peak RAM was not collected. Spandet's preliminary crop clipped the tower tip. A raw local Y distribution showed points down to -26.14. The revised crop restored the spire and produced independent run and grounding artifacts. The preliminary artifacts remain local and were not used for paid experiments.

All four scene quality gates passed with limitations. House Low Density keeps some vegetation and Museum School House has residual floating points. Exterior Capture preserves a distinct half-timbered form, with an independently unverified capture process. No original camera registration is available. MobileSAM inference used six registered orthographic voxel views with deterministic automatic prompts and unchanged M-12 lifting. No manual region labels or masks were used by the live pair.

The Baseline and Agent schematic files were independently reloaded and matched to the corresponding NPZ and initial hash. The report's 128-resolution plots show finer openings in some scenes, but they are resolution diagnostics. All four geometry audits found zero door hypotheses at both 64 and 128, even with additional apparent glazing. No tested path or Minecraft deployment was recorded.

## Live Luna results at resolution 64

| Scene | Geometry-only changes | MobileSAM changes | Assessed / edited components, geometry | Assessed / edited components, SAM | Run time, geometry / SAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spandet Kirke | 303 | 303 | 6 / 2 | 6 / 2 | 44.59 / 57.05 s |
| House Low Density | 189 | 0 | 6 / 1 | 6 / 0 | 56.25 / 64.23 s |
| Museum School House | 816 | 730 | 7 / 1 | 8 / 1 | 60.47 / 69.44 s |
| Exterior Capture House | 837 | 625 | 8 / 2 | 7 / 1 | 54.55 / 69.94 s |

Edited components had at least one committed material change. Results cover the successful final runs and exclude time from the first House Low Density planning attempt. That attempt was incomplete at 2,800 output tokens and was retried once with the same model, input and limits. The two Spandet Luna outputs have identical final block states. In all eight results, the occupancy IoU is 1.0 and the changes respect protected openings and allowed masks. See [V3 interpretation](AGENT_V3_GENERALIZATION.md) for material quality and unresolved components and [the budget report](API_BUDGET_REPORT.md) for the failed attempt and subsequent usage.

Offline opening hypotheses at 64 and 128 were 6 and 12 for Spandet, 0 and 1 for House Low Density, 6 and 12 for Museum School House, and 12 and 12 for Exterior Capture House. These are geometry hypotheses for windows. Virtual interior core counts were 0 and 0, 1,327 and 0, 0 and 0, and 235 and 243, respectively. The geometry supplied no verified door or access route, so the experiment did not perform live functional edits, hollow rooms or add furniture.

## Supplementary Spandet models

| Model | Changed blocks | Run time | Estimated generation | Conservative ledger |
| --- | ---: | ---: | ---: | ---: |
| Luna | 303 | 44.59 s | $0.0043872 | $0.00673552 |
| Terra | 1,942 | 47.61 s | $0.02857775 | $0.045224025 |
| Sol | 1,942 | 51.90 s | $0.06366800 | $0.10065055 |

Terra and Sol produced byte-identical final NPZ files. Both applied white concrete to 1,639 wall blocks and polished andesite to 303 roof blocks. The review identifies an improvement in pale wall coverage relative to both Luna conditions. Terra achieves this result at lower cost on Spandet. This single comparable scene does not establish model superiority on other buildings. The supplementary models did not repeat the SAM pair.

## Local results

The report directory is `outputs/reports/m13-generalization/`. Open `generalization_comparison.png` for the reference and three conditions for each building, `dataset_overview.png` for Gaussian centers and both Baseline resolutions, and `spandet_model_comparison.png` for the model comparison. Each new scene has a six-view `<scene-id>_method_comparison.png`, component crops, actual diffs, SAM overlays and interior/functional diagnostics. `deployment_index.json` links to 21 verified schematic and NPZ pairs spanning the primary conditions, four 128-resolution Baselines and two supplemental Spandet models. `spandet_model_comparison.json` provides the direct model comparison. `run_index.json` includes per-condition metrics and component completion records. The voxel previews were rendered offline.

## Reproduce

Within WSL, activate reality2craft. Use the existing pinned SplatTransform CLI and separate MobileSAM environment. The preparation CLI requires an explicit scene so the selected order can be followed.

```bash
python -m scripts.prepare_architecture_3dgs --scene spandet-kirke --decoder node /path/to/splat-transform/bin/cli.mjs
python -m scripts.inspect_architecture_orientation data/reconstruction/incoming/spandet-kirke/point_cloud.ply outputs/reports/m13-generalization/spandet-kirke
python -m scripts.run_architecture_preparation --scenes spandet-kirke --sam-python /path/to/reality2craft-sam/bin/python --sam-source /path/to/MobileSAM-f706ad9c4eb7f219c00d9050e46328518ffb65d2
python -m scripts.run_experiment_matrix --config configs/experiments/m13_architecture_matrix.yml --dry-run --live
python -m scripts.run_experiment --scene spandet-kirke --method llm --agent-version v3 --config configs/experiments/architecture_llm.yml --live --run-name m13-luna
python -m scripts.run_experiment --scene spandet-kirke --method llm_sam --agent-version v3 --config configs/experiments/architecture_llm_sam.yml --live --run-name m13-luna-sam
python -m scripts.run_experiment --scene spandet-kirke --method llm --model gpt_b --agent-version v3 --config configs/experiments/architecture_llm.yml --live --budget-phase m13_models --run-name m13-spandet-gpt-b
python -m scripts.run_experiment --scene spandet-kirke --method llm --model gpt_c --agent-version v3 --config configs/experiments/architecture_llm.yml --live --budget-phase m13_models --run-name m13-spandet-gpt-c
python -m scripts.render_architecture_m13
```

For paid runs, retain a reviewed quality_gate.json under the scene's local M-13 report directory. Its status may be ready or ready_with_limitations and its input_fingerprint must match baseline_64.json. SAM adds a successful separate binding check for that input and transform. The dry-run command sends no API requests. The generalization renderer resolves exact completed run directories and outputs six-view comparisons, component crops, actual voxel differences and registered mask overlays. The locally generated outputs/reports/m13-generalization/deployment_index.json records validated block files, dimensions, coordinates, model and run IDs for later deployment.

Frozen Agent source and the Baseline converter come from revision `923cf9b5d335ff751a3764e16ed1c92f2e8713a9`. The scene manifests record source and PLY digests. The deployment index records each initial BlockData digest. The full test suite passed 90 tests. Ruff and all 36 historical artifact hash checks passed. The matrix dry run resolved all 12 new primary conditions. API usage is recorded in the existing cumulative ledger, with no unresolved reservations.

## GitHub image archive

![generalization comparison](results/media/m13-generalization/multiple-or-unrecorded/unrecorded/unrecorded/multiple-or-unrecorded/comparison/0dd2501f32ff/generalization_comparison.png)

[All archived images for this experiment](results/galleries/m13-generalization/README.md) · [Source credits](results/CREDITS.md)
