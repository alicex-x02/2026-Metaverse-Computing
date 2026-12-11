# M-12 Seem Kirke global material pilot

The four paid runs used the same Seem Kirke 64-block CPU conversion, 7,972 initial blocks, PLY SHA-256 050caca30819e84ecb7ffb3eaf61a96ce514512ace34c25dff1e703080ae1132, and initial NPZ SHA-256 88a8c2d0fdb11c84ce46e0b9dab29a600d490945e2b98be58ba5732253c22373. The frozen Agent implementation was Git commit 5e68ba4. Actual run metadata verifies identical source, prompt, reference, tool and both policy hashes. The SAM variants add validated regions from the full existing MobileSAM manifest. We reused the successful Luna development run as the geometry condition.

| Condition | Main walls | Main roof | Tower walls | Raised roof | Total changes | API generations | Run time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline and V1 | 0 | 0 | 0 | 0 | 0 | Historical | Historical |
| Terra V2 | 0 | 0 | 17 | 0 | 17 | Historical | Historical |
| Luna V3 | 1,089 | 797 | 1,206 | 118 | 3,210 | 3 | 38.95 s |
| Luna V3 + SAM | 1,089 | 797 | 1,206 | 118 | 3,210 | 3 | 41.01 s |
| Terra V3 | 1,089 | 797 | 1,206 | 118 | 3,210 | 4 | 95.25 s |
| Terra V3 + SAM | 1,089 | 829 | 1,206 | 125 | 3,249 | 3 | 57.89 s |

Both Luna conditions and Terra without SAM chose brick walls and polished andesite roofs, producing byte-identical final NPZ files. The Terra SAM condition chose light gray concrete for roofs with the same brick walls. Its output differs throughout the approved roof masks because the target material differed. The difference of 39 in state-change counts reflects how many cells already matched either target. It does not show more ground coverage or a causal SAM advantage from a single pair. All conditions preserved 7,972 occupied coordinates, exterior occupancy and silhouettes. NPZ/schematic reloads, policy-eligible palette counts, and exact per-voxel change provenance passed independent checks. Zero changes touched a protected opening or occurred outside approved masks.

Each run performed four material transactions, assessed seven or eight architectural observations, and left three or four observations unresolved. In each, the tracker labels three material groups partially edited because excluded boundaries remain and one complete within its mask. The combined exact editable masks contain 4,178 occupied coordinates. A further 3,794 occupied cells are outside those masks or protected. Policy-defined mismatches fell from 3,210 or 3,249 to zero in the selected in-scope masks. This tests throughput and consistency, rather than independently annotated material accuracy. There was no geometry or functional substitution, no rollback, no safe interior core, zero eligible removals, and no verified entrance path. Minecraft deployment remains untested.

## Reference review and artifact provenance

The [predefined visual gate](AGENT_V3_VISUAL_RUBRIC.md) verified broader red-brown walls against the publisher rendering, distinct base and roof boundaries, and much less cyan glass-like color on the main roof. Both optional Terra conditions were then run to test whether a different model would reproduce the scopes. The remaining gray roofs are darker or less blue than the original reference. The upper spire retained untreated patches, fine openings remain unresolved, and the reference has no registered camera. No geometric ground-truth or absolute material accuracy is claimed. The V2 Terra selection remains untouched.

Terra without SAM requested one corrective spire pass. Its first correction included S1 and valid preview names in the same list, and the frozen validator rejected the mixed citation type. The same saved response was replayed offline after accepting known preview IDs alongside mandatory source evidence. The approved mask then had zero remaining eligible changes. The remaining spire patches are outside verified scope. The live exports were preserved and no paid retry was needed.

## Local results

All four runs share outputs/experiments/demo-building/064c55bf02d00de9cbda46496ea549f4b0672f1e6f25afa48aca5ecb754f40af/resolution_64/:

| Condition | Run folder containing building.schem |
| --- | --- |
| Luna geometry | llm/gpt_a/m12-luna-261204T021517Z-41c4cb5b125d |
| Luna + MobileSAM | llm_sam/gpt_a/m12-luna-sam-261204T021624Z-a4916918040a |
| Terra geometry | llm/gpt_b/m12-terra-261204T021726Z-4207449c2609 |
| Terra + MobileSAM | llm_sam/gpt_b/m12-terra-sam-261204T021726Z-fb5dba0fc24a |

The local outputs/reports/agent-v3/ includes agent_v3_comparison.png, component_assembly.png, component_material_comparison.png, global_edit_diff.png, sam_component_utilization.png and component_completion_summary.png. Read run_index.json for schematic locations and component_comparison_metrics.json for group and provenance counts. The visualizations are offline colored voxel displays. Historical V1 and V2 NPZ, schematic, metrics and run configuration hashes were rechecked before rendering.

## Commands used

```bash
python -m scripts.run_experiment --scene demo-building --method llm --agent-version v3 --model gpt_a --resolution 64 --backend cpu --live --budget-phase v3_development --run-name m12-luna
python -m scripts.run_experiment --scene demo-building --method llm_sam --agent-version v3 --model gpt_a --resolution 64 --backend cpu --live --budget-phase v3_comparison --run-name m12-luna-sam
python -m scripts.run_experiment --scene demo-building --method llm --agent-version v3 --model gpt_b --resolution 64 --backend cpu --live --budget-phase v3_terra --run-name m12-terra
python -m scripts.run_experiment --scene demo-building --method llm_sam --agent-version v3 --model gpt_b --resolution 64 --backend cpu --live --budget-phase v3_terra --run-name m12-terra-sam
```

The full suite passed all 88 pytest cases. Ruff passed over src, scripts and tests. No paid SAM inference, GPU, Sol or Astra was used. See [costs](API_BUDGET_REPORT.md) and [SAM utilization](SAM_V3_UTILIZATION.md).

## GitHub image archive

![agent v3 comparison](results/media/agent-v3/demo-building/v3/unrecorded/multiple-or-unrecorded/comparison/5469ccd13560/agent_v3_comparison.png)

[All archived images for this experiment](results/galleries/agent-v3/README.md) · [Source credits](results/CREDITS.md)
