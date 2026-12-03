# Seem Kirke comparative pilot

Method 01 reuses the verified 64-block CPU baseline. Method 02 uses provisional Best GPT Luna. Method 03 supplies the same Luna agent with MobileSAM wall and roof regions. All five baseline and agent conditions used the same initial NPZ with 7,972 blocks, SHA-256 `88a8c2d0fdb11c84ce46e0b9dab29a600d490945e2b98be58ba5732253c22373`. The PLY decoded from the published SOG has SHA-256 is `050caca30819e84ecb7ffb3eaf61a96ce514512ace34c25dff1e703080ae1132`. The common dimensions are 64 × 58 × 26.

| Result | Baseline | Luna | Luna + MobileSAM |
| --- | ---: | ---: | ---: |
| Final blocks | 7,972 | 7,972 | 7,972 |
| Added / removed / material change | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Occupancy IoU vs. initial | 1.0 | 1.0 | 1.0 |
| 6-connected components | 247 | 247 | 247 |
| Ratio of isolated single-block components | 2.97% | 2.97% | 2.97% |
| Registered SAM candidate regions | 0 | 0 | 2 |
| Accepted semantic associations | n/a | 1 geometric | 1 geometric + 1 registered voxel mask |
| Functional edits / hollowed blocks | n/a | 0 / 0 | 0 / 0 |
| Entrance reachability | unmeasured | unmeasured | unmeasured |
| Local NPZ and schematic reload | passed | passed | passed |
| Minecraft deployment | untested | untested | untested |

The input palette contains 860 brick and 1,182 glass blocks, plus stone, concrete, iron and plank blocks. The screenshot reference shows warmer masonry than many of the baseline blocks. SAM narrowed the candidate wall and roof positions and the planner used the roof preview. The agent did not apply a semantic or functional edit in either condition. Both agent outputs protected all 7,972 blocks because the enclosure was uncertain, so hollowing, walkable floor and route quality remain unscored. These comparisons validate registration and tool execution, and show no demonstrated material or functional improvement on this pilot. Occupancy IoU measures preservation of the initial voxel state. It does not verify reconstruction accuracy.

## Local artifacts

All run paths are relative to `outputs/experiments/demo-building/064c55bf02d00de9cbda46496ea549f4b0672f1e6f25afa48aca5ecb754f40af/resolution_64/`:

| Condition | Schematic path |
| --- | --- |
| Baseline | `baseline/no_model/kbase-261203T064102Z-673cabf089bf/building.schem` |
| Luna | `llm/gpt_a/pilot-luna-261203T075657Z-3e9131ddac79/building.schem` |
| Terra | `llm/gpt_b/pilot-terra-261203T075657Z-7a67f880bfa8/building.schem` |
| Sol | `llm/gpt_c/pilot-sol-v2-261203T075455Z-9accf8f592d8/building.schem` |
| Luna + MobileSAM | `llm_sam/best/pilot-luna-sam-261203T080024Z-bb6daa611119/building.schem` |

The comparison directory `outputs/reports/agent-pilot/` contains `gpt_model_comparison.png`, `method_comparison.png`, `functional_block_comparison.png`, `interior_comparison.png`, `sam_grounding_comparison.png`, `run_index.json`, and `offline_verification.json`. The script `python -m scripts.render_agent_pilot --help` describes the reproducible image generation command. The visuals use offline block faces, and cannot show actual Minecraft movement or special block animations.

## Engineering verification

The WSL reality2craft environment passed all 74 pytest cases and Ruff over src, scripts and tests. The matrix dry-run resolved all five conditions without an HTTP request. All five NPZ and schematic exports were independently reloaded and compared to the initial block states. OpenAI Python SDK version 3.62.2 was used. The API returned the exact requested model ID in each paid condition.

## Replication and next study

Use the [pilot matrix](../configs/experiments/agent_pilot_matrix.yml) with `--dry-run --live` to inspect all five configurations and estimated bounds. The actual runs were made individually via `scripts.run_experiment`, with `--scene demo-building --resolution 64 --backend cpu` and the requested `--method` and `--model`. The Baseline was reused. Sol live debug ran twice because of the evidence validation fault. Terra and Luna each ran once, and Method 03 ran once. See [live experiment](LLM_LIVE_EXPERIMENT.md) and [request accounting](API_BUDGET_REPORT.md).

For a subsequent independent evaluation, choose a different building and obtain reproducible camera metadata, region and material annotations, and a validated entrance and interior path. Give the planner a constrained label field so prose descriptions cannot invalidate otherwise admissible associations. Keep the stricter occupancy, support and confidence checks. Later, import a validated schematic into a copy of a Minecraft test world with a compatible schematic importer and check object behavior and navigation from an external spawn. Minecraft deployment was outside this pilot. See [local environment](MINECRAFT_SETUP.md).
