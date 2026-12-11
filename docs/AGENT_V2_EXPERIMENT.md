# M-11 live experiment on Seem Kirke

The 64-block CPU runs started from the same 7,972 positions and the exact initial NPZ SHA-256 88a8c2d0fdb11c84ce46e0b9dab29a600d490945e2b98be58ba5732253c22373. The existing PLY SHA-256 is 050caca30819e84ecb7ffb3eaf61a96ce514512ace34c25dff1e703080ae1132. The publisher reference SHA-256 is a9aeb83982a98fa2e5a288e2ea8e9b59f95cc38e4b873a216f9d385df0030f98. Its camera pose is unknown. Agent implementation 53459350757313eac883fb41593ec6888209d979 and identical Agent source, prompt, policy and tool hashes were verified across all four paid runs. Per-prompt hashes are in run_config.json.

| Method | Model | Starting/final blocks | Added/removed | Material changes | Functional edits | Hollowed blocks |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Baseline | none | 7,972 / 7,972 | 0 / 0 | 0 | 0 | 0 |
| V1 LLM and V1 LLM + SAM | prior pilot | 7,972 / 7,972 | 0 / 0 | 0 | 0 | 0 |
| V2 LLM | Luna | 7,972 / 7,972 | 0 / 0 | 47 | 0 | 0 |
| V2 LLM | Terra | 7,972 / 7,972 | 0 / 0 | 17 | 0 | 0 |
| V2 LLM | Sol | 7,972 / 7,972 | 0 / 0 | 17 | 0 | 0 |
| V2 LLM + MobileSAM | Terra | 7,972 / 7,972 | 0 / 0 | 17 | 0 | 0 |

Every V2 model committed an evidence-supported material patch with no scope or geometry violations. All four local exports were independently reloaded and verified to contain the exact same states as their NPZ files. Every final state change was from a generic material to brick. Luna's 47 replacements were for a tower-side patch, and Terra and Sol changed 16 smooth stone and one white concrete block on the same 17-block gable patch. The offline shape and exterior occupancy comparisons were 1.0.

The automatic SAM run prepared 11 regions and passed two additional candidates to the planner under the shared token ceiling. The candidate shortlist held one roof and one wall with strongest multi-view support under the local patch size cap. The paid Terra SAM run selected the existing geometry region R008 and applied the same 17 brick replacements as Terra without SAM. **SAM did not improve the final build in this comparison.** There was no selected SAM mutation and the final NPZ fingerprints are identical. The expanded candidate coverage is a preprocessing result. [SAM method](SAM_PROMPT_AUTOMATION.md)

Geometry at 64 blocks did not verify a door or a closed interior. Glazing hypotheses did not establish exact reference correspondence. No door, window, stairs, slab, entrance route, floor, or interior change was applied. The 128-block inspection found additional window hypotheses and generated registered voxel views and automatic prompts without a paid run. It still did not verify an entrance or an interior. Game behavior remains untested.

## Local files

Comparison images are in outputs/reports/agent-v2/. The directory contains agent_v1_v2_comparison.png, gpt_v2_comparison.png, actual_edit_diff.png, functional_block_v2_comparison.png, interior_v2_comparison.png and sam_auto_grounding_comparison.png. The V1 reports remain in outputs/reports/agent-pilot/. For each run, the patch_01/comparison.png shows the transaction crop and executed_actions.json stores its source, old distribution, exact blocks, new states and validation.

Run paths below are relative to outputs/experiments/demo-building/064c55bf02d00de9cbda46496ea549f4b0672f1e6f25afa48aca5ecb754f40af/resolution_64. Each contains building.schem and block_data.npz.

| Condition | Run directory |
| --- | --- |
| Baseline | baseline/no_model/kbase-261203T064102Z-673cabf089bf |
| Luna V2 | llm/gpt_a/m11-luna-261203T083150Z-89934989ce1b |
| Terra V2 | llm/gpt_b/m11-terra-261203T083322Z-644c0154922b |
| Sol V2 | llm/gpt_c/m11-sol-261203T083322Z-b98a7b6be79a |
| Terra V2 + SAM | llm_sam/best/m11-terra-sam-261203T083531Z-33e48f0bf1f6 |

The ignored local run_index.json and offline_verification.json map the run folders and verify independently reloaded exports. SHA-256 checks confirm the selected historical NPZ, schematic, metrics and configuration files were preserved. The complete suite passed 86 pytest cases and Ruff. Latest usage and the distinction between estimated and budget-accounted costs are in [API budget report](API_BUDGET_REPORT.md).

## GitHub image archive

![gpt v2 comparison](results/media/agent-v2/demo-building/v2/unrecorded/multiple-or-unrecorded/comparison/e058b50154ec/gpt_v2_comparison.png)

[All archived images for this experiment](results/galleries/agent-v2/README.md) · [Source credits](results/CREDITS.md)
