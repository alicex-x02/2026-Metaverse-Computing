# Seem Kirke live semantic agent

The 64-block CPU pilot used the existing Seem Kirke Gaussian PLY, its 7,972-block conversion, and one publisher-rendered reference. The PLY and initial block hashes and reference hash are recorded per run. The reference has no matching camera pose. All successful live runs used real OpenAI Responses API image inputs and Structured Outputs with medium reasoning. The planner selected schema-constrained local tools. The editor ran those tools and checked their results. [Seem Kirke reference](https://superspl.at/scene/e832997f)

| Run | Model | Observed / rejected tool calls | Applied edits | Outcome |
| --- | --- | --- | --- | --- |
| Initial debug | Sol | 0 / 0 | 0 | Perception completed. The evidence validator rejected its voxel-view citations before planning. |
| Final profile | Sol | 7 / 0 | 0 | Used region preview, general preview, region inspection and interior detection. |
| Final profile | Luna | 0 / 0 | 0 | Identified key elements and abstained. |
| Final profile | Terra | 7 / 1 | 0 | Used region preview, region inspection and interior detection. Entrance inspection lacked a valid region. |
| SAM condition | Luna | 4 / 1 | 0 | Used the SAM roof preview, structure validation and interior detection. Entrance inspection lacked a valid region. |

The first paid Sol response exposed a shared validator fault. We separated the publisher reference ID `S1` from named voxel views, permitted both types in perception, and kept the requirement for a real reference citation in each proposed edit alignment. Observations with unsupported citations are downgraded with recorded corrections. The debug response and ledger entry remain local. Only the second Sol run enters the model comparison. Luna and Terra used the same final comparison prompts and policy.

Each completed run preserved the shape and materials. The models observed warm brick masonry, a cool pitched roof, a pointed tower, and arched openings. Appearance alignments often used descriptive labels such as “main nave roof” or “upper tower spire” where the editor expects an exact component key. Other alignments had low confidence or lacked a clearly isolated candidate. No wall, roof, pane, door, stair, slab or railing edit was applied. The voxel shell did not enclose a reliably identifiable interior. All 7,972 blocks were protected and there was no eligible removal or measured route. The functional edits and block states were covered by offline tests. This live pilot demonstrated real reasoning, local tool execution, abstention, and export. Live mutation and in-game behavior remain unverified.

See [model comparison](GPT_MODEL_COMPARISON.md), [method comparison](AGENT_COMPARATIVE_EXPERIMENT.md), and [budget report](API_BUDGET_REPORT.md).

## GitHub image archive

![method comparison](results/media/agent-pilot/demo-building/unrecorded/unrecorded/multiple-or-unrecorded/comparison/fdcb82a3c3af/method_comparison.png)

[All archived images for this experiment](results/galleries/agent-pilot/README.md) · [Source credits](results/CREDITS.md)
