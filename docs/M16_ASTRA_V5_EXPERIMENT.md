# M-16 Astra on frozen Agent V5

Two live Standard Responses API trajectories evaluated Seem Kirke at 64 blocks on CPU. The archived Baseline has 7,972 occupied blocks and SHA-256 `88a8c2d0fdb11c84ce46e0b9dab29a600d490945e2b98be58ba5732253c22373`. Both trajectories start from these exact bytes and the same unregistered publisher image as M-15. The frozen Agent revision is `7ccdbb6f8c532d9b298a6eb7cbacef71ca13dcb0`. The run metadata also records hashes for the local compatibility plumbing, prompts and policy. V5's rendering, scheduler, grounding, editing, validator, checkpoint quality rules and two-round patience were preserved.

The Models endpoint returned `gpt-6.2-astra` for the configured account. The actual generation responses reported that same ID and the Standard service tier (`default`). Both historical Luna and Astra used `medium`, low-detail image inputs, and strict text Structured Outputs. Astra perception used the same publisher image, V4 prompt bytes, ontology schema and 5,000-token ceiling as the successful archived perception inherited by Luna V5. One newly generated Astra perception was shared between the two Astra runs. Each run generated its own later observation requests, localizations, action plan and critic. The V5 ceiling for those generations stayed at 2,600 output tokens, including reasoning. The Astra compatibility additions select a verified shared perception archive and reserve a counted generation bound in the same ledger. Both branches kept a five-iteration maximum. [OpenAI model documentation](https://developers.openai.com/api/docs/models/gpt-6.2-astra)

The verified Standard short-context rates per million tokens were $8 input, $0.40 cached input, $40 output, and $10 for 30-minute cache writes. All requests were far below the 272,000-input-token threshold. There were no SDK retries or premium service tiers. [Official pricing](https://developers.openai.com/api/docs/pricing)

| Measure | Luna Boxes | Luna MobileSAM | Astra Boxes | Astra MobileSAM |
| --- | ---: | ---: | ---: | ---: |
| Changed blocks at selected checkpoint | 3,242 | 3,210 | 3,242 | 3,242 |
| Added and removed | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Last sealed iteration | 3 | 3 | 2 | 3 |
| Selected iteration | 1 | 1 | 1 | 1 |
| Common palette proxy | 3,021 | 3,850 | 3,021 | 3,021 |
| Verified window regions and doors | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Independent SAM voxels accepted and edited | — | 0 / 0 | — | 0 / 0 |
| Edits after iteration 1 | 0 | 0 | 0 | 0 |

The common column was recomputed with the same immutable initial geometry, role masks and archived Luna-reference material targets for all four conditions. The Astra-native proxy yielded the same values for these builds. Both Astra branches produced identical selected BlockData and an occupancy IoU of 1.0. The commits were 1,089 nave-wall and 1,206 tower-wall blocks to bricks, 829 main-roof blocks to light gray concrete, and 118 spire blocks to polished andesite. Luna MobileSAM chose polished andesite on the main roof, which matched the proxy's first material choice for more roof cells. The result measures palette agreement under the fixed rubric. Independent material and localization accuracy were unavailable, and this single trajectory per condition provides no statistical significance.

| Astra condition / iteration | Changed | Views / crops | Submitted / operational boxes | Grounded targets | Accepted SAM masks | Runtime | Counts / generations | Input / output / reasoning | Accounted USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Shared publisher perception | — | 1 / — | — | — | — | 30.08 s | 1 / 1 | 1,162 / 1,809 / 0 | 0.10515340 |
| Boxes 1 | 3,242 | 3 / 4 | 4 / 4 | 4 | — | 55.943 s | 4 / 4 | 8,607 / 1,536 / 351 | 0.25691160 |
| Boxes 2 | 0 | 1 / 4 | 0 / 0 | 0 | — | 10.484 s | 2 / 2 | 3,901 / 219 / 18 | 0.09544480 |
| Boxes 3, partial | — | 2 / 4 | localization blocked | — | — | — | 1 / 1 | 1,779 / 230 / 26 | 0.04925140 |
| MobileSAM 1 | 3,242 | 3 / 4 | 4 / 4 | 4 | 4 | 60.202 s | 4 / 4 | 8,890 / 1,276 / 125 | 0.25169760 |
| MobileSAM 2 | 0 | 1 / 4 | 0 / 0 | 0 | 0 | 14.417 s | 2 / 2 | 3,901 / 184 / 13 | 0.05277360 |
| MobileSAM 3 | 0 | 2 / 4 | 0 / 0 | 0 | 0 | 11.693 s | 2 / 2 | 3,384 / 279 / 51 | 0.06795624 |

The boxes phase stopped during iteration 3 after view planning. Its conservative count-only reservation of $0.154 exceeded the $0.1483922 remaining under the $0.55 phase/run limit, so the localization count and generation were never sent. The last sealed state was iteration 2, and the selected export was iteration 1. The saved partial views remain available. MobileSAM stopped after two rounds without quality improvement or new grounding. Iterations 4 and 5 were unreached in both branches. The unused contingency stayed available. Controller runtimes including setup and reconciliation were 77.85 s for boxes and 90.24 s for MobileSAM. MobileSAM inference in its first round took 8.457 s. Four masks passed, no mask was evaluated for an opening, and no independent SAM-only cells qualified for or received edits. Both runs had zero rollbacks, no committed validation failure and no verified route to an interior. The envelope was uncertain and navigation recorded `not_measured`.

The paired Astra campaign accounted for **$0.87918864**, versus $0.015670105 for the historical marginal Luna V5 calls. M-15 reused an already-paid Luna perception. Even excluding Astra's shared initial perception, the comparable iteration phases accounted for $0.77403524. Timing and cost are descriptive for these runs. For this scene, the extra spend did not improve the common proxy or functional outcomes over Luna. Some identical Astra prompts returned cached input in MobileSAM, so the two measured costs should not be treated as an intrinsic cost of each grounding method. See [ledger and remaining headroom](API_BUDGET_REPORT.md).

## Local artifacts and reproduction

The eight visualizations, component-level and iteration-level metrics, budget records, run index and deployment index are under `outputs/reports/m16-astra/`. The `shared/` subdirectory contains the actual Astra publisher perception with its input hashes, access verification and usage. The independently versioned output directories end in `m16-astra-boxes-261207T052841Z-8ab483a66b5a` and `m16-astra-sam-261207T052841Z-df9da09b9a4e`. The deployment index supplies their full paths. Each exports `final/building.schem` and `final/block_data.npz`. Every sealed checkpoint and both selected exports passed NPZ/schematic equivalence checks. The public reference is displayed with its unknown camera pose. The four voxel results use common isometric and front cameras. Minecraft gameplay was untested and the live world was not modified.

The preflight verified the Baseline count and digest, the archived Luna input image, the archived perception prompt and schema, and the original budget. The comparison reloaded both Luna and both Astra checkpoint chains, verified each saved delta against consecutive block states, and checked all 36 historical artifact hashes. The Minecraft deployment catalog independently loaded both Astra conditions from the new run index. All eight PNGs passed decoding checks. See [failure comparison](ASTRA_LUNA_FAILURE_COMPARISON.md) for the stage-by-stage findings.

Exact resume identity includes Agent file hashes. Resume of an M-15 Luna checkpoint requires its archived M-15 revision. The comparison and deployment readers can open both campaigns from the current revision.

Full offline validation finished with 111 pytest tests passing and a clean Ruff check. The first full test attempt exposed a missing identifier in the new synthetic ledger fixture. Correcting the fixture and rerunning the suite required no additional API calls.

```bash
python -m scripts.prepare_m16_astra
python -m scripts.prepare_m16_astra --live
python -m scripts.run_experiment --scene demo-building --method llm --config configs/experiments/llm_v5_astra.yml --agent-version v5 --resolution 64 --backend cpu --max-iterations 5 --early-stopping --live --run-name m16-astra-boxes
python -m scripts.run_experiment --scene demo-building --method llm_sam --config configs/experiments/llm_sam_v5_astra.yml --agent-version v5 --resolution 64 --backend cpu --max-iterations 5 --early-stopping --live --run-name m16-astra-sam
python -m scripts.render_m16_astra --boxes <boxes-run> --sam <sam-run>
```

## GitHub image archive

![model comparison](results/media/m16-astra/demo-building/v5/astra/64/comparison/8bc85fdf777a/model_comparison.png)

[All archived images for this experiment](results/galleries/m16-astra/README.md) · [Source credits](results/CREDITS.md)
