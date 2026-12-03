# GPT comparison for Seem Kirke

We applied the [predefined rubric](GPT_PILOT_RUBRIC.md) to one paid run per candidate. The three runs shared the Gaussian input, publisher reference, initial BlockData, geometry proposals, tools, prompts, editing policy, 24 local tool calls, two feedback refinements and the same 14,000 input and 2,800 output token ceilings per generation. All used medium reasoning. The successful debug-phase Sol run used the final comparison settings and was reused.

| Profile | Model | Components reported | Accepted / unresolved region associations | Tool calls | Material edits | Runtime | Estimated generation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gpt_a | gpt-6-luna | 6 | 1 / 3 | 0 | 0 | 32.73 s | $0.00333665 |
| gpt_b | gpt-6.1-terra | 7 | 0 / 3 | 8 | 0 | 121.92 s | $0.05012000 |
| gpt_c | gpt-6.2-sol | 9 | 0 / 7 | 7 | 0 | 87.92 s | $0.09421150 |

All three detected the main masonry, roof, tower and openings. Sol separately described the spire and cross, and distinguished a possible doorway from traversable access. Terra identified the rounded apse and separated the apparent base from the unseen structural foundation. Luna identified the major elements and made the only alignment accepted by the geometry rules, a tentative base correspondence. That acceptance does not confer independently verified localization. The region counts measure proposed associations. Components without a proposed region do not appear in the unresolved association counts.

All exports passed validation and contained identical block positions and materials. The final visual quality therefore tied. We provisionally selected Luna for Method 03 because it covered the core components, preserved the whole input, supplied the only accepted geometric association, and had the shortest runtime and lowest estimated cost. Sol gave a richer description. The pilot provides no basis for claiming that Luna edits more accurately. See [the selection record](../configs/models/best_model.yml).

The visual sheet is `outputs/reports/agent-pilot/gpt_model_comparison.png`. Actual landmark IoU, material accuracy, and overall reconstruction accuracy were unscored. There is one scene, one publisher-rendered view without camera calibration, and no independent mask annotation. This scene was also reused for the SAM comparison.
