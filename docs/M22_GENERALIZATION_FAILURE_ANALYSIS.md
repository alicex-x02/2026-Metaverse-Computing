# M-22 generalization failure analysis

[M-22.1 recovery snapshot](M22_1_FAILED_CONDITION_RECOVERY.md) records the final 45/45 validation after the original 43/45 first pass.

The benchmark preserves failed trajectories, deferred roles, no-edit decisions and absent comparisons. The complete matrix records which conditions reached final artifact validation and which dependencies were unavailable. Grounding evidence is tied to the actual occupied voxels in each immutable reconstruction.

| Scene | Input limitation carried forward from M-13 |
| --- | --- |
| Spandet Kirke | Coarse spire and roof noise can leave a visually obvious role without a reliable V5 first-checkpoint mask. |
| Museum School House | Occluded sides and the surrounding tree/ground reconstruction restrict reliable localization. |
| House Low Density | The publisher image shows several neighboring buildings and vegetation. Appearance samples use the main structure only when a comparable surface is clear. |
| Exterior Capture 001 House | Timber, infill and dormer details can be conflated into one coarse role. A broad wall crop cannot provide a valid approximation of both materials. |

The first Spandet V4 attempt used the original Boxes branch, which also ran SAM for a diagnostic admission check. Its artifacts remain supplementary. The strict condition uses the already recorded Luna perception and registered boxes, with a visible-box admission check and the same geometric transaction policy. V5 consumes only the sealed scene perception registry and Boxes localization. The earlier Spandet V4 diagnostic masks were never its grounding input.

Museum V2 counted 15,279 input tokens for one Critic request, above its 14,000-token ceiling. The generation was blocked. Its already validated output was retained, the count-only request was reconciled conservatively using the existing rate, and the rejected generation was never retried.

House Low Density V2 reached its 2,800-output-token perception limit after 3,099 input tokens. The scene retains the failed attempt and its budget charge. The first Spandet and Museum V6 preflights looked for a conversion summary in the published Baseline folder. The summary lives in the verified cache bundle. The first House V6.2 preflight passed a single polygon to an interface that expects a list of polygons per role. Both wrapper corrections happen before generation, and recovery checks the persistent ledger before allowing any request.

Late methods can run only once their frozen predecessors provide compatible, independently checked masks. Material reference polygons are reviewed 2D crop annotations on publisher photos, not mask labels. Single-image lighting, occlusion and perspective limit what CIEDE2000 can establish. A missing unsupported role does not count as a segmentation miss. Quantitative coverage describes predicted masks.

Spandet V6.2 supplied three eligible groups. Luna returned valid-looking choices for those groups and included two extra roles, the main roof and foundation, which lacked paired editable evidence. The whole response failed the original group validator before mutation. The later adapter supplies a scene-scoped enum and omits deferred roles from the decision payload. Museum's original schema returned a valid decision, while House Low Density and Exterior used the constrained schema. The failed Spandet decision remains part of the benchmark.

[Condition failures and unresolved prerequisites](m22/failed_conditions.json) · [Count-only recovery](m22/budget_count_only_recovery.json) · [Benchmark](M22_AGENT_EVOLUTION_BENCHMARK.md)

<!-- M22-FIGURES -->

## Observed outcomes

- Spandet Kirke, Danmark. V6.2 — ValueError: Luna returned an unknown material group.
- House (low density) V2 — RuntimeError: Live perception failed (RuntimeError).

![failure case gallery](results/media/m22-generalization/multiple-or-unrecorded/unrecorded/unrecorded/multiple-or-unrecorded/views/c5e98846c8d2/failure_case_gallery.png)

![material consistency comparison](results/media/m22-generalization/multiple-or-unrecorded/unrecorded/unrecorded/multiple-or-unrecorded/comparison/6ed392f39055/material_consistency_comparison.png)
