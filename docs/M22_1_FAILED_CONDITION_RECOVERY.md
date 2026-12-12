# M-22.1 failed condition recovery

M-22 validated **43/45 conditions (95.56%)** on its first pass. The failure rate was **2/45 (4.44%)**. This separate recovery validated **45/45 conditions (100%)**. The original matrix, failures, metrics, and gallery remain available. [First-pass report](M22_GENERALIZATION_EXPERIMENT.md) · [Original failure analysis](M22_GENERALIZATION_FAILURE_ANALYSIS.md) · [Recovery gallery](results/galleries/m22-1-recovery/README.md)

| Recovered condition | Execution change | Occupied blocks | IoU | State changes vs. Baseline | Common-mask CIEDE2000 |
| --- | --- | ---: | ---: | ---: | ---: |
| Spandet Kirke V6.2 | One fresh Luna selection with the three scene-specific groups and the existing shortlist validator | 8,627 | 1.0 | 3,510 | 15.11 → 6.25 |
| House Low Density V2 | Perception ceiling raised from 2,800 to 5,600 output tokens for one recovery trajectory | 23,880 | 1.0 | 0 | 22.81 → 22.81 |

The archived Spandet response failed validation for its two unsupported groups. The fresh request reused the R64 V6.1 masks, publisher crops, Java 1.19.2 palette, and verified candidate rankings. Luna selected the existing white concrete for both walls and polished andesite for the raised roof. Zero block states changed relative to V6.1. The occupancy, semantic ownership, protected and unresolved states, Java block IDs, and schematic readback all passed.

The original House perception was incomplete. The recovered perception used 1,981 output tokens, and planning and Critic kept the original 2,800-token limit. Prompt, policy, reference, input fingerprint and grounding fields matched the failed original. Its accepted final output matched the Baseline. The original attempt had no completed perception stage to reuse.

Across the four held-out buildings, V6.2 reduced mean paired common-mask CIEDE2000 from **20.28 to 6.78**, about **66.6%**. All four improved on this metric. Spandet tied V6.1. The evaluation covers three supported roles in Spandet, two in Museum, and one each in House and Exterior. The publisher photos are unregistered, and the score describes color on those frozen regions.

## Budget and validation

Six Luna generations and six token-count requests cost an estimated **$0.012402175** in generation and **$0.02108568** under conservative accounting. The cumulative ledger reached **$2.1305322445**, with **$3.6694677555** working headroom and **$3.8694677555** authorized headroom. All reservations settled. The audited upper bound, including planning and all three possible Critic generations, is **$0.03454**. The recorded invocation estimate omitted the final Critic pair, which was covered by the unchanged $0.05 phase ceiling. Previous outputs for all 43 successful conditions passed the original artifact and metric checks. Each recovered schematic matched its BlockData. [Budget report](API_BUDGET_REPORT.md)

To inspect or regenerate the local recovery evaluation independently of paid execution, run `python -m scripts.study_m22_recovery` from the repository root in the established Conda environment. The live runner requires explicit opt-in and a fresh recovery folder.

[Recovered matrix](m22-1/updated_experiment_matrix.json) · [Per-condition metrics](m22-1/per_condition_metrics.csv) · [Paired comparisons](m22-1/paired_comparisons.csv) · [Method summary](m22-1/method_summary.csv) · [Recovery configuration changes](m22-1/recovery_configuration_diff.json)

<!-- RECOVERY FIGURES -->

The full regression suite passed **148 tests**, and Ruff passed. The figures show offline previews.

![complete experiment matrix](results/media/m22-1-recovery/multiple-or-unrecorded/unrecorded/unrecorded/multiple-or-unrecorded/views/1e720c4dedb3/complete_experiment_matrix.png)

![v6-2 recovery before after](results/media/m22-1-recovery/spandet-kirke/v6-2/gpt-6-luna/64/comparison/92da7c40e55a/v6-2_recovery_before_after.png)

![v2 recovery before after](results/media/m22-1-recovery/house-low-density/v2/gpt-6-luna/64/comparison/a90fa6b470a6/v2_recovery_before_after.png)

![reference color error comparison](results/media/m22-1-recovery/multiple-or-unrecorded/unrecorded/unrecorded/multiple-or-unrecorded/reference/2103a9112e4a/reference_color_error_comparison.png)

![failure case gallery](results/media/m22-1-recovery/multiple-or-unrecorded/unrecorded/unrecorded/multiple-or-unrecorded/views/2bdac985aebb/failure_case_gallery.png)
