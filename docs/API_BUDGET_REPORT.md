# API budget for the Seem Kirke pilot

The user authorized up to $3.00. The ledger enforced the conservative working cap of $2.80 and separate phase caps. Before each token-count/generation pair it reserved the worst configured input and output cost with a margin, including an allowance for token counting. Completed calls were reconciled using returned tokens and the configured published rates, with a separate conservative allowance for counting. Unknown usage keeps its full reservation. The SDK retries were disabled and the campaign was restricted to Luna, Terra and Sol. [OpenAI API pricing](https://developers.openai.com/api/docs/pricing)

| Run | Count / generation requests | Input | Output | Reasoning subset | Estimated generation | Accounted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sol debug | 1 / 1 | 5,049 | 1,941 | 0 | $0.03203100 | $0.04911885 |
| Sol final | 4 / 4 | 19,615 | 4,518 | 277 | $0.09421150 | $0.15757390 |
| Luna | 3 / 3 | 13,487 | 3,302 | 1,747 | $0.00333665 | $0.00552478 |
| Terra | 5 / 5 | 21,919 | 4,545 | 1,643 | $0.05012000 | $0.08527063 |
| Luna + MobileSAM | 4 / 4 | 18,782 | 5,927 | 3,233 | $0.00531095 | $0.00842457 |
| Total | 17 / 17 | 78,852 | 20,233 | 6,900 | $0.18501010 | $0.30591272 |

There were 34 HTTP requests, zero automatic retries and zero open cost reservations at the end. Phase accounting was $0.20669275 debug, $0.09079540 comparison, $0.00842457 SAM and $0.00 each for verification and reserve. The failed debug run is included. Remaining authorized headroom was $2.69408728 and working headroom was $2.49408728. No planned condition was omitted for budget. The dollar values are estimates, and actual account billing was not reconciled against an invoice.

The local audit files are `outputs/budget/kirke-live-pilot-v1/budget_ledger.json` and `usage_summary.json`. The run folders retain `api_usage.jsonl` and the raw structured responses separately. The project `.env` and local output tree are Git-ignored. Use `--dry-run --live` to show configured bounds without requests. The pre-request bound at the pilot limits was $0.00539 for Luna, $0.05390 for Terra and $0.10780 for Sol. The ledger checks cumulative and phase headroom again before each pair.

## M-11 Agent V2 continuation

V2 used the original kirke-live-pilot-v1 persistent ledger. The starting V1 accounted cost was $0.3059127225 and the cumulative limits remained $2.80 working and $3.00 authorized. V2 incremental phase caps sum to $2.25. Before each request, the guard checks the phase, V2 total, existing settled and unknown reservations, and cumulative working cap.

| V2 run | Count / generation | Input | Output | Reasoning subset | Est. generation | Conservatively accounted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Luna development and frozen comparison | 3 / 3 | 28,246 | 4,295 | 1,390 | $0.005678025 | $0.0101296525 |
| Terra | 3 / 3 | 27,118 | 3,038 | 681 | $0.049085250 | $0.0912810250 |
| Sol | 3 / 3 | 27,122 | 2,960 | 90 | $0.097400500 | $0.1817260500 |
| Terra + automatic MobileSAM | 3 / 3 | 27,999 | 2,772 | 449 | $0.045154500 | $0.0881685750 |
| V2 total | 12 / 12 | 110,485 | 13,065 | 2,610 | $0.197318275 | $0.3713053025 |

Terra + SAM reported 3,085 cached input tokens. V2 had no failed HTTP calls, retries or unresolved reservations. Combined V1 + V2 totals are $0.382328375 estimated generation and $0.677218025 conservatively accounted. Remaining authorized headroom is $2.322781975 and working headroom is $2.122781975. The cumulative request count is 58, comprising 29 generations and 29 token counts. Provider billing has not been reconciled against an invoice. All planned 64-block model and SAM conditions completed. The optional 128 test stayed offline for experimental scope and unresolved opening geometry, not for budget.

## M-12 Agent V3 continuation

V3 kept the original cumulative ledger. The starting accounted amount was $0.677218025. The incremental ceiling was $0.75, with the unchanged $2.80 working and $3.00 authorized cumulative limits.

| V3 run | Count / generation | Input | Output | Reasoning subset | Est. generation | Conservatively accounted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Luna development, reused | 3 / 3 | 10,220 | 4,815 | 2,166 | $0.003684775 | $0.0054585025 |
| Luna + SAM | 3 / 3 | 11,230 | 4,829 | 2,156 | $0.003625170 | $0.0055318120 |
| Terra | 4 / 4 | 14,775 | 5,530 | 2,577 | $0.046115750 | $0.0710429500 |
| Terra + SAM | 3 / 3 | 11,128 | 3,456 | 667 | $0.029175350 | $0.0473938850 |
| V3 total | 13 / 13 | 47,353 | 18,630 | 7,566 | $0.082601045 | $0.1294271495 |

All V3 HTTP requests settled, with no SDK retries or failed calls. The rejected Terra correction was an offline edit validation outcome, and its associated API generation is included. The combined V1–V3 totals are $0.464929420 estimated generation and $0.8066451745 conservatively accounted. Remaining authorized headroom is $2.1933548255 and working headroom is $1.9933548255. The cumulative request count is 84, comprising 42 generations and 42 token counts. Billing still has no invoice reconciliation. No extra runs were needed after the paired Luna and Terra conditions.

## M-13 authorization and actual usage

On 2026-12-04 the user authorized an additional $3.00. The same persistent ledger recorded a $6.00 cumulative authorized ceiling and a $5.80 working ceiling. The campaign began at $0.8066451745 conservatively accounted, leaving $5.1933548255 authorized and $4.9933548255 working. The 42 existing reservation records remained unchanged. M-13 used an incremental $1.50 ceiling with phase allocations of $0.30 for primary Luna, $0.70 for supplemental models, $0.30 for optional functional validation, $0.15 for debugging and $0.05 for contingency.

| M-13 phase | Count / generation | Generation input | Cached subset | Output | Reasoning subset | Est. generation | Conservatively accounted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Luna primary including the first incomplete attempt | 28 / 28 | 98,818 | 6,700 | 50,562 | 28,410 | $0.03686065 | $0.0541341900 |
| House Low Density geometry retry | 3 / 3 | 9,936 | 1,675 | 6,330 | 3,906 | $0.00421415 | $0.0060017650 |
| Spandet Terra and Sol | 6 / 6 | 21,161 | 0 | 6,793 | 780 | $0.09224575 | $0.1458745750 |
| Total | 37 / 37 | 129,915 | 8,375 | 63,685 | 33,096 | $0.13332055 | $0.2060105300 |

One House Low Density generation returned an incomplete planning response at the 2,800-token output ceiling. That response accounted for $0.0027226925 and an estimated $0.00193755 of generation. The entire initial attempt, including its preceding successful perception, accounted for $0.00457116 and an estimated $0.003408225 of generation. The table includes both amounts in the primary phase. The explicit rerun used the same condition once. SDK retries and unresolved reservations were zero.

The V1–M-13 ledger now shows 158 HTTP requests, $0.59824997 estimated generation and $1.0126557045 conservatively accounted. Remaining headroom is $4.9873442955 authorized, $4.7873442955 working and $1.29398947 under the M-13 incremental ceiling. No scheduled primary condition was omitted for cost. Functional and 128-resolution checks stayed offline due to the geometry and study scope. Supplementary Terra and Sol were limited to Spandet and reused its completed Luna comparator. Rates and token-count provisions follow the existing ledger calculation, and invoice charges have not been reconciled.

## M-14 V4 campaign

The persistent ledger started M-14 at $1.0126557045 conservatively accounted and $0.5982499700 estimated generation. The cumulative authorization stayed at $6.00, the working ceiling stayed at $5.80, and the new V4 phase allocations shared a $1.00 incremental ceiling.

| Phase | Counts / generations | Input tokens | Output tokens | Est. generation | Conservatively accounted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Perception, includes one incomplete response | 2 / 2 | 2,114 | 5,817 | $0.003172600 | $0.0037805350 |
| Initial localization | 2 / 2 | 5,790 | 3,491 | $0.002469100 | $0.0035121350 |
| Editing | 4 / 4 | 9,117 | 6,386 | $0.004332325 | $0.0060191450 |
| Critics and targeted localization | 5 / 5 | 14,507 | 8,111 | $0.005868500 | $0.0084500625 |
| M-14 total | 13 / 13 | 31,528 | 23,805 | $0.015842525 | $0.0217618775 |

The incomplete Luna generation used 2,800 output tokens and accounted for $0.0018239925. There were no SDK retries or unresolved reservations. All actual calls used Luna, with 15,638 reasoning tokens included in output and zero cached input. The cumulative ledger has 184 HTTP requests and records $0.6140924950 of estimated generation and $1.0344175820 conservatively accounted. Remaining headroom is $4.9655824180 authorized, $4.7655824180 working and $0.9782381225 for V4. Charges are estimates rather than reconciled invoice amounts.

## M-15 V5 campaign

The original ledger started M-15 at $1.0344175820 conservatively accounted. The cumulative authorization and working ceiling stayed $6.00 and $5.80. V5 used a $0.75 incremental ceiling and all actual calls were Luna in the $0.25 paired phase.

| Condition | Iteration | Counts / generations | Input | Output | Conservatively accounted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Boxes | 1 | 4 / 4 | 8,408 | 3,743 | $0.0043705200 |
| Boxes | 2 | 2 / 2 | 3,809 | 1,474 | $0.0018580100 |
| Boxes | 3 | 2 / 2 | 3,157 | 1,224 | $0.0015412100 |
| MobileSAM | 1 | 4 / 4 | 8,663 | 3,072 | $0.0040715950 |
| MobileSAM | 2 | 2 / 2 | 3,811 | 960 | $0.0015758600 |
| MobileSAM | 3 | 2 / 2 | 3,159 | 2,517 | $0.0022529100 |
| M-15 total |  | 16 / 16 | 31,007 | 12,990 | $0.0156701050 |

Estimated generation was $0.0103696750, including 10,397 reasoning tokens as a subset of output. All requests completed and no reservations remained. The local SAM checkpoint publication failed after its requests had settled. Recovery and continuation used the already billed checkpoint, with the same ledger and no repeat of iteration 1.

The cumulative ledger contains 216 HTTP requests, $0.6244621700 estimated generation and $1.0500876870 conservatively accounted. Headroom is $4.9499123130 authorized, $4.7499123130 working and $0.7343298950 for M-15. Values are usage estimates, with no invoice reconciliation.

## M-16 Astra frozen V5

The actual starting ledger showed $1.050087687 accounted and zero open reservations. The cumulative limits stayed $6.00 authorized and $5.80 working. The $1.50 M-16 allowance comes from the existing authorization. Phase ceilings were $0.25 for shared perception, $0.55 for each condition and $0.15 contingency. The extra $0.05 in the perception phase preserved the historical successful 5,000-token output limit. A count-only reservation protects the first HTTP request. A measured pair reservation replaces it before Standard generation and includes the full configured output ceiling and a 10% margin. Returned usage and the count provision reconcile each reservation. [OpenAI Standard pricing](https://developers.openai.com/api/docs/pricing)

| Phase | Count / generation | Input | Cached subset | Output | Reasoning subset | Estimated generation | Accounted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared perception | 1 / 1 | 1,162 | 0 | 1,809 | 0 | $0.08397400 | $0.10515340 |
| Boxes, including partial round 3 | 7 / 7 | 14,287 | 0 | 1,985 | 395 | $0.22222800 | $0.40160780 |
| MobileSAM | 8 / 8 | 16,175 | 5,671 | 1,739 | 189 | $0.17682040 | $0.37242744 |
| Total | 16 / 16 | 31,624 | 5,671 | 5,533 | 584 | $0.48302240 | $0.87918864 |

All generation and count pairs settled, with zero retries or unresolved reservations. The cost calculation includes reported cache-write charges when applicable and reasoning as a subset of billed output. A pair was refused before its first HTTP request during round 3 of the boxes run. The completed view-planning pair for that partial round accounts for $0.04925140 in the table. The metadata checks returned the requested model ID and are separate from the count/generation ledger. Contingency spending was zero.

The persistent ledger now contains 248 count/generation HTTP requests, $1.107484570 estimated generation and $1.929276327 conservatively accounted. Remaining approved headroom is **$4.070723673**, conservative working headroom **$3.870723673**, and remaining M-16 headroom **$0.62081136** across its allocations. Provider invoice amounts were not reconciled. Detailed outcomes are in [the M-16 report](M16_ASTRA_V5_EXPERIMENT.md).

## M-17 shared Luna material registry

The existing ledger started at $1.929276327 accounted with no unresolved reservations. The cumulative $6.00 authorization and $5.80 working ceiling remained in force, and M-17 had a $0.25 phase ceiling within those limits. One Standard Luna Structured Outputs generation at medium reasoning used 1,401 input tokens, 493 output tokens including 219 reasoning tokens, and zero cached input tokens. One token-count request preceded it. The registry was recovered from the same settled decision after local verification mapped the ontology-category aliases by role. Seed-only, Boxes and CPU MobileSAM ran offline. [Luna model pricing](https://developers.openai.com/api/docs/models/gpt-6-luna)

The generation estimate was $0.00042155 and the conservatively accounted increment was **$0.0006563425**. The ledger now contains 250 count/generation requests, $1.10790612 estimated generation, and $1.9299326695 conservatively accounted. Authorized and working headroom are $4.0700673305 and **$3.8700673305**, respectively. The M-17 phase has $0.2493436575 remaining. All reservations are settled. [M-17 experiment](AGENT_V6_EXPERIMENT.md)

## M-18 shared Luna roof harmonization

The persistent ledger started M-18 at $1.9299326695 accounted. The $5.80 working and $6.00 authorized limits remained in force. M-18 used a $0.10 phase cap. One Standard Luna generation at medium reasoning and one token count provided the shared decision. The response used 1,736 input and 532 output tokens, including 411 reasoning tokens, with zero cached input. There were zero retries and no further paid calls during the offline ablations. [Luna model pricing](https://developers.openai.com/api/docs/models/gpt-6-luna)

The generation estimate was $0.000482925. The conservatively accounted increment was **$0.0007699175**, leaving $0.0992300825 in M-18. The ledger now contains 252 count and generation requests, $1.108389045 estimated generation and $1.930702587 conservatively accounted. Remaining authorized and working headroom are $4.069297413 and **$3.869297413** respectively. All reservations are settled. [M-18 experiment](AGENT_V6_1_EXPERIMENT.md)

## M-19 shared Luna palette selection

M-19 used an internal $0.05 phase ceiling within the existing $5.80 working and $6.00 authorized cumulative caps. The ledger started at $1.930702587 accounted. One Standard Luna generation at medium reasoning used 4,609 input tokens and 1,065 output tokens, including 373 reasoning tokens. One token-count request preceded it. There were zero retries and no paid usage in either deterministic comparator. [Luna model pricing](https://developers.openai.com/api/docs/models/gpt-6-luna)

Generation cost was estimated at $0.00110855 and the conservative phase increment was **$0.0018531425**. The ledger now contains 254 count and generation requests, $1.109497595 estimated generation and $1.9325557295 conservatively accounted. Remaining authorized and working headroom are $4.0674442705 and **$3.8674442705**, respectively. M-19 phase headroom is $0.0481468575 with zero outstanding reservations. [M-19 experiment](AGENT_V6_2_EXPERIMENT.md)

## M-21 R128 Boxes

The original cumulative ledger started M-21 at $1.9325557295 accounted with no outstanding reservations. A Luna-only phase cap of $0.20 bounded new R128 Boxes requests. The first localization hit its 2,600-output-token limit. The ledger settled that attempt, including the incomplete generation. One bounded restart at 5,600 output tokens completed the Boxes trajectory. The original 14,000 input-token limit was retained. V6, V6.1, V6.2 material selection and deployment added no requests.

The phase recorded 28 HTTP calls, comprising 14 token counts and 14 Luna generations. Of the generations, 13 completed and one was incomplete. They consumed 24,362 input and 13,250 output tokens, of which 11,259 were reasoning tokens. Estimated generation cost was $0.0096692 and conservative phase cost was **$0.0139858950**. The cumulative ledger is now at **$1.9465416245**. Authorized headroom is $4.0534583755, working headroom is $3.8534583755, and zero reservations remain outstanding. The $6.00 cumulative authorization and $5.80 working ceiling remain in effect. [M-21 study](M21_HIGH_RESOLUTION_EVALUATION.md)

## M-22 Luna generalization benchmark

M-22 accounted $0.1629049400 across 211 HTTP requests with 317,792 generation input and 134,173 output tokens. Estimated generation cost was $0.1064615250. Cumulative accounting is $2.1094465645, leaving $3.6905534355 under the working cap and $3.8905534355 under the authorized cap. Outstanding reservations: 0.

[Budget snapshot and count-only reconciliation](m22/budget_after.json) · [Experiment](M22_GENERALIZATION_EXPERIMENT.md)

## M-22.1 failed condition recovery

Six Luna generations and six token counts brought estimated generation cost to $0.012402175 and incremental conservative accounting to **$0.02108568**. Cumulative accounted spending is **$2.1305322445**. Working headroom is $3.6694677555, authorized headroom is $3.8694677555, and all reservations are settled. [Recovery ledger entries](m22-1/api_usage.jsonl) · [Recovery report](M22_1_FAILED_CONDITION_RECOVERY.md)
