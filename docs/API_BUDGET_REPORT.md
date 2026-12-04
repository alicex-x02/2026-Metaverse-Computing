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
