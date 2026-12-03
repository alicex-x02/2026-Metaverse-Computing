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
