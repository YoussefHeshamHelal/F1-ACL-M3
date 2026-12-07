# Language-model comparison: run2

Grounded answers (45 QA items with rows, 6 insufficient-context probes):

| model | style | called | api_failures | correctness | fact_recall | faithfulness | refusal | refusal_without_invention | non_answers | errors_misread | errors_hallucination | mean_latency_s | mean_input_tokens | mean_output_tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| openai/gpt-oss-120b | zero | 51 | 0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0 | 0 | 0 | 0.752 | 702.353 | 100.804 |
| openai/gpt-oss-120b | few | 51 | 0 | 0.977 | 0.989 | 1.0 | 1.0 | 1.0 | 0 | 1 | 0 | 0.778 | 1698.353 | 110.549 |
| openai/gpt-oss-120b | few_chat | 51 | 0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0 | 0 | 0 | 0.877 | 1688.353 | 96.882 |
| openai/gpt-oss-20b | zero | 51 | 0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0 | 0 | 0 | 0.6 | 702.353 | 108.176 |
| openai/gpt-oss-20b | few | 51 | 0 | 0.295 | 0.295 | 1.0 | 0.143 | 0.143 | 36 | 1 | 0 | 0.545 | 1698.353 | 80.333 |
| openai/gpt-oss-20b | few_chat | 51 | 0 | 1.0 | 1.0 | 0.961 | 1.0 | 1.0 | 0 | 0 | 2 | 0.693 | 1688.353 | 89.137 |
| qwen/qwen3.8-27b | zero | 51 | 0 | 0.932 | 0.956 | 0.961 | 1.0 | 1.0 | 0 | 1 | 2 | 0.878 | 696.137 | 66.647 |
| qwen/qwen3.8-27b | few | 51 | 0 | 0.955 | 0.979 | 0.98 | 1.0 | 1.0 | 0 | 2 | 1 | 0.663 | 1799.137 | 67.922 |
| qwen/qwen3.8-27b | few_chat | 51 | 0 | 0.955 | 0.979 | 0.98 | 1.0 | 1.0 | 0 | 2 | 1 | 0.785 | 1792.137 | 62.725 |
| allam-2-7b | zero | 51 | 0 | 0.705 | 0.783 | 0.725 | 0.857 | 0.571 | 0 | 5 | 14 | 0.452 | 772.745 | 93.471 |
| allam-2-7b | few | 51 | 0 | 0.341 | 0.428 | 0.235 | 0.429 | 0.143 | 0 | 6 | 39 | 0.485 | 2061.745 | 101.373 |
| allam-2-7b | few_chat | 51 | 0 | 0.205 | 0.256 | 0.157 | 0.714 | 0.0 | 0 | 3 | 43 | 0.706 | 2024.745 | 96.647 |

Podium explanations:

| model | prompt | called | api_failures | fidelity_precision | top3_named | direction_agreement | faithfulness | causal_preflag_rate | mean_latency_s | mean_input_tokens | mean_output_tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|
| openai/gpt-oss-120b | v1 | 8 | 0 | 0.955 | 0.833 | 1.0 | 0.875 | 0.0 | 1.661 | 2262.625 | 545.875 |
| openai/gpt-oss-120b | v2 | 8 | 0 | 0.903 | 0.958 | 1.0 | 0.875 | 0.0 | 1.945 | 2283.625 | 601.375 |
| openai/gpt-oss-20b | v1 | 8 | 0 | 0.941 | 0.75 | 1.0 | 0.875 | 0.0 | 0.789 | 2262.625 | 249.25 |
| openai/gpt-oss-20b | v2 | 8 | 0 | 0.926 | 0.917 | 1.0 | 0.875 | 0.0 | 1.181 | 2283.625 | 467.875 |
| qwen/qwen3.8-27b | v1 | 8 | 0 | 0.881 | 0.667 | 1.0 | 0.875 | 0.0 | 0.962 | 2577.5 | 197.75 |
| qwen/qwen3.8-27b | v2 | 8 | 0 | 0.948 | 1.0 | 1.0 | 1.0 | 0.0 | 1.387 | 2598.5 | 199.875 |
| allam-2-7b | v1 | 8 | 0 | 0.95 | 0.167 | 1.0 | 0.375 | 0.0 | 0.826 | 2970.375 | 465.0 |
| allam-2-7b | v2 | 8 | 0 | 0.688 | 0.25 |  | 0.25 | 0.0 | 0.917 | 2992.375 | 461.0 |

Refused before any model is called (same for every model): out of scope 5/5, empty results answered with the no-data message 3/3.
