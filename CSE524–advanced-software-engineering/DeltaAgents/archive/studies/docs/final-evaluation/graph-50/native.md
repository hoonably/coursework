# Native selection, test execution and feedback

Coreutils 18 · Commons CSV 16 · Commons CLI 16. Recall uses all 76 confirmed relevant mutants. The native columns count detections reproduced by the selected tests. All 50 commits contribute to each row.

| Model | Context | R@5 | R@10 | R@20 | R@50 | Witnessed / selected positives | Returned / scheduled pairs | Wrong reuse / known skipped | Input / output tokens | Stage time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-8B | Local | 11.8% | 17.1% | 27.6% | 59.2% | 18/21 | 31,837/32,710 | 329/93,226 | 6,152,850 / 115,853 | 31.7 min |
| Qwen3-8B | Local + compiler path | 13.2% | 17.1% | 30.3% | 59.2% | 20/23 | 31,950/32,710 | 343/93,648 | 6,888,332 / 115,509 | 32.5 min |
| GPT-6.2 Sol (Low) | Local | 17.1% | 23.7% | 32.9% | 59.2% | 25/25 | 31,619/32,710 | 224/94,207 | 18,601,232 / 226,625 | 91.1 min |
| GPT-6.2 Sol (Low) | Local + compiler path | 14.5% | 26.3% | 34.2% | 67.1% | 26/26 | 31,557/32,710 | 142/94,600 | 19,372,945 / 227,379 | 103.3 min |

Each arm chooses its own mutants, reruns its own tests and builds its own subsequent history. Differences therefore measure the complete policy. Stage time is the sum across commits and excludes model startup and graph compilation. See the protocol for the comparison and reproduction commands.

[Protocol](native-protocol.md) · [Detailed results](native-results.json) · [Signed decisions and native observations](native-receipts.json.gz)
