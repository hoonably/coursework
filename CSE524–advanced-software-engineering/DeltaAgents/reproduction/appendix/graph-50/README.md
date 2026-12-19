# Appendix C · Graph context for mutant selection

Both models rank the same 4,007 candidates from 50 commits. Their baseline receives the local code and parent test observations. The comparison adds the compiler path to that same input. Table 4 reports mean Recall@1–20 over the 18 commits with confirmed relevant mutants.

- [Path extraction](../graph-context/slices.py) searches at most **12 edges** and returns at most one complete ordered path per revision. Of 4,007 candidates, 2,273 have a path on either revision. A missing path has an explicit status.
- [Model input construction](../graph-context/model_jobs.py) binds the compiler evidence to the frozen candidate cards. [Scoring](../graph-context/model_results.py) checks receipts and regenerates the paired ranking metrics.
- [Protocol](model-protocol.md) · [Coverage and worked example](coverage.md) · [Results](model-results.md)

Run `bash reproduction/run.sh appendix` from the repository root. The main test-filtering experiment fixes mutants by parent kill count and consumes no compiler paths.
