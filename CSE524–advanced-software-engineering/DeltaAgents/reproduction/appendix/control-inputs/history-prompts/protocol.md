# Training-free history prompting for mutant selection

Frozen before scoring the new prompts. The unit is a commit. A discovery is a confirmed relevant mutant in a ranked prefix. The experiment measures prioritization, not new native test executions, faults detected, or online learning.

## Questions and decision rule

1. Does explicitly reasoning about **reachability, infection and propagation** (RIP) change early recall at identical input evidence? Compare two code-only conditions and two conditions with the same parent evidence.
2. Does information from earlier commits add value beyond the current parent's executions? Compare RIP + parent with two additional forms of history. One provides up to three original short feedback summaries. The other retrieves compact counts from previously exercised similar sites. In both arms the past outcomes come from the same frozen Qwen policy, including when Sol reads the evidence. A prior test that never ran supplies no negative label.
3. Can the LLM be used only on a shortlist? Start with the parent kill-count ranking, breaking ties by change-line distance and ID. Send the first min(N, max(10, ceil(0.30N))) candidates to the model. Rerank that set, then append the untouched remainder in its original parent order. This is a real separate inference run. Record both the attainable recall in the pool and the final recall.

Use the latest eight commits by date in each of GNU Coreutils, Commons CSV and Commons CLI. The earlier four per project form development (12). The later four per project form final comparison (12). Include every candidate and every selected commit, including commits with zero confirmed positives. Earlier commits outside these 24 supply past observations. These are retrospective benchmark splits, already used by other experiments in this project. They are not a previously unseen external sample.

## Frozen comparisons

- Development uses Qwen3-8B on all candidates in six conditions: code, RIP + code, parent, RIP + parent, RIP + parent + prior prose, RIP + parent + retrieved observations.
- Choose one of the two cross-commit history representations by development **macro average Recall@1…20**: for each positive-bearing commit, average its recall at every integer K from 1 to 20, then average across such commits. Break exact ties by lower measured input tokens, then by condition name. Keep RIP + parent as a fixed control even if both history variants underperform. The choice only determines which history variant advances.
- On the final 12, Qwen runs code, RIP + code, RIP + parent and the selected history condition on all candidates. Qwen and GPT-6.2 Sol (Low) both rerun code, RIP + parent and the chosen history on the shortlist. Sol also runs the matched full code-only control.
- Report analytic random expectation, distance, parent kills and the published chronological MuDelta-style static ensemble on the exact comparison subset. Report pooled R@5, R@10 and R@20, macro average Recall@1…20, per-commit outcomes, tokens, calls and execution timing. Compare full and shortlisted direct code, and shortlisted code/parent/history separately. Report models separately since their input accounting and execution hardware differ.
- A cost-saving deployment candidate must use at least 25% fewer measured input tokens than that model's full direct control, and exceed both that control and the LLM-free parent order on final macro average Recall@1…20. Describe a favorable point estimate as exploratory. Do not tune again on this final split. Show wins, ties, losses and commits without positives; reserve statistical generalization for a larger independent sample.

## Inputs and accounting

All conditions share original paired source windows, local structural evidence, patch, ordering and anonymous candidate positions for each packet within a scope. Repeated patch text is sent once per file per packet. Parent evidence contains counts and examples of tests on the parent revision. Source text and summaries are data, not instructions. The current revision's relevance labels and test outcomes are confined to scoring. Full and shortlisted scopes repack the actual candidates in a deterministic hash order. Within a scope all grade ties use the same distance/ID rule, with no diversity postprocessor. Both models return one digit (0–4) per candidate. No model is trained.

Qwen uses the frozen Qwen3-8B revision, deterministic decoding, a shared queue on physical H200 GPU 0 and 1, and the same vLLM configuration across conditions. Sol uses an authenticated low-effort Codex session for each packet. Costs cover new inference calls. The historical tests, frozen summaries and caches are available before inference and their acquisition costs are excluded. Report Qwen parallel batch wall time at campaign level and Sol request timing as such; amortized shares of mixed GPU batches are not isolated latency measurements.

The RIP terminology follows the software testing literature. MuDelta is a related supervised approach. We reuse this project's published partial static-feature ensemble and chronological scores. The authors' supplement is cached in third_party/mudelta-supplement at commit 617c0c5af3426b0402415e79cd49dff3586e70c5. [RIP conditions](https://discovery.ucl.ac.uk/id/eprint/1401264/1/YuePhDFinal2013.pdf) · [MuDelta paper](https://mpapad.github.io/publications/pdfs/ICSE2021.pdf)

## Secondary diagnostic added after development selection

At 06:08 UTC on 2026-12-01, after the two development history representations tied and before inspecting the new final scores, we specified one no-additional-call comparison. Keep the full code-only model grades fixed and order equally graded candidates by parent kill count, then distance and ID. This isolates a deterministic use of the existing parent evidence. It has the same LLM token cost as the full code-only ranking. This diagnostic does not select a prompt or change the primary deployment criterion.

## Matched full-candidate Sol extension

After Qwen finished but before inspecting any new Sol scores, we registered the remaining three full-candidate Sol controls on the same final 12 commits. The parent shortlist retained only 9 of 20 positives. A full-pool comparison on both models separates filtering losses from the effect of the prompt. Sol therefore also receives full RIP + code, RIP + parent and the locked full retrieved-history prompt, identical to Qwen's final conditions. The initial 247 Sol requests are retained, with 372 further requests and no new settings or commit selection. The deployment criterion and development selection remain those specified above; the added Sol comparison is reported as a follow-up.
