# Supplementary analyses

The labels below match the earlier report appendix. The final report is a standalone PDF.

| Appendix | Material | How to reproduce |
| --- | --- | --- |
| A · Test grades | [Presentation plot](test_grade_distribution.pdf) and [figure generator](test_scheduling.py) for the 20-commit file-level grades. | `python reproduction/appendix/test_scheduling.py` |
| B · Experimental protocol | [Protocol](experiment_protocol.tex) for the main test-scheduling experiment. | `bash reproduction/run.sh fixed` |
| C · Graph context for mutant selection | [Protocol and outcomes](graph-50/README.md), [path extraction](graph-context/slices.py), [model inputs](graph-context/model_jobs.py), [scoring](graph-context/model_results.py). The original comparison's reused inputs and receipts are in [control-inputs](control-inputs). | `bash reproduction/run.sh appendix` |
| D · Skipped test outcomes | [Matrix completion protocol, predictions and scores](kill-matrix-completion/README.md) | `bash reproduction/run.sh appendix` |
| E · All ranking controls | [Complete equal-budget comparison](all_controls.tex) | `bash reproduction/run.sh fixed` |

Appendix C searches up to **12 edges** between a changed line and a mutant and supplies at most one complete path per revision. At least one revision produced a path for 2,273 of 4,007 candidates (56.7%). Every candidate remained in the comparison. This experiment ranks mutants. The main experiment holds the mutant pool fixed and ranks tests.
