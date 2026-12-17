# Measurement files

[rollouts.json.gz](robocasa/rollouts.json.gz) is a gzip-compressed JSON array with one record per RoboCasa start and schedule. It retains the numerical fields needed for Table 1 and omits images, commands and worker traces.

| Field | Meaning |
| --- | --- |
| `task`, `episode` | Paired start ID. Episode numbers run from 0 through 49 within a task. |
| `mode` | Schedule key in [the selected plans](../../report/final/figure/data/robocasa_joint_plans.json). Each integer is a bit mask of retained calls, starting with the least significant bit. |
| `fingerprint`, `seed`, `reset_attempt` | Shared initial state and reset metadata for checking the match across modes. |
| `latency` | Seconds per decision. Pool the lists across starts within a schedule before computing its median. |
| `first_winner` | Index of the selected action at the first decision. Equal indices can represent different trajectories if action generation changes. |
| `gap_mm` | Mean first-chunk gripper distance from the full schedule in millimeters. |
| `success` | Boolean simulator outcome at the end of the rollout. |

Run [verify.py](../../analysis/verify.py) from the [quick start](../../../README.md#reproduce-the-results). It checks 10 tasks × 50 starts × 8 schedules. Stage budgets come from the plan masks. Each retained call runs once per proposal, with four proposals.

The [RoboCasa calibration cache](robocasa/calibration.json.gz) and [single-stage selection](robocasa/selection.json) support regression tests. The [ALOHA file](aloha-replay.json.gz) contains paired replay records. The [figure data](../../report/final/figure/data/) also include the numerical diagnostics and intervention summaries.

The panel supports matched outcome and first-decision analyses. Recomputing later rank changes or rerunning the intervention requires the original decision traces or a new simulator run.
