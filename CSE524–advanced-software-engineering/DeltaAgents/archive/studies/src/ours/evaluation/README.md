# Evaluation

`mudelta.py` runs the shared chronological split, static XGBoost training, Random ranking and fault-revelation simulation. The augmentation module uses the same evaluator on its augmented features so the methods share labels, selection budgets and test pools.

The combined report shows precision and recall at a common ranking budget along with median fault-revelation APFD. XGBoost classifier metrics at threshold 0.1 are recorded separately. `smoke.py` exercises metric calculation on a synthetic fixture.
