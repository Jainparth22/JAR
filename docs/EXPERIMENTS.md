# Experiments, results and conclusions

## Question

Can we estimate which employees are likely to leave, does deep learning help over simple models, and what does Job Embeddedness Theory (JET) add to reading the result?

## Data

- `data/data.csv`: 1,970 rows, 35 columns, target `Attrition` (Yes / No).
- **The first 1,470 rows are used.** Their size and attrition rate (237 of 1,470, 16.1%) match the public IBM HR Analytics table, which describes **fictional** employees. We have not compared the files line by line.
- The other 500 rows are of unrecorded origin. They are examined in E5 and otherwise left out.
- Four columns are dropped: `EmployeeNumber` (an id), `EmployeeCount`, `Over18`, `StandardHours` (constant).

## Protocol

Fixed before the runs:

1. 20% of rows (294, of which 47 left) are set aside and used once, in E7.
2. All comparisons use 5-fold cross-validation repeated 3 times on the other 1,176 rows (15 fits per model).
3. Scaling, encoding, early stopping and autoencoder training never see the rows being scored.
4. The main score is ROC AUC. Because only 16% leave, recall, precision and average precision are reported too. Accuracy alone is misleading: predicting "stays" for everyone scores 83.8%.

Numbers are mean ± standard deviation over the 15 folds. Full output: [`results/results.json`](../results/results.json).

## E1. Which model is best?

| Model | ROC AUC | Average precision | Recall | Precision | Accuracy |
|---|---|---|---|---|---|
| Always "stays" | 0.500 | 0.162 | 0.000 | 0.000 | 0.838 |
| Logistic regression | 0.837 ± 0.031 | 0.649 | 0.423 | 0.804 | 0.889 |
| Random forest | 0.805 ± 0.037 | 0.561 | 0.195 | 0.846 | 0.863 |
| Gradient boosting | 0.804 ± 0.028 | 0.576 | 0.260 | 0.764 | 0.867 |
| Neural network (MLP) | 0.820 ± 0.026 | 0.622 | 0.363 | 0.784 | 0.879 |
| Autoencoder + logistic regression | 0.754 ± 0.026 | 0.452 | 0.146 | 0.656 | 0.849 |
| Feature attention network | 0.843 ± 0.027 | 0.659 | 0.393 | 0.773 | 0.882 |

![Model comparison](../results/e1_models.png)

Fold by fold against logistic regression:

| Model | Mean AUC difference | Folds won (of 15) |
|---|---|---|
| Feature attention network | +0.007 ± 0.013 | 9 |
| Neural network (MLP) | -0.016 ± 0.017 | 1 |
| Random forest | -0.032 ± 0.022 | 0 |
| Gradient boosting | -0.033 ± 0.013 | 0 |
| Autoencoder + logistic regression | -0.083 ± 0.027 | 0 |

**Reading:** the attention network and logistic regression are tied; the gain is half the spread between folds. Compressing the inputs with an autoencoder loses information that matters for the target, because it is trained to rebuild the inputs, not to predict leaving. Tree and network settings were fixed by hand and not searched, so tuning could narrow those gaps.

## E2. Handling the imbalance

Logistic regression:

| Setting | ROC AUC | Recall | Precision | Accuracy |
|---|---|---|---|---|
| No weighting, threshold 0.5 | 0.837 | 0.423 | 0.804 | 0.889 |
| Balanced class weights, threshold 0.5 | 0.827 | 0.733 | 0.374 | 0.755 |
| No weighting, threshold 0.37 (best F1) | 0.838 | 0.579 | 0.663 | 0.884 |

**Reading:** class weights and a lower threshold both trade precision for recall; neither improves the ranking of people (AUC). Choosing the threshold keeps probabilities meaningful, which class weights do not. The 0.37 row is optimistic because the threshold was chosen on the same predictions; E7 is the fair check.

## E3. What do protected attributes add?

Removing age, gender and marital status changes ROC AUC from 0.837 to 0.832 (difference -0.005 ± 0.009; better in 6 of 15 folds anyway).

**Reading:** they add very little, so the final model leaves them out. Other columns can still correlate with them, so this alone does not make a model fair.

## E4. Job Embeddedness groups

Columns were assigned to Links, Fit and Sacrifice by our own judgement (see `jar/data.py`). This is a proxy mapping, not a validated embeddedness questionnaire.

| Columns used | ROC AUC |
|---|---|
| All | 0.837 |
| All except Sacrifice | 0.829 |
| All except Links | 0.817 |
| All except Fit | 0.788 |
| Only Fit | 0.742 |
| Only Links | 0.690 |
| Only Sacrifice | 0.682 |
| Only the columns in no group (overtime, travel, age and others) | 0.743 |

![Embeddedness groups](../results/e4_embeddedness.png)

**Reading:** the Fit columns carry the most information that nothing else replaces. But Fit also has the most columns, including job role, so group sizes are not equal. No group comes close to all columns together, and strong signals such as overtime sit outside all three. The data supports "embeddedness-like columns matter", not a test of the theory.

## E5. The 500 rows of unknown origin

| Training rows | Scored on | ROC AUC |
|---|---|---|
| Base | Base | 0.837 |
| Base + 500 extra | Base | 0.827 |
| Base | The 500 extra | **0.480** |

**Reading:** a model that works on the base rows is no better than a coin flip on the extra rows, and adding them to training makes it slightly worse. Their columns do not relate to leaving in the same way. One `MonthlyIncome` value appears 58 times among them. They look unreliable and are left out. This also means earlier results on all 1,970 rows were pulled down by them.

## E6. Is there enough data?

| Training rows | 94 | 235 | 470 | 706 | 941 |
|---|---|---|---|---|---|
| ROC AUC | 0.721 | 0.781 | 0.820 | 0.830 | 0.837 |

![Learning curve](../results/e6_learning_curve.png)

**Reading:** gains are small beyond about 700 rows. Better information about people would help more than more rows of the same columns.

## E7. Final model on the held-out rows

Model: logistic regression without age, gender and marital status. Chosen because it ties for best, is the simplest, gives usable probabilities and can be explained. Threshold 0.39, chosen on development rows.

| | Value |
|---|---|
| ROC AUC | **0.801** (95% bootstrap interval 0.719 to 0.872) |
| Average precision | 0.591 (a random ranking gives about 0.16) |
| Recall | 0.447 (21 of 47 leavers found) |
| Precision | 0.636 (21 of 33 flagged did leave) |
| Accuracy | 0.871 (always "stays": 0.840) |

![ROC and precision-recall](../results/e7_test_curves.png)

By gender, recall was 0.50 (16 female leavers) and 0.42 (31 male leavers). These groups are far too small to conclude anything about fairness.

![Strongest weights](../results/final_weights.png)

Overtime, frequent travel, some job roles and years since promotion raise the estimate; more working years, stock options and higher satisfaction lower it. These are associations in fictional data, not causes.

## What happened to the earlier version

The earlier notebooks reported higher figures and a reinforcement learning "retention agent". Checking them showed:

- The agent's inputs were random numbers, never employees, and its reward favoured the same action whatever the input. Its rising reward was the exploration rate falling.
- Classifier scores matched or fell below the always-"stays" score.
- The saved "best model" took 10 random numbers as part of its input.
- Training accuracy was reported as validation accuracy.
- In one notebook every target label became missing.

**The reinforcement learning part was removed, not repaired.** To learn a retention policy one needs records of what was done for people and what happened afterwards (or a justified simulator). This table has neither, so no algorithm can learn from it which action helps.

## Conclusions

1. Attrition in this data can be ranked reasonably well (AUC about 0.80 on unseen rows), but at a practical threshold fewer than half of leavers are found.
2. **Deep learning did not give a meaningful advantage.** On about 1,200 rows of tabular data, logistic regression ties with the best network and is easier to explain.
3. Representation learning with an autoencoder made results clearly worse.
4. Leaving out age, gender and marital status costs almost nothing.
5. Fit-related columns matter most among the three embeddedness groups, with the caveats in E4.
6. Data quality mattered more than model choice: 500 unreliable rows were easy to miss and carried no signal.

## Limits

- Fictional data from one table; nothing here is evidence about real workplaces.
- A single moment in time: it cannot say when someone will leave.
- The held-out set has 47 leavers, hence the wide interval.
- Plain models had been tried on these rows while the old code was being checked, before the held-out split was fixed.
- No hyperparameter search for trees or networks.

## Next steps (not done)

Survey data that measures embeddedness directly; records over time for survival analysis; records of retention actions with outcomes, or a randomised trial, before any policy learning; a proper fairness study with enough people per group.

## Reproduce

```bash
python -m jar.experiments            # all experiments, needs TensorFlow, 30 to 40 minutes on a laptop CPU
python -m jar.experiments --no-deep  # scikit-learn only, under a few minutes
```

Reported with Python 3.12.16, scikit-learn 1.9.1, TensorFlow 2.21.0, seed 42. Neural results can differ slightly between machines.
