# GitHub Pull Request Outcomes Classification

Predicting whether a GitHub pull request (PR) is **merged within 30 days**, using only information available when the PR is opened. Humans and bots are modelled separately.

Project for the module *Big Data: Achieving Scale* (BSc (Hons) in Computing, Dublin Business School).

## Data

- **Source:** [GitHub Archive](https://www.gharchive.org/), queried with Google BigQuery.
- **Sample:** 2 million PRs opened between 15 July and 1 August 2025, outcomes observed for 30 days.
- **Humans vs bots:** the account type reported by GitHub misses much automation, so automated test repositories labelled as users were moved to the bots dataset (1,085,451 human and 914,549 bot PRs).
- **Target:** `is_merged` (a PR still open after 30 days counts as not merged). Merged share: 45% (humans), 31% (bots).

## Approach

1. **Preparation (PySpark):** feature engineering, grouping of high-cardinality categories (language, branch, title prefix), one-hot encoding and scaling for the linear model.
2. **Split:** 80/10/10 train/validation/test, keeping each repository in one split to avoid leakage.
3. **Models:** logistic regression, decision tree, random forest and XGBoost, tuned on the validation set with PR AUC; decision threshold tuned on validation; test set used once.
4. **Feature selection:** top 10, 13, 15 and 18 features by random forest importance compared with the full set.

## Results (test set)

| Model | PR AUC, Bots | PR AUC, Humans |
|---|---|---|
| share merged | 0.305 | 0.453 |
| Logistic regression | 0.459 | 0.507 |
| Decision tree | 0.425 | 0.457 |
| Random forest | 0.514 | 0.537 |
| XGBoost | 0.519 | 0.538 |

XGBoost ROC AUC: 0.756 (bots) and 0.608 (humans). Tree ensembles perform best and are practically tied; bot PRs are much easier to predict than human ones.

## Repository structure

```
src/         data preparation and model notebooks (logistic regression, random forest, XGBoost)
data/        generated datasets 
models/      saved models 
report/      LaTeX report and appendices
```
