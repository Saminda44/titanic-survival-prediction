# Titanic Survival Prediction

Binary classification on the [Kaggle Titanic dataset](https://www.kaggle.com/competitions/titanic): predict which passengers survived. The well-known dataset is used deliberately. The point of this notebook is **evaluation discipline**, not the dataset.

**Open [`titanic.ipynb`](titanic.ipynb) to see the full analysis with all outputs and charts.**

## What it shows

- **No data leakage.** The data is split 80/20 (stratified) **before** any imputer, scaler or encoder is fitted. All preprocessing lives inside a scikit-learn `Pipeline`, so each cross-validation fold is preprocessed using only its own training rows.
- **A baseline first.** Every model is compared with a majority-class `DummyClassifier`.
- **Honest validation.** Model selection uses 5-fold stratified cross-validation on the training split. The 20% test split is used only for final reporting.
- **Uncertainty, not just point scores.** Test metrics come with 95% bootstrap confidence intervals (1,000 resamples).
- **Beyond accuracy.** Includes calibration curves, a threshold sweep for precision, recall and F1, permutation importance, model coefficients, and error analysis by class and sex.

## Results (held-out test set, 179 passengers)

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Majority baseline | 0.615 | 0.000 | 0.500 |
| **Logistic Regression** (chosen) | **0.832** [0.771, 0.883] | **0.776** [0.689, 0.844] | **0.866** [0.800, 0.921] |
| Gradient Boosting | 0.827 [0.771, 0.877] | 0.760 [0.673, 0.832] | 0.842 [0.773, 0.907] |
| Random Forest (tuned) | 0.804 [0.743, 0.860] | 0.733 [0.639, 0.809] | 0.848 [0.774, 0.912] |

Brackets are 95% bootstrap confidence intervals. The intervals overlap heavily, so the three models are statistically close. Logistic regression was chosen because it scores best and is the easiest to interpret. Tuning the random forest raised its cross-validation accuracy from 0.817 to 0.839 but its test accuracy only from 0.799 to 0.804. That's a reminder that cross-validation gains don't fully carry over to new data.

## Features

Engineered row by row (stateless, so no leakage risk): passenger **title** taken from the name, **family size**, **travelling alone**, **has cabin**, and **log fare**. These are combined with age, sex, class, port of embarkation, siblings/spouses and parents/children aboard.

## Run it

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook titanic.ipynb
```

The notebook retrains the final model on all 891 training passengers and writes `submission.csv` for the 418 passengers in `test.csv`.

## Files

| File | Description |
|---|---|
| `titanic.ipynb` | Full analysis, with outputs |
| `train.csv`, `test.csv` | Kaggle competition data |
| `submission.csv` | Predictions for `test.csv` |
| `gender_submission.csv` | Kaggle's sample submission |
