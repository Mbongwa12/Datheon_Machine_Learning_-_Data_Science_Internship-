# Customer Churn Prediction with Ensemble Models

Predicting telecom subscriber churn with Random Forest and XGBoost, on the IBM
Telco Customer Churn dataset (7,043 customers, 20 predictors).

**Requirement:** test ROC-AUC above 0.80.
**Achieved:** 0.8408 (XGBoost) and 0.8401 (Random Forest).

---

## Contents

| File | What it is |
|---|---|
| `Telco_Churn_Ensemble.ipynb` | The analysis. Already executed — every chart and table is embedded, so it can be read without running anything. |
| `Telco-Customer-Churn.csv` | The dataset (7,043 rows). Keep it beside the notebook. |
| `requirements.txt` | Python packages needed to re-run the notebook. |
| `README.md` | This file. |

---

## How to run it

```bash
pip install -r requirements.txt
jupyter notebook Telco_Churn_Ensemble.ipynb
```

Then **Kernel → Restart & Run All**. Full runtime is roughly 2–4 minutes; the
permutation-importance cell at the end is the slow one.

The notebook looks for `Telco-Customer-Churn.csv` in its own folder first. If the
file is missing it downloads a copy from IBM's public GitHub repo, so it will
also run on a clean machine with an internet connection. Keeping the CSV next to
the notebook means it never needs the network.

---

## What the notebook does

1. **Load** the dataset and inventory the columns.
2. **Repair `TotalCharges`.** It arrives as text because 11 rows hold a blank
   string. All 11 belong to customers with `tenure = 0` — signed up but not yet
   billed — so their true lifetime spend is 0, not "unknown". They are filled
   with `0.0` rather than imputed or dropped.
3. **Encode the target.** `Churn` → 1 = left, 0 = stayed. The split is 73.5% /
   26.5%, which is why accuracy is a misleading score here and ROC-AUC is used.
4. **Split** 80/20, stratified, *before* any encoding or resampling is fitted.
5. **One-hot encode** the 15 categorical features in a `ColumnTransformer`
   (`drop="first"`, `handle_unknown="ignore"`). 19 raw columns become 31 model
   features. Numeric columns pass through unscaled — tree ensembles don't care.
6. **Handle the imbalance two ways** and let cross-validation decide:
   - SMOTE oversampling
   - class weighting (`class_weight="balanced"` for RF, `scale_pos_weight` for XGBoost)
7. **Compare four configurations** with 5-fold stratified cross-validation.
8. **Evaluate on the held-out test set**: ROC curves, confusion matrices,
   threshold tuning, feature importances.

### The one design decision worth defending

Every resampling and encoding step lives **inside** an `imblearn.Pipeline`, so
SMOTE is fitted on each training fold only. Running SMOTE over the whole dataset
before splitting is the classic leak in churn projects: synthetic neighbours of
test-set customers end up in training, and the reported AUC comes out inflated.

---

## Results

### Cross-validated model selection (5-fold, training set only)

| Configuration | CV ROC-AUC |
|---|---|
| Random Forest + class_weight | 0.8421 ± 0.0096 |
| XGBoost + SMOTE | 0.8419 ± 0.0092 |
| XGBoost + scale_pos_weight | 0.8415 ± 0.0107 |
| Random Forest + SMOTE | 0.8398 ± 0.0107 |

All four clear the 0.80 target, and the gaps between them are smaller than the
fold-to-fold spread — so none of them is really better than the others.

### Test set (threshold 0.50)

| Model | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Random Forest | 0.8401 | 0.6472 | 0.759 | 0.532 | 0.746 | 0.621 |
| XGBoost | 0.8408 | 0.6563 | 0.793 | 0.625 | 0.548 | 0.584 |

Note what the two models do differently. Their ROC-AUC is identical to within a
thousandth, meaning they *rank* customers equally well. But at the default 0.50
cut-off the class-weighted forest catches 279 of 374 churners (75%) with 245
false alarms, while SMOTE-trained XGBoost catches 205 (55%) with 123. Same
ranking power, different calibration — which is why the threshold is a business
decision, not a default. Lowering XGBoost's threshold to 0.30 lifts its recall to
77% at the cost of 254 false alarms.

### What actually predicts churn

Two importance measures are reported, because each has a known bias:

- **Gain / impurity importance** is free but inflates high-cardinality features.
  It puts `PaymentMethod_Electronic check` at the top for XGBoost.
- **Permutation importance** measures the ROC-AUC actually lost when a column is
  shuffled on the test set. It puts `tenure` (−0.059), `Contract` (−0.057) and
  `InternetService` (−0.029) far ahead of everything else.

Permutation is the one to trust. Both agree on the same signals:

- **Contract type** — month-to-month customers are the dominant risk; one- and
  two-year contracts hold people in place.
- **Tenure** — risk is concentrated in the first months and decays as the
  relationship ages.
- **Charges** — high monthly charges raise risk; high total charges mark the
  long-tenure customers who stay.
- **Internet service** — fibre subscribers churn noticeably more than DSL ones,
  which points at a price or service-quality problem worth its own investigation.
- **Add-ons** — no tech support and no online security track with leaving.

---

## In plain terms

The model separates leavers from stayers about 84% of the time. The customers to
worry about are month-to-month fibre subscribers inside their first year. The
useful lever is not the choice of algorithm — Random Forest and XGBoost are
level — it is where the decision threshold is set, which should come from the
cost of a retention call weighed against the margin on a saved customer.

## Limitations

- A single static snapshot, so it predicts *whether* someone churns, not *when*.
  Survival analysis would answer the timing question.
- No behavioural history — support tickets, usage trend, complaints — which is
  usually where the strongest churn signal lives.
- The importances describe association, not cause. Cancelling someone's fibre
  plan would not retain them.
