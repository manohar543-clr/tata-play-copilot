#### Tata Play Subscriber Retention & Support Copilot 
# Part A

## 1. Missing Values & Imputation Policy
Missing values in `age`, `payment_mode`, and `next_cycle_recharge_inr` were **not** filled during Part A cleaning. Imputing missing values before splitting data into training and test sets causes data leakage; missing-value imputation belongs inside the Part B modeling pipeline *after* the train/test split.

## 2. Data Cleaning Summary

### `subscribers` (`2,415` raw rows → `2,400` clean rows)
- **Exact duplicates removed:** `15` rows (`2,400` remain).
- **City standardisation:** Trimmed whitespace, lowercased, and mapped city variants to 7 canonical cities:
  - `Mumbai`: `524`
  - `Delhi`: `436`
  - `Chennai`: `391`
  - `Bengaluru`: `386`
  - `Hyderabad`: `262`
  - `Pune`: `245`
  - `Kolkata`: `156`
- **`auto_renew` standardisation:** Mapped variants to `No` (`1,355`) and `Yes` (`1,045`).
- **Invalid `age` values:** Set values outside `10–100` to missing (`104` missing `age` values and `114` missing `payment_mode` values remain; `514` churned subscribers / `21.42%`).

### `recharges` (`13,055` raw rows → `12,985` clean rows)
- **Exact duplicates removed:** `60` rows.
- **Orphan subscriber rows removed:** `10` rows whose `subscriber_id` did not exist in `subscribers.csv` (`12,985` remain).
- **Status standardisation:** Lowercased `status` (`success`: `11,442`, `failed`: `1,422`, `pending`: `121`).
- **Amount rebuilding:** Converted numeric `amount_inr` values and rebuilt `364` non-numeric amounts from the matching subscriber's `monthly_recharge_inr` (total successful recharge amount: `INR 6,457,573`).
- **Date parsing:** Parsed `recharge_date` as a date.

### `plans` & SQLite Store
- Copied `data/raw/plans.csv` to `data/clean/plans.csv` unchanged.
- Saved `subscribers`, `recharges`, and `plans` to `data/tataplay.db` via `sqlite3` and `DataFrame.to_sql`.

## 3. SQL Query Results (`sql/queries.sql`)

### Q1 — Revenue by Plan (Successful Recharges)
| Plan Name | Total Revenue (`SUM`) | Average (`AVG`) | Distinct Subscribers |
| :--- | ---: | ---: | ---: |
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

- **Pandas confirmation (`Premium`):** Verified via merged successful recharges + subscribers + plans grouped by `plan_name` (`sum = 1471199`, `mean = 860.35`, `nunique(subscriber_id) = 339`).

### Q2 — Subscribers Who Never Successfully Recharged
- **Count:** `76` subscribers (`68` have `tenure_months = 0`).
- **Why `INNER JOIN` hides them:** An `INNER JOIN` returns only rows that have a matching record in both joined tables, so subscribers with no successful recharges are excluded completely. Because no unmatched rows from `subscribers` are preserved with `NULL` recharge columns, an `INNER JOIN` cannot surface missing recharge matches.

### Q3 — Ranking Within a City (Successful Recharges)
- **Subscribers with `RANK() = 1` per city:** Bengaluru `10`, Chennai `10`, Delhi `5`, Hyderabad `5`, Kolkata `2`, Mumbai `6`, Pune `4` (`ROW_NUMBER() = 1` is always `1` per city).
- **Kolkata first four rows:**
  1. `TP00074` — `6,876` (`RANK = 1`, `DENSE_RANK = 1`, `ROW_NUMBER = 1`)
  2. `TP00917` — `6,876` (`RANK = 1`, `DENSE_RANK = 1`, `ROW_NUMBER = 2`)
  3. `TP00143` — `6,582` (`RANK = 3`, `DENSE_RANK = 2`, `ROW_NUMBER = 3`)
  4. `TP01355` — `6,582` (`RANK = 3`, `DENSE_RANK = 2`, `ROW_NUMBER = 4`)
- **Top spender per city ranking choice:** Use `RANK()` (or `DENSE_RANK()` when you want tied top spenders included) rather than `ROW_NUMBER()`, because `ROW_NUMBER()` arbitrarily breaks ties and picks only one subscriber even when multiple subscribers tie for the highest spend, whereas `RANK()` skips rank numbers after ties (`1` to `3` in Kolkata) and `DENSE_RANK()` does not (`1` to `2`).

### Q4 — Running Total for `TP00010` (Successful Recharges)
- **Row count & final total:** `5` rows ordered by `recharge_date, recharge_id`, ending at a running total of `2,490`.


# Part B 

## 1: Problem Framing (April 2026 Churn Prediction)

### Problem Framing Summary
| Framing Question | Answer for Tata Play Churn Prediction |
| :--- | :--- |
| **What decision the prediction drives** | Identifying which active subscribers are at high risk of cancelling in April 2026 so retention incentives are allocated proactively before churn occurs. |
| **Who acts and what they do differently** | The retention team prioritizes flagged high-risk subscribers for targeted retention offers or outreach calls, rather than spending budget on untargeted mass offers or waiting until cancellation. |
| **Exact target column** | `churned` (`1` = churned in April 2026, `0` = retained). |
| **Target type (number, category, or absent)** | **Category** (binary classification: `0` vs `1`), modeled via calibrated churn probabilities (`predict_proba`) and converted to an action decision using a cost-aware probability threshold. |
| **Cost of a wrong prediction** | **False Negative (missing a churner):** **INR 1,200** in lost revenue. **False Positive (unnecessary retention deal to a stayer):** **INR 300** in offer cost. Because missing a churner is **4× costlier** than a false alarm, the decision threshold should favor higher recall over a default `0.50` cutoff. |

### Class Balance (`data/clean/subscribers.csv`)
- **Total subscribers:** `2,400`
- **Churned (`churned = 1`):** `514` (**21.42%**)
- **Retained (`churned = 0`):** `1,886` (**78.58%**)
- **Imbalance ratio:** ~`1 : 3.67` (moderately imbalanced; use stratified splitting and cost-aware or PR-AUC / F1 evaluation alongside ROC-AUC rather than raw accuracy alone).

## 2: Modelling Table, Three-Way Split & Leakage Proof

### Recharge Features as of `2026-03-31` & Clean Feature Set
- Computed `n_success_6m`, `n_failed_6m` (defaulting to `0` when no matching recharges exist), and `recency_days` (`(2026-03-31 - max(recharge_date)).dt.days` for `status == "success"`, leaving `76` subscribers with no successful recharges as `NaN`).
- **12 numeric features:** `tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `n_success_6m`, `n_failed_6m`, `recency_days`.
- **4 categorical features:** `city`, `plan_id`, `payment_mode`, `auto_renew`.

### Three-Way Stratified Split (`1,440 / 480 / 480`)
- **Test set (`480` rows, `103` churners):** Held out first with `test_size=0.2, stratify=y, random_state=42`.
- **Train (`1,440` rows, `308` churners) & Validation (`480` rows, `103` churners):** Split from the remaining `1,920` rows with `test_size=0.25, stratify=y_temp, random_state=42`, keeping `subscriber_id` aligned.
- **Role of each split:** The training set fits model parameters and preprocessors, the validation set compares models, tunes hyperparameters, and picks the cost-optimal threshold, and the test set is touched only once at the very end for an unbiased final evaluation.

### Leakage Proof (`closure_request_logged` & `next_cycle_recharge_inr`)
| Feature Set | Validation Accuracy | Churn Class (1) F1 |
| :--- | ---: | ---: |
| Clean 16 features | `0.8229` | `0.5143` |
| With `closure_request_logged` & `next_cycle_recharge_inr` | `0.9833` | `0.9612` |

- **Why we cannot ship the leaky model:** At real-world prediction time before April churn occurs, `next_cycle_recharge_inr` has not happened yet and `closure_request_logged` is only recorded as customers are already exiting. Relying on post-event or exit-stage signals gives near-perfect offline metrics while providing zero advance warning to retain at-risk subscribers in production.

## 3: Leak-Free Preprocessing (`ColumnTransformer`)
- Built a single `ColumnTransformer` combining a median imputer + `StandardScaler` on the 12 numeric features and a `most_frequent` imputer + `OneHotEncoder(handle_unknown="ignore")` on the 4 categorical features, fitted exclusively on `(X_train, y_train)`.
- **Output feature count:** `31` features via `get_feature_names_out()`.
- **Learned median `age`:** `38.0`.
- **Scaler `tenure_months` mean vs. full data:** `22.65` on `X_train` versus `22.46` across all `2,400` rows. The two means differ slightly because `X_train` is a 60% stratified sample (`1,440` of `2,400` rows) and `StandardScaler` computes its mean strictly on those training rows to avoid data leakage.
- **Missing-value check:** Verified `np.isnan(...).sum() == 0` after transforming `X_train`, `X_val`, and `X_test`.

## 4: Baseline, Simple Models & Overfitting (`X_val`, `pos_label=1`)

### Model Comparison on Validation Set
| Model | Train Accuracy | Val Accuracy | Val Churn Precision | Val Churn Recall | Val Churn F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Majority-class baseline (`most_frequent`) | `0.786` | `0.785` | `0.000` | `0.000` | `0.000` |
| Logistic Regression (`max_iter=1000`) | `0.833` | `0.833` | `0.646` | `0.495` | `0.560` |
| Unrestricted Decision Tree | `1.000` | `0.750` | `0.429` | `0.495` | `0.459` |
| Default Random Forest (`n_estimators=100`) | `1.000` | `0.823` | `0.625` | `0.437` | `0.514` |

### Decision Tree `max_depth` Sweep (`1` to `10`)
- Training accuracy increases steadily from `0.8146` at `max_depth=1` up to `0.9569` at `max_depth=10`.
- Validation churn-class F1 peaks at `max_depth=6` (`0.5446`, with `0.5288` at `max_depth=5`) and then declines to `0.4404` by `max_depth=10`.
- **Widening gap & greedy overfitting:** The widening gap between rising training accuracy and falling validation F1 at higher depths shows the model memorizing training noise rather than learning generalizable churn patterns. A greedy tree splits recursively on whichever single feature best reduces impurity at each step without looking ahead or penalizing complexity, creating tiny leaf nodes tailored to training quirks.

## 5: Cross-Validation Tuning (`StratifiedKFold`, `GridSearchCV`)

### Search Setup & Fit Counts (`X_train`, 5 Folds, `scoring="f1"`)
- **Logistic Regression grid:** `C` in `[0.01, 0.1, 1, 10, 100]` → **5 combinations × 5 folds = 25 model fits** (best `C=100`, mean CV F1 `0.507`, std `0.035`).
- **Random Forest grid:** `n_estimators` in `[50, 100, 150]`, `max_depth` in `[3, 4, 5, 6, 8]`, `max_features` in `[3, 4, 5]` → **45 combinations × 5 folds = 225 model fits** (best `max_depth=8, max_features=5, n_estimators=100`, mean CV F1 `0.439`, std `0.061`).
- **Combined total:** **50 parameter combinations / 250 total fits** across both grids.

### Fold Consistency
- Logistic regression has the lower CV F1 standard deviation (`0.035` vs. `0.061`), making it more consistent across folds—which matters because a lower-variance model is less sensitive to which subset of subscribers lands in a given training fold and produces more predictable real-world retention performance. 
  
## 6: Cost-Based Threshold Selection & Single Test Evaluation

### Validation Threshold Selection (`cost_val = 1200 * FN + 300 * FP`)
- Swept candidate thresholds `t` from `0.10` to `0.90` (step `0.05`) on `(X_val, y_val)` and picked `argmin(cost_val)` per model:
  - **Random Forest:** optimal threshold `0.30` (validation cost ~`INR 51,900`).
  - **Logistic Regression:** optimal threshold `0.20` (validation cost ~`INR 56,400`).

### Model Selection & Retention Desk Trade-Off
We select **Random Forest** because it achieves the lower validation cost, directly reducing expected retention error spend under asymmetric costs (`INR 1,200` per missed churner vs. `INR 300` per false positive). Lowering the probability threshold to `0.30` increases churn recall (`0.718` on the test set) so the retention desk can intervene before April cancellations rather than losing high-value accounts silently. At the same time, keeping false positives to `67` (`precision = 0.525`) gives agents a focused, actionable outreach list rather than flooding low-risk subscribers with retention deals.

### Test Set Evaluation (`480` Rows, `103` Churners)
- **Baselines on test set:**
  - **No action (`0` interventions):** `1,200 × 103 = INR 123,600`.
  - **Offer to everybody (`480` interventions):** Reference baseline `INR 113,100` (`300 × 480 = INR 144,000` raw offer spend).
- **Test set results using validation-selected thresholds:**
  - **Random Forest (`t = 0.30`, Selected):** `TN=310, FP=67, FN=29, TP=74`, precision `0.525`, recall `0.718`, F1 `0.607`, cost `INR 54,900`.
  - **Logistic Regression (`t = 0.20`):** `TN=275, FP=102, FN=17, TP=86`, precision `0.457`, recall `0.835`, F1 `0.591`, cost `INR 51,000`.
- **Mandatory acceptance bars (Random Forest on test set):**
  1. Cost `<= 0.60 × 123,600 = INR 74,160` (`INR 54,900`) — **PASS**
  2. Churn recall `>= 0.55` (`0.718`) — **PASS**
  3. Churn F1 `>= 0.50` (`0.607`) — **PASS**

## 7: Explainability, Model Persistence, Test Scoring & Leak-Free Order

### (a) Feature Importance & Logistic Regression Coefficient Signs
- **Top 5 Random Forest Features (`feature_importances_`):**
  1. `num__support_calls_90d` (`0.1961`)
  2. `num__recency_days` (`0.0906`)
  3. `num__tenure_months` (`0.0818`)
  4. `num__n_success_6m` (`0.0786`)
  5. `num__hd_hours_per_week` (`0.0668`)
- **Logistic Regression Coefficient Signs (`coef_[0]`):**
  - `num__support_calls_90d` (`+`, `+1.0747`): More recent support calls signal unresolved friction and higher churn risk.
  - `num__tenure_months` (`-`, `-0.5112`): Longer-tenured subscribers are more established and less likely to cancel.
  - `num__n_failed_6m` (`+`, `+0.2111`): Repeated recharge failures indicate payment friction that raises churn risk.

### (b) & (c) Persisted Pipeline & Test Scores Output
- Saved the selected pipeline (**Random Forest**, threshold `0.30`) to `outputs/churn_model.joblib` via `joblib.dump`, reloaded it with `joblib.load`, and verified identical predictions on `X_test`.
- Exported `outputs/test_scores.csv` with all `480` test rows and exact columns: `subscriber_id`, `churn_probability`, `churned`.

### (d) Leak-Free Usage & Execution Order
No imputer, scaler, encoder, or threshold search ever saw test rows. The pipeline followed this strict order:
1. **Train set (`1,440` rows):** Fit `ColumnTransformer` (imputers, scaler, encoder) inside pipelines, sweep decision tree depths, and run 5-fold `StratifiedKFold` `GridSearchCV` for Logistic Regression and Random Forest.
2. **Validation set (`480` rows):** Evaluate baseline, simple, and CV-tuned models, sweep thresholds (`0.10` to `0.90`, step `0.05`) to minimize `1,200 * FN + 300 * FP`, and select the winning model + threshold.
3. **Test set (`480` rows):** Run once at the end to compute final metrics (`TN=310, FP=67, FN=29, TP=74`, precision `0.525`, recall `0.718`, F1 `0.607`, cost `INR 54,900`), verify the three acceptance bars, and export `outputs/test_scores.csv`.