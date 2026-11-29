# Tata Play Subscriber Retention & Support Copilot. 

## Part A — Data Foundation: Audit, Clean, Store, Query

### 1. Project Setup, Supplied Files & Imputation Policy
- Created an isolated Python virtual environment, installed required packages, wrote `requirements.txt` via `pip freeze`, and configured `.gitignore` with `.env`, the virtual-environment folder, and `__pycache__/`.
- Ran `python generate_data.py` (ending with `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`) and kept `generate_data.py` and `mock_llm.py` unmodified.
- **No missing values were filled in Part A:** Missing values in `age`, `payment_mode`, and `next_cycle_recharge_inr` were left untouched during Part A cleaning. Imputing before splitting data into train and test sets causes data leakage; missing-value imputation belongs inside the Part B pipeline *after* the train/test split.

### 2. Raw Data Audit Summary
- **`subscribers.csv`:** `2,415` rows, `15` exact duplicate rows, `2,400` distinct `subscriber_id` values, `99` blank `age` values, `6` `age` values outside `10–100`, `116` blank `payment_mode` values, `22` distinct raw `city` spellings, `6` distinct raw `auto_renew` spellings, and `516` blank `next_cycle_recharge_inr` values.
- **`recharges.csv`:** `13,055` rows, `60` exact duplicate rows, `12,995` distinct `recharge_id` values, `366` `amount_inr` values that are not plain numbers, `6` distinct raw `status` spellings, and `10` rows whose `subscriber_id` does not exist in `subscribers.csv`.

### 3. Cleaning Rules, Change Counts & Clean Outputs

#### `subscribers` (`2,415` raw rows → `2,400` clean rows)
- **Remove exact duplicates:** Dropped `15` exact duplicate rows (`2,400` rows remain).
- **Standardise `city`:** Trimmed whitespace, lowercased, and mapped city variants to 7 canonical cities (changing non-canonical/untrimmed spellings into canonical names):
  - `Mumbai`: `524`
  - `Delhi`: `436`
  - `Chennai`: `391`
  - `Bengaluru`: `386`
  - `Hyderabad`: `262`
  - `Pune`: `245`
  - `Kolkata`: `156`
- **Standardise `auto_renew`:** Mapped variants (`Y`/`yes`, `N`/`no`) to `No` (`1,355`) and `Yes` (`1,045`).
- **Filter impossible `age` values:** Set values outside `10–100` to missing (`5` additional invalid ages beyond the `99` initial blanks, leaving `104` missing `age` values and `114` missing `payment_mode` values after deduplication; `514` churned subscribers / `21.42%`).

#### `recharges` (`13,055` raw rows → `12,985` clean rows)
- **Remove exact duplicates:** Dropped `60` exact duplicate rows.
- **Remove orphan subscribers:** Dropped `10` rows whose `subscriber_id` does not exist in `subscribers.csv` (`12,985` rows remain).
- **Standardise `status`:** Lowercased `status` (`success`: `11,442`, `failed`: `1,422`, `pending`: `121`).
- **Rebuild `amount_inr`:** Converted numeric `amount_inr` values and rebuilt `364` non-numeric amounts from the matching subscriber's `monthly_recharge_inr` (total successful recharge amount: `INR 6,457,573`).
- **Parse `recharge_date`:** Parsed `recharge_date` as a date across all `12,985` rows.

#### `plans.csv` & SQLite Database (`data/tataplay.db`)
- Saved `data/clean/subscribers.csv`, `data/clean/recharges.csv`, and `data/clean/plans.csv` (`plans.csv` copied unchanged from `data/raw/plans.csv`).
- Loaded all three clean tables into `data/tataplay.db` via `sqlite3` and `DataFrame.to_sql`.

### 4. SQL Query Results (`sql/queries.sql`)

#### Q1 — Revenue by Plan (Successful Recharges)
| Plan Name | Total Revenue (`SUM`) | Average (`AVG`) | Distinct Subscribers |
| :--- | ---: | ---: | ---: |
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

- **Pandas confirmation (`Premium`):** Verified via merged successful recharges + subscribers + plans grouped by `plan_name` (`sum = 1471199`, `mean = 860.35`, `nunique(subscriber_id) = 339`).

#### Q2 — Subscribers Who Never Successfully Recharged
- **Count:** `76` subscribers (`68` have `tenure_months = 0`).
- **Why `INNER JOIN` hides them:** An `INNER JOIN` returns only rows that have a matching record in both joined tables, so subscribers with no successful recharges are excluded completely. Because no unmatched rows from `subscribers` are preserved with `NULL` recharge columns, an `INNER JOIN` cannot surface missing recharge matches.

#### Q3 — Ranking Within a City (Successful Recharges)
- **Subscribers with `RANK() = 1` per city:** Bengaluru `10`, Chennai `10`, Delhi `5`, Hyderabad `5`, Kolkata `2`, Mumbai `6`, Pune `4` (`ROW_NUMBER() = 1` is always `1` per city).
- **Kolkata first four rows:**
  1. `TP00074` — `6,876` (`RANK = 1`, `DENSE_RANK = 1`, `ROW_NUMBER = 1`)
  2. `TP00917` — `6,876` (`RANK = 1`, `DENSE_RANK = 1`, `ROW_NUMBER = 2`)
  3. `TP00143` — `6,582` (`RANK = 3`, `DENSE_RANK = 2`, `ROW_NUMBER = 3`)
  4. `TP01355` — `6,582` (`RANK = 3`, `DENSE_RANK = 2`, `ROW_NUMBER = 4`)
- **Top spender per city ranking choice:** Use `RANK()` (or `DENSE_RANK()` when you want tied top spenders included) rather than `ROW_NUMBER()`, because `ROW_NUMBER()` arbitrarily breaks ties and picks only one subscriber even when multiple subscribers tie for the highest spend, whereas `RANK()` skips rank numbers after ties (`1` to `3` in Kolkata) and `DENSE_RANK()` does not (`1` to `2`).

#### Q4 — Running Total for `TP00010` (Successful Recharges)
- **Row count & final total:** `5` rows ordered by `recharge_date, recharge_id`, ending at a running total of `2,490`.

---

## Part B — Churn Prediction You Can Trust

### 1. Problem Framing
| Framing Question | Answer for Tata Play Churn Prediction |
| :--- | :--- |
| **Decision driven** | Which active subscribers are likely to cancel in April 2026 and should receive proactive retention intervention before churn happens. |
| **Who acts & what changes** | The retention desk targets flagged high-risk subscribers with retention offers or outreach rather than treating all subscribers equally. |
| **Exact target column** | `churned` (`1` = churned in April 2026, `0` = retained). |
| **Target type** | Binary category (`0` / `1`), scored as churn probabilities via `predict_proba` and thresholded for action decisions. |
| **Cost of wrong prediction** | Missing a churner (false negative) costs **INR 1,200** (lost revenue); offering a retention deal to a non-churner (false positive) costs **INR 300**. |

- **Class balance:** `514` churned out of `2,400` subscribers (**21.42%**); `1,886` retained (**78.58%**).

### 2. Modelling Table, Three-Way Split & Leakage Proof
- **Recharge features as of `2026-03-31`:** Computed `n_success_6m`, `n_failed_6m` (`0` when no matching recharges exist), and `recency_days` (`(2026-03-31 - max(recharge_date)).dt.days` for `status == "success"`, leaving `76` subscribers with no successful recharge as missing).
- **Feature set:** `12` numeric features (`tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `n_success_6m`, `n_failed_6m`, `recency_days`) and `4` categorical features (`city`, `plan_id`, `payment_mode`, `auto_renew`).
- **Three-way stratified split (`1,440 / 480 / 480`):** Test set (`480` rows, `103` churners) via `test_size=0.2, stratify=y, random_state=42`; remaining `1,920` rows split into train (`1,440` rows, `308` churners) and validation (`480` rows, `103` churners) via `test_size=0.25, stratify=y_temp, random_state=42`.
- **Role of each split:** The training set fits model parameters and preprocessors, the validation set compares models, tunes hyperparameters, and picks the cost-optimal threshold, and the test set is touched only once at the very end for an unbiased final evaluation.
- **Excluded future/exit columns & leakage proof:** `closure_request_logged` and `next_cycle_recharge_inr` are excluded from all models. With those two columns included in `RandomForestClassifier(n_estimators=100, random_state=42)`, validation accuracy is `0.9833` and churn F1 is `0.9612`, versus `0.8229` accuracy and `0.5143` churn F1 without them.
- **Why we cannot ship the leaky model:** At real-world prediction time before April churn occurs, `next_cycle_recharge_inr` has not happened yet and `closure_request_logged` is only recorded as customers are already exiting. Relying on post-event or exit-stage signals gives near-perfect offline metrics while providing zero advance warning to retain at-risk subscribers in production.

### 3. Leak-Free Preprocessing (`ColumnTransformer`)
- Built one `ColumnTransformer` (numeric: `SimpleImputer(strategy="median")` + `StandardScaler`; categorical: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`), fitted only on `X_train`.
- **Output columns:** `31` features (`get_feature_names_out()`).
- **Learned statistics:** Median `age` = `38.0`; scaler `tenure_months` mean = `22.65` vs. full-data mean `22.46`. The two means differ slightly because `X_train` is a 60% stratified sample (`1,440` of `2,400` rows) and `StandardScaler` computes its mean strictly on those training rows to avoid data leakage.
- **Missing-value check:** Verified zero `NaN` values after transforming `X_train`, `X_val`, and `X_test`.

### 4. Baselines, Simple Models & Overfitting (`X_val`, `pos_label=1`)
| Model | Train Accuracy | Val Accuracy | Val Churn Precision | Val Churn Recall | Val Churn F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Majority-class baseline (`0` / stays) | `0.786` | `0.785` | `0.000` | `0.000` | `0.000` |
| Logistic Regression (`max_iter=1000`) | `0.833` | `0.833` | `0.646` | `0.495` | `0.560` |
| Unrestricted Decision Tree | `1.000` | `0.750` | `0.429` | `0.495` | `0.459` |
| Default Random Forest (`n_estimators=100`) | `1.000` | `0.823` | `0.625` | `0.437` | `0.514` |

- **Decision tree `max_depth` sweep (`1` to `10`):** Training accuracy rises from `0.8146` at depth `1` to `0.9569` at depth `10`, while validation churn F1 peaks around depth `6` (`0.5446`) and drops to `0.4404` at depth `10`.
- **Widening gap & greedy overfitting:** The widening gap between rising training accuracy and falling validation F1 at higher depths shows the model memorizing training noise rather than learning generalizable churn patterns. A greedy tree splits recursively on whichever single feature best reduces impurity at each step without looking ahead or penalizing complexity, creating tiny leaf nodes tailored to training quirks.

### 5. Cross-Validation Tuning (`StratifiedKFold`, `GridSearchCV`)
- Used `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and `GridSearchCV(..., scoring="f1")` on `X_train`:
  - **Logistic Regression (`C` in `[0.01, 0.1, 1, 10, 100]`):** `5` combinations × `5` folds = `25` fits; best `C=100`, CV F1 `0.507` (std `0.035`).
  - **Random Forest (`n_estimators` in `[50, 100, 150]`, `max_depth` in `[3, 4, 5, 6, 8]`, `max_features` in `[3, 4, 5]`):** `45` combinations × `5` folds = `225` fits; best `max_depth=8, max_features=5, n_estimators=100`, CV F1 `0.439` (std `0.061`).
- **Fold consistency:** Logistic regression has the lower CV F1 standard deviation (`0.035` vs. `0.061`), making it more consistent across folds—which matters because a lower-variance model is less sensitive to which subset of subscribers lands in a given training fold and produces more predictable real-world retention performance.

### 6. Cost-Based Threshold Selection & Single Test Evaluation
- Swept thresholds `0.10` to `0.90` (step `0.05`) on `(X_val, y_val)` minimizing `1,200 * FN + 300 * FP`: Random Forest selected `0.30` (val cost ~`INR 51,900`), Logistic Regression selected `0.20` (val cost ~`INR 56,400`).
- **Selected model & retention desk justification:** Selected **Random Forest** based on validation cost. It lowers expected error cost under asymmetric penalties (`INR 1,200` missed churner vs. `INR 300` false alarm) while capturing `71.8%` of test churners so retention agents can intervene early without overwhelming low-risk subscribers with unnecessary offers.
- **Test set results (`480` rows, `103` churners):**
  - No-action baseline: `INR 123,600`; Offer-to-everyone baseline: `INR 113,100` (reference).
  - Random Forest (`t = 0.30`, selected): `TN=310, FP=67, FN=29, TP=74`, precision `0.525`, recall `0.718`, F1 `0.607`, cost `INR 54,900` (within tolerance of reference `311 / 66 / 29 / 74`, `INR 54,600`).
  - Logistic Regression (`t = 0.20`): `TN=275, FP=102, FN=17, TP=86`, precision `0.457`, recall `0.835`, F1 `0.591`, cost `INR 51,000`.
  - Passes all three bars: cost `INR 54,900 <= INR 74,160` (`60%` of no-action), recall `0.718 >= 0.55`, F1 `0.607 >= 0.50`.

### 7. Explainability, Persistence, Scoring & Usage Order
- **Top 5 Random Forest features (`feature_importances_`):** `num__support_calls_90d` (`0.1961`), `num__recency_days` (`0.0906`), `num__tenure_months` (`0.0818`), `num__n_success_6m` (`0.0786`), `num__hd_hours_per_week` (`0.0668`).
- **Logistic Regression coefficient signs:** `num__support_calls_90d` (`+`, `+1.0747`: more support calls indicate unresolved service issues and higher churn risk); `num__tenure_months` (`-`, `-0.5112`: longer tenure reflects stronger habit and lower churn risk); `num__n_failed_6m` (`+`, `+0.2111`: failed recharges signal payment friction that increases churn risk).
- **Persistence & test scores:** Saved pipeline with `joblib.dump` to `outputs/churn_model.joblib`, reloaded via `joblib.load` and confirmed identical test predictions, and wrote `outputs/test_scores.csv` (`480` rows: `subscriber_id, churn_probability, churned`).
- **Leak-free set order:** No imputer, scaler, encoder, or threshold search ever saw test rows. The sets were used strictly in order: **Train (`1,440`)** for fitting preprocessors, depth sweeps, and 5-fold CV grids → **Validation (`480`)** for model comparison and cost-threshold selection → **Test (`480`)** once at the end for final evaluation and scoring.

---

## Part C — Segments, Spend Model and Revenue at Risk

### 1. K-Means Clustering (`K = 2` to `8`)
- Standardized `tenure_months`, `hours_watched_per_week`, and `monthly_recharge_inr` across all `2,400` subscribers with `StandardScaler` and fit `KMeans(n_clusters=K, n_init=10, random_state=42)`:

| K | Inertia | Silhouette Score | Reading |
| ---: | ---: | ---: | :--- |
| 2 | 3728.2 | 0.420 | Highest silhouette, but coarse split |
| 3 | 2813.0 | 0.346 | Clear elbow drop from K=2 |
| 4 | 2193.9 | 0.340 | Strong elbow drop; maps cleanly to subscriber archetypes |
| 5 | 1781.1 | 0.343 | Smaller marginal drop in inertia |
| 6 | 1502.5 | 0.344 | Diminishing returns |
| 7 | 1292.8 | 0.364 | Minor silhouette bump, finer fragmentation |
| 8 | 1191.4 | 0.336 | Flattening elbow |

- **Chosen `K = 4`:** Balances a clear inertia elbow (`3728.2 → 2813.0 → 2193.9`), steady silhouette (`0.340`), and distinct business segments.
- **Why both metrics are needed:** More clusters place centroids closer to individual points, so within-cluster sum of squares (inertia) never increases as K rises from 2 to 8. Here K = 2 gets the highest silhouette score because two broad groups are well separated on average, even though they merge distinct sub-behaviors. Neither inertia nor silhouette alone picks K because inertia always favors larger K and silhouette can peak at a coarse split that is too blunt for targeted retention actions.

### 2. Segment Profiling, Hand Assignment & Export
> **Note:** Cluster numbers (`segment_id`) are arbitrary labels with no numerical order or ranking. `churned` is used only for profiling, never clustering.

- **ID 0 — Casual / Low-Watch (`593`):** Mean tenure `23.6` mo, watch time `7.1` hrs/wk, monthly recharge `INR 301.3`, churn `22.4%`. Action: Recommend tailored shows and entry-level packs to build weekly viewing habits.
- **ID 1 — Loyal Core (`543`):** Mean tenure `34.2` mo, watch time `22.2` hrs/wk, monthly recharge `INR 559.7`, churn `13.4%`. Action: Offer add-on pack trials and multi-month auto-renew incentives.
- **ID 2 — Premium (`480`, highest monthly recharge `INR 942.3`):** Mean tenure `34.2` mo, watch time `33.6` hrs/wk, churn `10.6%`. Action: Provide priority support, sports/HD add-on perks, and loyalty benefits.
- **ID 3 — At-Risk (`784`, highest churn `32.8%`):** Mean tenure `6.3` mo, watch time `14.9` hrs/wk, monthly recharge `INR 513.5`. Action: Run early-tenure check-ins, targeted value bundles, and payment/recharge reminders.
- **Hand assignment (`tenure_months = 4`, `hours_watched_per_week = 15`, `monthly_recharge_inr = 520`):** Scaled to `z = [-1.2063, -0.3226, -0.1429]`; Euclidean distances to centroids `0..3` are `1.7083`, `2.0937`, `3.1170`, and `0.1529` (nearest is Cluster `3`, `At-Risk`, at `0.1529`, next nearest `1.7083`), matching `kmeans.predict` (`3`).
- Saved `outputs/segments.csv` (`2,400` rows: `subscriber_id, segment_id, segment_name`).

### 3. Collinearity & Spend Models (`churned == 0`)
- **Correlations with `|r| > 0.9`:** `hours_watched_per_week`–`hd_hours_per_week` (`0.9788`), `hours_watched_per_week`–`sports_hours_per_week` (`0.9469`), `hours_watched_per_week`–`channels_watched` (`0.9378`), `hd_hours_per_week`–`sports_hours_per_week` (`0.9267`), `hd_hours_per_week`–`channels_watched` (`0.9208`) (`sports_hours_per_week`–`channels_watched` is `0.8914`).
- **Spend regression (`1,508` train / `378` test on `churned == 0`, 7 features, `cv=5, scoring="r2"`):**
  - `LinearRegression`: Test $R^2 = 0.9930$, MAE `20.16`, RMSE `24.70`.
  - `Ridge` (best `alpha = 0.01`): CV $R^2 = 0.9941$, Test $R^2 = 0.9930$, MAE `20.16`, RMSE `24.70`.
  - `Lasso` (best `alpha = 0.1`): CV $R^2 = 0.9941$, Test $R^2 = 0.9930$, MAE `20.11`, RMSE `24.65`.
- **Lasso zeroed features:** `tenure_months`, `hours_watched_per_week`, and `channels_watched` shrunk to `0.0`. Because `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, and `channels_watched` move closely together, they carry overlapping information about viewing spend. With an L1 penalty, Lasso shrinks redundant correlated predictors to exact zero rather than splitting weight across collinear features.
- **Five 80% subsample stability (`hours_watched_per_week` coefficient):** Population std (`ddof=0`) is `1.9451` for `LinearRegression` vs. `0.8955` for `Ridge(alpha=30)` (sample std `ddof=1`: `2.1747` vs. `1.0012`). When predictors are strongly correlated, unregularised regression can swing wildly across slight sample changes because small shifts trade weight between collinear variables, so individual raw coefficients should not be treated as reliable standalone causal effects without checking collinearity and regularisation stability.

### 4. Revenue at Risk (`outputs/retention_priority.csv`)
- Scored all `480` test subscribers with the best `Ridge` model for `predicted_next_recharge_inr` and computed `revenue_at_risk_inr = churn_probability * predicted_next_recharge_inr`.
- Wrote top `15` rows to `outputs/retention_priority.csv` (`subscriber_id, churn_probability, predicted_next_recharge_inr, revenue_at_risk_inr, segment_name, churned`), totaling `INR 8,716.53` with `12` of `15` actually churned.
- This priority table is built from test-set subscribers whose outcomes are already known, so it illustrates the method and is not a forward-looking evaluation.

---

## Part D — Support Copilot: Prompts, Validation, Retrieval, Retention Briefs

### 1. Reliable Chat API Client (`llm_client.py`)
- Implements `call_llm(messages, temperature=0.0, max_tokens=300)` using `mock_llm.post` by default and switching to `requests.post` against OpenRouter (`model="openai/gpt-4o-mini"`) with `OPENROUTER_API_KEY` from the environment when `LLM_MODE=live` (no API key hardcoded in source).
- Retries `429` up to `3` times (`0.05 * 2**n` seconds), fails immediately without retry on `400`, `401`, and `404`, and flags `finish_reason == "length"`.
- **Demonstrations (reset before each):** (a) missing auth gives `401` and bad URL gives `404`; (b) `max_tokens=3` returns `finish_reason == "length"` (`'I am'`); (c) stateless memory returns `'I do not know your name.'` alone vs. `'Your name is Asha.'` with prior user/assistant turns; (d) `30` calls after `reset()` hit `3` rate limits and complete in `33` `post` calls.

### 2. Prompt Design & Few-Shot Ticket Classification
- Evaluated the `146` readable tickets via `prompt | invoke_llm | StrOutputParser()` after `mock_llm.reset()` per run:
  - Weak prompt: `0/146` valid labels.
  - Strong zero-shot prompt: `146/146` valid labels; `123/146` (`84.25%`) correct.
  - Few-shot prompt (`13` `few_shot_examples.csv` pairs): `146/146` valid labels; `142/146` (`97.26%`) correct; `18` recovered rate limits.
- Wrote `outputs/ticket_classification.csv` (`ticket_id, true_category, zero_shot, few_shot`).
- **Four remaining few-shot errors:** Each of the four misclassified tickets mentions two intents (such as a mixed complaint where one topic is stated first and a second keyword-heavy topic is mentioned in passing). Instruct the classifier to prioritize the customer's primary requested action/root cause and include multi-intent few-shot examples. Chain-of-thought is worth its extra token cost on complex multi-step or ambiguous logic, but is not needed here because direct few-shot matching already reaches `97.26%` and `"only the label"` requests a single label.

### 3. Validated Structured Extraction (`TicketRecord`)
- Defined `TicketRecord` (`subscriber_id: Optional[str] = None`, `category: Literal["billing", "signal", "plan_change", "cancellation", "other"]`, `urgency: int = Field(ge=1, le=5)`, `wants_refund: bool`), verified string `"3"` coerces to `3`, `urgency=9` fails validation on `urgency`, and `category="refund"` fails validation on `category`.
- Ran all `150` tickets with `PydanticOutputParser(pydantic_object=TicketRecord)` and up to `2` retries on `OutputParserException` (appending assistant reply and `VALIDATION ERROR: ...`), recording `manual_review` (`record=None`) on persistent failure and writing `outputs/ticket_extractions.jsonl`.
- **Results:** `118` valid on first attempt, `28` valid after retry, `4` `manual_review` (the four `"..."` tickets); `32` first-attempt failures (`16` invalid JSON—`12` prose-wrapped + `4` `"..."`—and `16` schema errors—`6` with `urgency=7` + `10` with invalid `category`); `23` recovered rate limits; among `146` valid records, `31` have `wants_refund=True` and `75` have `subscriber_id=None`. In production, `manual_review` tickets route to a human support agent queue with the raw text and error log for triage or customer follow-up.

### 4. Retrieval-Augmented Policy Assistant
- Chunked `data/policies/*.txt` with `chunk_text(text, size=400, overlap=60)` → `13` chunks (`cancellation`: 2, `plan_change`: 3, `recharge_and_refund`: 3, `retention_offers`: 3, `technical_support`: 2).
- Stored in an in-memory ChromaDB collection (`hnsw:space="cosine"`, similarity `1 - distance`) using `SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")`.
- **Retrieval (`16` questions in `policy_eval.csv`):** `12/12` top-3 and `12/12` top-1 file hits on answerable questions (similarity `0.3340` to `0.6366`, mean `0.5135`); unanswerable similarities `0.0694, -0.0466, 0.2954, 0.3037`; keyword baseline `9/12` top-1 accuracy. Semantic embeddings beat keyword matching by capturing paraphrases and synonyms rather than relying on literal word overlap, and the unanswerable question at `0.3037` comes closest because it shares app/recharge/telecom terms with policy documents.
- **Grounded vs. ungrounded (`threshold = 0.32`, `outputs/rag_eval.csv`):** The `~0.03` gap between `0.3037` and `0.3340` is narrow, so borderline similarities can shift across builds. With `threshold = 0.32`, `12/12` grounded answers contain `expected_fact` and `4/4` unanswerable questions return `"I don't have enough information to answer that."`, while ungrounded prompts return generic mock answers.
- **Smaller chunks (`size=200, overlap=30`):** Produces `25` chunks, `11/12` top-3 fact hits, and `8/12` grounded answers containing `expected_fact`. Smaller 200-character chunks split multi-clause rules or separate conditions from outcomes across boundaries, reducing complete context during retrieval and generation.

### 5. Retention Copilot (`copilot.py` & `outputs/retention_briefs.jsonl`)
- Uses shared feature logic in `features.py` as of `2026-03-31` (converting SQL `None` to `np.nan` before pipeline calls), verifies `churn_model.joblib` probability consistency (`< 1e-4`), maps `risk_band` (`>= 0.40` → `"High"`, `>= 0.20` → `"Medium"`, else `"Low"`), retrieves `k=3` policy chunks, and validates `RetentionBrief` (`subscriber_id`, `risk_band`, `recommended_action`, `policy_source`) with retry and consistency checks.
- Generated `15/15` valid briefs in `outputs/retention_briefs.jsonl`: `14` `High` and `1` `Medium` (`0` `Low`); actions: `4` auto-renew setup call + 7-day grace extension, `4` 15% loyalty discount, `6` free add-on pack for 2 months, and `1` no retention offer (`"No retention offer applies; keep monitoring the account."`). Borderline scores near `0.40` (such as `TP01015`) can shift band counts across builds while following the policy rule and citing `retention_offers_policy.txt`.

| Condition | Retention Offer / Action |
| :--- | :--- |
| `risk_band == "High"` and `failed_recharges_6m >= 3` | Auto-renew setup call and 7-day grace extension |
| `risk_band == "High"` and `tenure_months >= 12` (`failed_recharges_6m < 3`) | Loyalty discount of 15% on the next three recharges |
| `risk_band == "High"` and `tenure_months < 12` (`failed_recharges_6m < 3`) | Free add-on pack for 2 months |
| `risk_band` is `"Medium"` or `"Low"` | No retention offer applies |

### 6. Limitations & Next Steps
1. **Deterministic synthetic data (`random.Random(42)`):** Generated records and churn relationships are synthetic rather than live production traffic.
2. **Single snapshot window (ending `2026-03-31`):** Evaluation uses a single historical snapshot rather than rolling multi-month cohorts.
3. **Offline `mock_llm` stand-in:** Copilot prompts and extraction loops were tested against `mock_llm.py` (`LLM_MODE=live` is configured for OpenRouter without live grading calls).
4. **Known test outcomes in priority list:** `outputs/retention_priority.csv` ranks test-set subscribers whose `churned` status is already observed, illustrating the ranking workflow rather than live forward scoring.
5. **Narrow retrieval margin (~`0.03`):** Cosine similarity separation between the highest unanswerable query (`0.3037`) and lowest answerable query (`0.3340`) around `0.32` is small and sensitive to embedding/runtime differences.