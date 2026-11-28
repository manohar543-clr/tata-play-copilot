# Tata Play Subscriber Retention & Support Copilot — Part A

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