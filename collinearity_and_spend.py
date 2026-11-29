from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


CLEAN_SUBS_PATH = Path("data/clean/subscribers.csv")

VIEWING_COLS = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]

SPEND_FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]

ALPHA_GRID = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def report_collinearity(df: pd.DataFrame, threshold: float = 0.90) -> pd.DataFrame:
    """Compute Pearson correlation matrix on viewing columns and print pairs with |r| > threshold."""
    corr_df = df[VIEWING_COLS].corr()
    print("=== Pearson Correlation Matrix (Viewing Features) ===")
    print(corr_df.round(4).to_string())

    print(f"\n=== Pairs with |r| > {threshold:.2f} ===")
    for i in range(len(VIEWING_COLS)):
        for j in range(i + 1, len(VIEWING_COLS)):
            c1, c2 = VIEWING_COLS[i], VIEWING_COLS[j]
            r_val = float(corr_df.loc[c1, c2])
            flag = " (> 0.90)" if abs(r_val) > threshold else " (<= 0.90)"
            print(f"  {c1} -- {c2}: r = {r_val:.4f}{flag}")

    return corr_df


def eval_regression(model, X_te: pd.DataFrame, y_te: pd.Series) -> dict:
    """Compute test R^2, MAE, and RMSE."""
    preds = model.predict(X_te)
    return {
        "r2": float(r2_score(y_te, preds)),
        "mae": float(mean_absolute_error(y_te, preds)),
        "rmse": float(np.sqrt(mean_squared_error(y_te, preds))),
    }


def main() -> None:
    if not CLEAN_SUBS_PATH.exists():
        raise FileNotFoundError(f"Required input file not found: {CLEAN_SUBS_PATH}")

    subs_df = pd.read_csv(CLEAN_SUBS_PATH, keep_default_na=False)
    numeric_cols = sorted(set(SPEND_FEATURES + ["next_cycle_recharge_inr", "churned"]))
    for col in numeric_cols:
        subs_df[col] = pd.to_numeric(subs_df[col], errors="coerce")

    # (a) Correlation matrix across all 2,400 clean subscribers
    report_collinearity(subs_df, threshold=0.90)

    # (b) Spend model on retained subscribers (churned == 0) with valid target
    retained = subs_df[
        (subs_df["churned"] == 0) & (subs_df["next_cycle_recharge_inr"].notna())
    ].copy()

    X_spend = retained[SPEND_FEATURES]
    y_spend = retained["next_cycle_recharge_inr"]

    X_train, X_test, y_train, y_test = train_test_split(
        X_spend, y_spend, test_size=0.2, random_state=42
    )
    print(f"\n=== Retained Spend Split (churned == 0) ===")
    print(f"  Train rows: {len(X_train)} | Test rows: {len(X_test)}")

    # 1. LinearRegression pipeline
    ols_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("reg", LinearRegression()),
    ])
    ols_pipe.fit(X_train, y_train)
    ols_test = eval_regression(ols_pipe, X_test, y_test)

    # 2. Ridge pipeline tuned via 5-fold CV (scoring='r2')
    ridge_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge()),
    ])
    ridge_search = GridSearchCV(
        estimator=ridge_pipe,
        param_grid={"ridge__alpha": ALPHA_GRID},
        scoring="r2",
        cv=5,
        n_jobs=-1,
    )
    ridge_search.fit(X_train, y_train)
    best_ridge = ridge_search.best_estimator_
    ridge_cv_r2 = float(ridge_search.cv_results_["mean_test_score"][ridge_search.best_index_])
    ridge_test = eval_regression(best_ridge, X_test, y_test)

    # 3. Lasso pipeline tuned via 5-fold CV (scoring='r2')
    lasso_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lasso", Lasso(max_iter=10000)),
    ])
    lasso_search = GridSearchCV(
        estimator=lasso_pipe,
        param_grid={"lasso__alpha": ALPHA_GRID},
        scoring="r2",
        cv=5,
        n_jobs=-1,
    )
    lasso_search.fit(X_train, y_train)
    best_lasso = lasso_search.best_estimator_
    lasso_cv_r2 = float(lasso_search.cv_results_["mean_test_score"][lasso_search.best_index_])
    lasso_test = eval_regression(best_lasso, X_test, y_test)

    print("\n=== Spend Model Results ===")
    print(
        f"  LinearRegression | Best alpha: N/A   | Test R^2: {ols_test['r2']:.4f} | "
        f"MAE: {ols_test['mae']:.2f} | RMSE: {ols_test['rmse']:.2f}"
    )
    print(
        f"  Ridge            | Best alpha: {ridge_search.best_params_['ridge__alpha']:<5} | "
        f"CV R^2: {ridge_cv_r2:.4f} | Test R^2: {ridge_test['r2']:.4f} | "
        f"MAE: {ridge_test['mae']:.2f} | RMSE: {ridge_test['rmse']:.2f}"
    )
    print(
        f"  Lasso            | Best alpha: {lasso_search.best_params_['lasso__alpha']:<5} | "
        f"CV R^2: {lasso_cv_r2:.4f} | Test R^2: {lasso_test['r2']:.4f} | "
        f"MAE: {lasso_test['mae']:.2f} | RMSE: {lasso_test['rmse']:.2f}"
    )

    # (c) Inspect Lasso coefficients shrunk to exact 0.0
    lasso_coefs = best_lasso.named_steps["lasso"].coef_
    zeroed_features = [
        feat for feat, coef in zip(SPEND_FEATURES, lasso_coefs) if coef == 0.0
    ]
    print("\n=== Lasso Coefficients & Zeroed Features ===")
    for feat, coef in zip(SPEND_FEATURES, lasso_coefs):
        print(f"  {feat:25s}: {coef:+.4f}")
    print(f"  Features shrunk to exact 0.0: {zeroed_features}")

    # (d) Stability across five 80% subsamples for hours_watched_per_week
    watch_idx = SPEND_FEATURES.index("hours_watched_per_week")
    ols_watch_coefs: list[float] = []
    ridge30_watch_coefs: list[float] = []

    for k in range(5):
        sub_idx = X_train.sample(frac=0.8, random_state=k).index
        X_sub = X_train.loc[sub_idx]
        y_sub = y_train.loc[sub_idx]

        m_ols = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
        m_ols.fit(X_sub, y_sub)
        ols_watch_coefs.append(float(m_ols.named_steps["reg"].coef_[watch_idx]))

        m_r30 = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=30))])
        m_r30.fit(X_sub, y_sub)
        ridge30_watch_coefs.append(float(m_r30.named_steps["ridge"].coef_[watch_idx]))

    ols_std_ddof0 = float(np.std(ols_watch_coefs, ddof=0))
    ridge30_std_ddof0 = float(np.std(ridge30_watch_coefs, ddof=0))
    ols_std_ddof1 = float(np.std(ols_watch_coefs, ddof=1))
    ridge30_std_ddof1 = float(np.std(ridge30_watch_coefs, ddof=1))

    print("\n=== 80% Subsample Stability: hours_watched_per_week Coefficient (Scaled) ===")
    print(f"  OLS coefs across k=0..4:   {[round(v, 4) for v in ols_watch_coefs]}")
    print(f"  Ridge(30) across k=0..4:   {[round(v, 4) for v in ridge30_watch_coefs]}")
    print(f"  Std (ddof=0) -> LinearRegression: {ols_std_ddof0:.4f} | Ridge(alpha=30): {ridge30_std_ddof0:.4f}")
    print(f"  Std (ddof=1) -> LinearRegression: {ols_std_ddof1:.4f} | Ridge(alpha=30): {ridge30_std_ddof1:.4f}")


if __name__ == "__main__":
    main()