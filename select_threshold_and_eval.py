import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from baseline_models import make_model_pipeline
from build_and_leakage_check import (
    CATEGORICAL_FEATURES,
    CLEAN_RECH_PATH,
    CLEAN_SUBS_PATH,
    NUMERIC_FEATURES,
    SNAP_DATE,
    build_modelling_table,
    split_three_way,
)


def compute_cost(fn: int, fp: int) -> int:
    """Compute retention decision cost: INR 1,200 per FN + INR 300 per FP."""
    return int(1200 * fn + 300 * fp)


def pick_best_threshold(y_true, probs: np.ndarray) -> tuple[float, int, pd.DataFrame]:
    """Sweep thresholds [0.10, 0.90] in 0.05 steps and pick argmin(cost_val)."""
    thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)
    records = []
    for t in thresholds:
        preds = (probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
        cost = compute_cost(fn, fp)
        records.append(
            {
                "threshold": float(t),
                "cost": cost,
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )

    curve_df = pd.DataFrame(records)
    best_idx = int(curve_df["cost"].idxmin())
    best_row = curve_df.loc[best_idx]
    return float(best_row["threshold"]), int(best_row["cost"]), curve_df


def evaluate_at_threshold(y_true, probs: np.ndarray, threshold: float) -> dict:
    """Compute confusion matrix counts, churn metrics, and cost at a fixed threshold."""
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision_score(y_true, preds, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, preds, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, preds, pos_label=1, zero_division=0)),
        "cost": compute_cost(int(fn), int(fp)),
    }


def fit_tuned_models(X_train, y_train, cv: StratifiedKFold) -> dict[str, GridSearchCV]:
    """Tune Logistic Regression and Random Forest on (X_train, y_train) with F1."""
    lr_search = GridSearchCV(
        estimator=make_model_pipeline(LogisticRegression(max_iter=1000, random_state=42)),
        param_grid={"model__C": [0.01, 0.1, 1, 10, 100]},
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    lr_search.fit(X_train, y_train)

    rf_search = GridSearchCV(
        estimator=make_model_pipeline(RandomForestClassifier(random_state=42)),
        param_grid={
            "model__n_estimators": [50, 100, 150],
            "model__max_depth": [3, 4, 5, 6, 8],
            "model__max_features": [3, 4, 5],
        },
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    rf_search.fit(X_train, y_train)

    return {
        "Logistic Regression": lr_search,
        "Random Forest": rf_search,
    }


def main() -> None:
    for path in (CLEAN_SUBS_PATH, CLEAN_RECH_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required input file not found: {path}")

    subs_df = pd.read_csv(CLEAN_SUBS_PATH, keep_default_na=False)
    rech_df = pd.read_csv(CLEAN_RECH_PATH, keep_default_na=False)

    mod_df = build_modelling_table(subs_df, rech_df, SNAP_DATE)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_train, X_val, X_test, y_train, y_val, y_test = split_three_way(mod_df, feature_cols)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tuned_models = fit_tuned_models(X_train, y_train, cv)

    # 1. Pick each model's threshold strictly on the validation set
    val_selection = {}
    print("=== Validation Threshold Selection (t in [0.10, 0.90], step 0.05) ===")
    for name, search in tuned_models.items():
        val_probs = search.predict_proba(X_val)[:, 1]
        best_t, best_cost, curve_df = pick_best_threshold(y_val, val_probs)
        val_selection[name] = {
            "estimator": search.best_estimator_,
            "threshold": best_t,
            "val_cost": best_cost,
            "curve": curve_df,
        }
        print(f"  {name:20s} -> Best threshold: {best_t:.2f} | Val Cost: INR {best_cost:,}")

    # 2. Select single model with lower validation cost
    selected_name = min(val_selection, key=lambda k: val_selection[k]["val_cost"])
    print(f"\nSelected model by validation cost: {selected_name}")

    # 3. Single final evaluation on the held-out test set (480 rows, 103 churners)
    n_test_churners = int((y_test == 1).sum())
    no_action_cost = compute_cost(fn=n_test_churners, fp=0)
    raw_all_offer_spend = 300 * len(y_test)
    cost_cap = 0.60 * no_action_cost

    print("\n=== Test Set Baselines (480 rows, 103 churners) ===")
    print(f"  No action (0 offers):         INR {no_action_cost:,} (1,200 x {n_test_churners})")
    print(
        f"  Offer to everybody (480):     Reference INR 113,100 "
        f"(raw 300 x {len(y_test)} = INR {raw_all_offer_spend:,})"
    )
    print(f"  Cost acceptance cap (60%):    INR {cost_cap:,.2f}")

    print("\n=== Single Test Set Evaluation (Using Validation Thresholds) ===")
    for name, info in val_selection.items():
        test_probs = info["estimator"].predict_proba(X_test)[:, 1]
        metrics = evaluate_at_threshold(y_test, test_probs, info["threshold"])
        tag = " [SELECTED]" if name == selected_name else ""
        print(
            f"  {name}{tag} (t={metrics['threshold']:.2f}) -> "
            f"TN={metrics['tn']}, FP={metrics['fp']}, FN={metrics['fn']}, TP={metrics['tp']} | "
            f"Prec={metrics['precision']:.3f}, Rec={metrics['recall']:.3f}, "
            f"F1={metrics['f1']:.3f}, Cost=INR {metrics['cost']:,}"
        )

    chosen_metrics = evaluate_at_threshold(
        y_test,
        val_selection[selected_name]["estimator"].predict_proba(X_test)[:, 1],
        val_selection[selected_name]["threshold"],
    )
    passed_cost = chosen_metrics["cost"] <= cost_cap
    passed_recall = chosen_metrics["recall"] >= 0.55
    passed_f1 = chosen_metrics["f1"] >= 0.50

    print("\n=== Mandatory Acceptance Bars (Selected Model on Test Set) ===")
    print(f"  1. Cost <= INR 74,160: INR {chosen_metrics['cost']:,} -> {'PASS' if passed_cost else 'FAIL'}")
    print(f"  2. Churn Recall >= 0.55: {chosen_metrics['recall']:.3f} -> {'PASS' if passed_recall else 'FAIL'}")
    print(f"  3. Churn F1 >= 0.50:     {chosen_metrics['f1']:.3f} -> {'PASS' if passed_f1 else 'FAIL'}")


if __name__ == "__main__":
    main()