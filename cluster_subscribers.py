from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


CLEAN_SUBS_PATH = Path("data/clean/subscribers.csv")
CLUSTER_COLS = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
]
SELECTED_K = 4


def scale_clustering_features(subs_df: pd.DataFrame) -> np.ndarray:
    """Coerce clustering columns to numeric, scale with StandardScaler, and guard against NaNs."""
    df = subs_df.copy()
    for col in CLUSTER_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    scaler = StandardScaler()
    X_clust = scaler.fit_transform(df[CLUSTER_COLS])
    assert not np.isnan(X_clust).any(), "NaNs found in clustering features"
    return X_clust


def run_kmeans_sweep(
    X_clust: np.ndarray, k_values: range = range(2, 9)
) -> pd.DataFrame:
    """Fit K-Means for K=2..8 and record inertia and silhouette score."""
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_clust)
        sil = silhouette_score(X_clust, labels)
        rows.append(
            {
                "k": k,
                "inertia": round(float(km.inertia_), 1),
                "silhouette": round(float(sil), 3),
            }
        )
    return pd.DataFrame(rows)


def fit_selected_kmeans(
    X_clust: np.ndarray, n_clusters: int = SELECTED_K
) -> tuple[KMeans, np.ndarray]:
    """Fit the selected K-Means model and return (fitted_model, cluster_labels)."""
    final_km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    cluster_labels = final_km.fit_predict(X_clust)
    return final_km, cluster_labels


def main() -> None:
    if not CLEAN_SUBS_PATH.exists():
        raise FileNotFoundError(f"Required input file not found: {CLEAN_SUBS_PATH}")

    subs_df = pd.read_csv(CLEAN_SUBS_PATH, keep_default_na=False)
    assert len(subs_df) == 2400, f"Expected 2,400 clean subscribers, got {len(subs_df)}"

    X_clust = scale_clustering_features(subs_df)
    sweep_df = run_kmeans_sweep(X_clust, range(2, 9))

    print("=== K-Means Sweep (K = 2 to 8, n_init=10, random_state=42) ===")
    for _, r in sweep_df.iterrows():
        print(
            f"  K={int(r['k'])} | Inertia: {r['inertia']:7.1f} | Silhouette: {r['silhouette']:.3f}"
        )

    _, cluster_labels = fit_selected_kmeans(X_clust, SELECTED_K)

    counts = pd.Series(cluster_labels).value_counts().sort_index()
    print(f"\nSelected K = {SELECTED_K} cluster sizes across 2,400 subscribers:")
    for cid, cnt in counts.items():
        print(f"  Cluster {cid}: {cnt} ({cnt / len(subs_df) * 100:.1f}%)")


if __name__ == "__main__":
    main()