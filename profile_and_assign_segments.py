from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


CLEAN_SUBS_PATH = Path("data/clean/subscribers.csv")
OUTPUTS_DIR = Path("outputs")
SEGMENTS_OUT_PATH = OUTPUTS_DIR / "segments.csv"

CLUSTER_COLS = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
]
SELECTED_K = 4

# Action map keyed by descriptive role (mapped dynamically after profiling clusters)
ROLE_ACTIONS = {
    "Premium": "Offer priority concierge support, early access to sports/4K packs, and annual auto-renew loyalty perks.",
    "At-Risk": "Trigger proactive onboarding check-ins, targeted pack bundles, and smooth payment/recharge reminders.",
    "Loyal Core": "Encourage add-on channel trials and multi-month auto-renew discounts to deepen engagement.",
    "Casual / Low-Watch": "Send personalized watch recommendations and light-tier pack offers to lift weekly viewing habits.",
}


def assign_business_labels(profile_df: pd.DataFrame) -> dict[int, tuple[str, str]]:
    """Map each raw cluster_id to (segment_name, concrete_action) after profiling."""
    remaining = set(profile_df["segment_id"].astype(int).tolist())
    labels: dict[int, tuple[str, str]] = {}

    # 1. Highest mean monthly_recharge_inr -> Premium
    premium_id = int(
        profile_df.loc[profile_df["segment_id"].isin(remaining)]
        .sort_values("mean_monthly_recharge_inr", ascending=False)
        .iloc[0]["segment_id"]
    )
    labels[premium_id] = ("Premium", ROLE_ACTIONS["Premium"])
    remaining.remove(premium_id)

    # 2. Highest churn rate -> At-Risk
    at_risk_id = int(
        profile_df.loc[profile_df["segment_id"].isin(remaining)]
        .sort_values("churn_rate_pct", ascending=False)
        .iloc[0]["segment_id"]
    )
    labels[at_risk_id] = ("At-Risk", ROLE_ACTIONS["At-Risk"])
    remaining.remove(at_risk_id)

    # 3. Remaining two clusters ordered by mean tenure_months
    rem_df = profile_df.loc[profile_df["segment_id"].isin(remaining)].sort_values(
        "mean_tenure_months", ascending=False
    )
    if len(rem_df) >= 1:
        cid_high_tenure = int(rem_df.iloc[0]["segment_id"])
        labels[cid_high_tenure] = ("Loyal Core", ROLE_ACTIONS["Loyal Core"])
    if len(rem_df) >= 2:
        cid_other = int(rem_df.iloc[1]["segment_id"])
        labels[cid_other] = ("Casual / Low-Watch", ROLE_ACTIONS["Casual / Low-Watch"])

    return labels


def hand_assign_subscriber(
    raw_point: list[float],
    scaler: StandardScaler,
    kmeans: KMeans,
    label_map: dict[int, tuple[str, str]],
) -> int:
    """Compute z-scores and Euclidean distance to each centroid by hand; verify predict()."""
    x = np.asarray(raw_point, dtype=float)
    means = scaler.mean_
    scales = scaler.scale_

    z = (x - means) / scales

    print("\n=== Hand Calculation for Subscriber [tenure=4, watch_hrs=15, recharge=520] ===")
    for j, col in enumerate(CLUSTER_COLS):
        print(
            f"  z_{j+1} ({col:22s}): ({x[j]:.1f} - {means[j]:.4f}) / {scales[j]:.4f} = {z[j]:+.4f}"
        )
    print(f"  Scaled vector z = [{z[0]:+.4f}, {z[1]:+.4f}, {z[2]:+.4f}]")

    distances: list[tuple[int, float]] = []
    for k, centroid in enumerate(kmeans.cluster_centers_):
        dist = float(np.linalg.norm(z - centroid))
        distances.append((k, dist))
        seg_name = label_map[k][0]
        print(f"  Distance to cluster {k} ({seg_name:18s}): d = {dist:.4f}")

    distances.sort(key=lambda pair: pair[1])
    nearest_k, nearest_dist = distances[0]
    second_k, second_dist = distances[1]

    pred_k = int(kmeans.predict(scaler.transform([x]))[0])
    assert pred_k == nearest_k, (
        f"Hand-assigned cluster {nearest_k} does not match kmeans.predict() {pred_k}"
    )

    print(
        f"  Nearest cluster: {nearest_k} ({label_map[nearest_k][0]}) at d = {nearest_dist:.4f} "
        f"[next nearest: cluster {second_k} at d = {second_dist:.4f}]"
    )
    print(f"  Verified kmeans.predict(...) == {pred_k}")
    return nearest_k


def main() -> None:
    if not CLEAN_SUBS_PATH.exists():
        raise FileNotFoundError(f"Required input file not found: {CLEAN_SUBS_PATH}")

    subs_df = pd.read_csv(CLEAN_SUBS_PATH, keep_default_na=False)
    assert len(subs_df) == 2400, f"Expected 2,400 clean subscribers, got {len(subs_df)}"

    for col in CLUSTER_COLS + ["churned"]:
        subs_df[col] = pd.to_numeric(subs_df[col], errors="coerce")

    scaler = StandardScaler()
    X_clust = scaler.fit_transform(subs_df[CLUSTER_COLS])

    kmeans = KMeans(n_clusters=SELECTED_K, n_init=10, random_state=42)
    segment_ids = kmeans.fit_predict(X_clust)

    work_df = subs_df.copy()
    work_df["segment_id"] = segment_ids

    # Profile each segment (churned used strictly for post-clustering reporting)
    profile_df = (
        work_df.groupby("segment_id", as_index=False)
        .agg(
            size=("subscriber_id", "count"),
            mean_tenure_months=("tenure_months", "mean"),
            mean_hours_watched_per_week=("hours_watched_per_week", "mean"),
            mean_monthly_recharge_inr=("monthly_recharge_inr", "mean"),
            churn_rate_pct=("churned", lambda s: float(s.mean()) * 100.0),
        )
        .sort_values("segment_id")
    )

    label_map = assign_business_labels(profile_df)
    profile_df["segment_name"] = profile_df["segment_id"].map(lambda k: label_map[int(k)][0])
    profile_df["action"] = profile_df["segment_id"].map(lambda k: label_map[int(k)][1])

    print(f"=== Segment Profiles (K = {SELECTED_K}) ===")
    for _, row in profile_df.iterrows():
        cid = int(row["segment_id"])
        print(
            f"  ID {cid} | {row['segment_name']:18s} | Size: {int(row['size']):4d} | "
            f"Tenure: {row['mean_tenure_months']:5.1f}m | "
            f"Watch/wk: {row['mean_hours_watched_per_week']:4.1f}h | "
            f"Recharge: INR {row['mean_monthly_recharge_inr']:6.1f} | "
            f"Churn: {row['churn_rate_pct']:5.1f}%"
        )
        print(f"       Action: {row['action']}")

    # Hand assignment & verification for [tenure_months=4, hours_watched_per_week=15, monthly_recharge_inr=520]
    hand_assign_subscriber([4, 15, 520], scaler, kmeans, label_map)

    # Save outputs/segments.csv for all 2,400 subscribers
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    work_df["segment_name"] = work_df["segment_id"].map(lambda k: label_map[int(k)][0])
    out_df = work_df[["subscriber_id", "segment_id", "segment_name"]].copy()
    assert len(out_df) == 2400, f"Expected 2,400 rows in segments.csv, got {len(out_df)}"
    out_df.to_csv(SEGMENTS_OUT_PATH, index=False)
    print(f"\nSaved all 2,400 subscriber assignments to: {SEGMENTS_OUT_PATH}")


if __name__ == "__main__":
    main()