from pathlib import Path
import shutil
import pandas as pd


RAW_DIR = Path("data/raw")
CLEAN_DIR = Path("data/clean")

RAW_SUBSCRIBERS_PATH = RAW_DIR / "subscribers.csv"
RAW_RECHARGES_PATH = RAW_DIR / "recharges.csv"
RAW_PLANS_PATH = RAW_DIR / "plans.csv"

EXISTING_CLEAN_SUBS_PATH = CLEAN_DIR / "subscribers.csv"
ALT_CLEAN_SUBS_PATH = CLEAN_DIR / "subscribers_clean.csv"

CLEAN_SUBSCRIBERS_PATH = CLEAN_DIR / "subscribers.csv"
CLEAN_RECHARGES_PATH = CLEAN_DIR / "recharges.csv"
CLEAN_PLANS_PATH = CLEAN_DIR / "plans.csv"


def load_cleaned_subscribers() -> pd.DataFrame:
    """Load cleaned subscribers from disk if available, else clean from raw."""
    for candidate in (EXISTING_CLEAN_SUBS_PATH, ALT_CLEAN_SUBS_PATH):
        if candidate.exists():
            return pd.read_csv(candidate, keep_default_na=False)

    if not RAW_SUBSCRIBERS_PATH.exists():
        raise FileNotFoundError(f"Required input file not found: {RAW_SUBSCRIBERS_PATH}")

    try:
        from clean_subscribers import clean_subscribers
    except ImportError:
        from clean_data import clean_subscribers

    raw_subs = pd.read_csv(RAW_SUBSCRIBERS_PATH, keep_default_na=False)
    cleaned = clean_subscribers(raw_subs)
    return cleaned[0] if isinstance(cleaned, tuple) else cleaned


def clean_recharges(
    rech_df: pd.DataFrame, clean_subs_df: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean recharges in order and return cleaned DataFrame plus change counts."""
    raw_rows = len(rech_df)

    # 1. Drop exact duplicate rows (-60 -> 12,995)
    rech = rech_df.drop_duplicates().copy()
    dupes_removed = raw_rows - len(rech)

    # 2. Drop orphan rows whose subscriber_id is missing from cleaned subscribers (-10 -> 12,985)
    valid_ids = set(clean_subs_df["subscriber_id"].dropna().astype(str).str.strip())
    rech_sub_ids = rech["subscriber_id"].astype(str).str.strip()
    before_orphan = len(rech)
    rech = rech[rech_sub_ids.isin(valid_ids)].copy()
    orphans_removed = before_orphan - len(rech)

    # 3. Standardise status to lowercase trimmed strings
    raw_status = rech["status"].astype(str)
    clean_status = raw_status.str.strip().str.lower()
    status_changed = int((raw_status != clean_status).sum())
    rech["status"] = clean_status

    # 4. Parse numeric amount_inr; rebuild failed parses using subscriber's monthly_recharge_inr
    parsed_amount = pd.to_numeric(rech["amount_inr"], errors="coerce")
    needs_rebuild = parsed_amount.isna()

    sub_monthly_map = (
        clean_subs_df.assign(_sub_id=clean_subs_df["subscriber_id"].astype(str).str.strip())
        .drop_duplicates(subset=["_sub_id"])
        .set_index("_sub_id")["monthly_recharge_inr"]
    )
    fallback_amount = pd.to_numeric(
        rech["subscriber_id"].astype(str).str.strip().map(sub_monthly_map),
        errors="coerce",
    )

    rebuilt_mask = needs_rebuild & fallback_amount.notna()
    amounts_rebuilt = int(rebuilt_mask.sum())
    rech["amount_inr"] = parsed_amount.where(~needs_rebuild, fallback_amount)

    # 5. Parse recharge_date as date
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"], errors="raise").dt.date

    stats = {
        "raw_rows": raw_rows,
        "dupes_removed": dupes_removed,
        "orphans_removed": orphans_removed,
        "final_rows": len(rech),
        "status_changed": status_changed,
        "amounts_rebuilt": amounts_rebuilt,
    }
    return rech, stats


def print_summary(rech: pd.DataFrame, stats: dict[str, int]) -> None:
    """Print summary counts against reference figures."""
    print(f"Final rows: {stats['final_rows']:,} (expected: 12,985)")
    print(f"Exact duplicates removed: {stats['dupes_removed']} (expected: 60)")
    print(f"Orphan subscriber rows removed: {stats['orphans_removed']} (expected: 10)")
    print(f"Status strings normalised: {stats['status_changed']}")
    print(f"Amounts rebuilt: {stats['amounts_rebuilt']} (expected: 364)")

    print("\nStatus counts:")
    print(rech["status"].value_counts(dropna=False))

    success_total = pd.to_numeric(
        rech.loc[rech["status"] == "success", "amount_inr"], errors="coerce"
    ).sum()
    print(
        f"\nTotal amount_inr across success recharges: INR {success_total:,.0f} "
        "(expected: INR 6,457,573)"
    )


def save_outputs(clean_subs: pd.DataFrame, clean_rech: pd.DataFrame) -> None:
    """Save subscribers.csv, recharges.csv, and unchanged plans.csv to data/clean/."""
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    clean_subs.to_csv(CLEAN_SUBSCRIBERS_PATH, index=False)
    clean_rech.to_csv(CLEAN_RECHARGES_PATH, index=False)
    shutil.copy2(RAW_PLANS_PATH, CLEAN_PLANS_PATH)


def main() -> None:
    for path in (RAW_RECHARGES_PATH, RAW_PLANS_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required input file not found: {path}")

    clean_subs = load_cleaned_subscribers()
    raw_rech = pd.read_csv(RAW_RECHARGES_PATH, keep_default_na=False)

    clean_rech, stats = clean_recharges(raw_rech, clean_subs)
    print_summary(clean_rech, stats)
    save_outputs(clean_subs, clean_rech)
    print(f"\nSaved files to {CLEAN_DIR}/: subscribers.csv, recharges.csv, plans.csv")


if __name__ == "__main__":
    main()