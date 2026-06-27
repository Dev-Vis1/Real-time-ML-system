import json
from pathlib import Path

import numpy as np
import pandas as pd


FEATURES_PATH = Path("data/features/offline/transactions_features.parquet")
REPORT_PATH = Path("data/processed/validation_report.json")


REQUIRED_COLUMNS = [
    "transaction_id",
    "user_id",
    "merchant_id",
    "timestamp",
    "amount",
    "is_fraud",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "amount_log",
    "is_foreign_country",
]


def _collect_null_rate(df: pd.DataFrame) -> dict[str, float]:
    return {c: float(df[c].isna().mean()) for c in df.columns}


def _bounds_check(df: pd.DataFrame) -> dict[str, bool]:
    checks = {
        "hour_in_0_23": bool(df["hour_of_day"].between(0, 23).all()),
        "day_in_0_6": bool(df["day_of_week"].between(0, 6).all()),
        "is_weekend_binary": bool(df["is_weekend"].isin([0, 1]).all()),
        "is_fraud_binary": bool(df["is_fraud"].isin([0, 1]).all()),
        "non_negative_amount": bool((df["amount"] >= 0).all()),
        "finite_amount_log": bool(np.isfinite(df["amount_log"]).all()),
    }
    return checks


def validate() -> None:
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Feature dataset not found at {FEATURES_PATH}. Run build_features.py first."
        )

    df = pd.read_parquet(FEATURES_PATH)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    null_rate = _collect_null_rate(df)

    bounds = {}
    if not missing:
        bounds = _bounds_check(df)

    row_count = int(len(df))
    fraud_rate = float(df["is_fraud"].mean()) if "is_fraud" in df.columns else None
    duplicate_txn = (
        int(df["transaction_id"].duplicated().sum())
        if "transaction_id" in df.columns
        else None
    )

    quality_checks = {
        "has_rows": row_count > 0,
        "required_columns_present": len(missing) == 0,
        "null_rate_under_5pct": all(v <= 0.05 for v in null_rate.values()),
        "bounds_checks": all(bounds.values()) if bounds else False,
        "fraud_rate_between_0_and_0_2": (
            fraud_rate is not None and 0.0 < fraud_rate <= 0.2
        ),
        "transaction_id_duplicates_zero": (
            duplicate_txn is not None and duplicate_txn == 0
        ),
    }

    passed = all(quality_checks.values())

    report = {
        "passed": passed,
        "summary": {
            "rows": row_count,
            "columns": int(len(df.columns)),
            "fraud_rate": fraud_rate,
            "duplicate_transaction_ids": duplicate_txn,
        },
        "missing_columns": missing,
        "null_rate": null_rate,
        "bounds": bounds,
        "quality_checks": quality_checks,
    }

    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Validation {'PASSED' if passed else 'FAILED'}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    validate()
