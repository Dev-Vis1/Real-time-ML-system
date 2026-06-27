import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


FEATURES_PATH = Path("data/features/offline/transactions_features.parquet")
TRAINING_REPORT_PATH = Path("data/processed/model_artifacts/training_report.json")
OUTPUT_PATH = Path("data/processed/monitoring_report.json")
MODEL_CONFIG_PATH = Path("configs/model_config.yaml")


KEY_FEATURES = [
    "amount",
    "amount_log",
    "hour_of_day",
    "day_of_week",
    "tx_count_1h",
    "tx_count_24h",
    "tx_count_7d",
    "avg_amount_1h",
    "avg_amount_24h",
    "avg_amount_7d",
    "is_foreign_country",
    "is_weekend",
]


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _summary(df: pd.DataFrame) -> dict:
    summary = {
        "rows": int(len(df)),
        "fraud_rate": float(df["is_fraud"].mean()) if "is_fraud" in df.columns else None,
        "null_rate": {c: float(df[c].isna().mean()) for c in df.columns},
    }

    numeric_cols = [c for c in KEY_FEATURES if c in df.columns]
    feature_stats = {}
    for col in numeric_cols:
        series = pd.to_numeric(df[col], errors="coerce")
        feature_stats[col] = {
            "mean": float(series.mean()),
            "std": float(series.std(ddof=0)),
            "p05": float(series.quantile(0.05)),
            "p95": float(series.quantile(0.95)),
        }

    summary["feature_stats"] = feature_stats
    return summary


def _load_training_metrics() -> dict:
    if not TRAINING_REPORT_PATH.exists():
        return {}
    with TRAINING_REPORT_PATH.open("r", encoding="utf-8") as f:
        return json.load(f).get("metrics", {})


def _load_feature_data() -> pd.DataFrame:
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Feature dataset not found at {FEATURES_PATH}. Run build_features.py first."
        )
    return pd.read_parquet(FEATURES_PATH)


def generate_monitoring_report() -> None:
    model_cfg = _load_yaml(MODEL_CONFIG_PATH)
    df = _load_feature_data()
    metrics = _load_training_metrics()
    summary = _summary(df)

    thresholds = model_cfg.get("mlflow", {}).get("promotion_thresholds", {})
    performance_checks = {
        "avg_precision_above_threshold": (
            metrics.get("average_precision", 0.0) >= float(thresholds.get("precision_recall_auc", 0.0))
        ),
        "f1_above_threshold": (
            metrics.get("f1_at_threshold", 0.0) >= float(thresholds.get("f1_score", 0.0))
        ),
    }

    current = {
        "summary": summary,
        "training_metrics": metrics,
        "thresholds": thresholds,
        "checks": performance_checks,
        "passed": all(performance_checks.values()),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(current, f, indent=2)

    print(f"Monitoring report written to {OUTPUT_PATH}")
    print(json.dumps(current["checks"], indent=2))


if __name__ == "__main__":
    generate_monitoring_report()
