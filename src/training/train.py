import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier


FEATURES_PATH = Path("data/features/offline/transactions_features.parquet")
MODEL_CONFIG_PATH = Path("configs/model_config.yaml")
ARTIFACT_DIR = Path("data/processed/model_artifacts")


#base columns to drop from features before training because they are not predictive or are target leakage
BASE_DROP_COLS = {
    "transaction_id",
    "timestamp",
    "is_fraud",
}


def _load_config() -> dict:
    with MODEL_CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_features() -> pd.DataFrame:
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Feature dataset not found at {FEATURES_PATH}. Run build_features.py first."
        )

    df = pd.read_parquet(FEATURES_PATH)
    max_rows_env = os.getenv("MAX_ROWS")
    if max_rows_env:
        df = df.head(int(max_rows_env)).copy()

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def _time_split(df: pd.DataFrame, train_ratio: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.sort_values("timestamp").reset_index(drop=True)
    split_idx = max(1, int(len(df) * train_ratio))
    train_df = df.iloc[:split_idx].copy()
    val_df = df.iloc[split_idx:].copy()

    if len(val_df) == 0:
        val_df = train_df.tail(max(1, len(train_df) // 5)).copy()

    return train_df, val_df


def _build_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    y = df["is_fraud"].astype(int)

    feature_cols = [c for c in df.columns if c not in BASE_DROP_COLS]
    x = df[feature_cols].copy()

    for c in ["user_id", "merchant_id", "merchant_category", "country", "user_home_country"]:
        if c in x.columns:
            x[c] = x[c].astype(str)

    x = pd.get_dummies(
        x,
        columns=[c for c in ["merchant_category", "country", "user_home_country"] if c in x.columns],
        dummy_na=True,
    )

    # user_id and merchant_id can explode feature space; hash for compactness.
    if "user_id" in x.columns:
        x["user_id_hash"] = x["user_id"].map(lambda v: hash(v) % 100_000).astype("int32")
        x = x.drop(columns=["user_id"])
    if "merchant_id" in x.columns:
        x["merchant_id_hash"] = x["merchant_id"].map(lambda v: hash(v) % 100_000).astype("int32")
        x = x.drop(columns=["merchant_id"])

    x = x.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return x, y


def _safe_roc_auc(y_true: pd.Series, y_prob: np.ndarray) -> float:
    if y_true.nunique() < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def train() -> None:
    config = _load_config()
    df = _load_features()

    train_df, val_df = _time_split(df)
    x_train_base, y_train = _build_feature_matrix(train_df)
    x_val_base, y_val = _build_feature_matrix(val_df)

    x_val_base = x_val_base.reindex(columns=x_train_base.columns, fill_value=0.0)

    if_cfg = config["isolation_forest"]
    xgb_cfg = config["xgboost"]
    threshold = float(config.get("threshold", {}).get("default", 0.5))

    iso_feature_cols = [c for c in x_train_base.columns if c.startswith(("amount", "tx_count_", "avg_amount_", "max_amount_", "std_amount_", "unique_", "hour_", "day_", "is_"))]
    if not iso_feature_cols:
        iso_feature_cols = list(x_train_base.columns)

    fit_x = x_train_base[iso_feature_cols]
    fit_y = y_train
    if bool(if_cfg.get("train_on_non_fraud_only", True)):
        normal_mask = fit_y == 0
        if normal_mask.any():
            fit_x = fit_x[normal_mask]

    iso = IsolationForest(
        n_estimators=int(if_cfg.get("n_estimators", 200)),
        max_samples=if_cfg.get("max_samples", "auto"),
        contamination=float(if_cfg.get("contamination", 0.015)),
        max_features=float(if_cfg.get("max_features", 1.0)),
        bootstrap=bool(if_cfg.get("bootstrap", False)),
        random_state=int(if_cfg.get("random_state", 42)),
        n_jobs=int(if_cfg.get("n_jobs", -1)),
    )
    iso.fit(fit_x)

    train_iso_score = iso.decision_function(x_train_base[iso_feature_cols])
    val_iso_score = iso.decision_function(x_val_base[iso_feature_cols])
    iso_thresh = float(if_cfg.get("score_threshold", -0.05))

    x_train = x_train_base.copy()
    x_val = x_val_base.copy()
    x_train["iso_forest_score"] = train_iso_score
    x_val["iso_forest_score"] = val_iso_score
    x_train["iso_forest_flag"] = (train_iso_score < iso_thresh).astype(int)
    x_val["iso_forest_flag"] = (val_iso_score < iso_thresh).astype(int)

    xgb = XGBClassifier(
        n_estimators=int(xgb_cfg.get("n_estimators", 500)),
        max_depth=int(xgb_cfg.get("max_depth", 6)),
        learning_rate=float(xgb_cfg.get("learning_rate", 0.05)),
        subsample=float(xgb_cfg.get("subsample", 0.8)),
        colsample_bytree=float(xgb_cfg.get("colsample_bytree", 0.8)),
        min_child_weight=float(xgb_cfg.get("min_child_weight", 5)),
        gamma=float(xgb_cfg.get("gamma", 0.1)),
        reg_alpha=float(xgb_cfg.get("reg_alpha", 0.1)),
        reg_lambda=float(xgb_cfg.get("reg_lambda", 1.0)),
        scale_pos_weight=float(xgb_cfg.get("scale_pos_weight", 66)),
        random_state=int(xgb_cfg.get("random_state", 42)),
        n_jobs=int(xgb_cfg.get("n_jobs", -1)),
        eval_metric=str(xgb_cfg.get("eval_metric", "aucpr")),
    )

    xgb.fit(x_train, y_train)
    val_prob = xgb.predict_proba(x_val)[:, 1]
    val_pred = (val_prob >= threshold).astype(int)

    metrics = {
        "average_precision": float(average_precision_score(y_val, val_prob)),
        "roc_auc": _safe_roc_auc(y_val, val_prob),
        "precision_at_threshold": float(precision_score(y_val, val_pred, zero_division=0)),
        "recall_at_threshold": float(recall_score(y_val, val_pred, zero_division=0)),
        "f1_at_threshold": float(f1_score(y_val, val_pred, zero_division=0)),
        "threshold": threshold,
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "positive_rate_train": float(y_train.mean()),
        "positive_rate_val": float(y_val.mean()),
    }

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(iso, ARTIFACT_DIR / "isolation_forest.joblib")
    joblib.dump(xgb, ARTIFACT_DIR / "xgboost_classifier.joblib")

    with (ARTIFACT_DIR / "feature_columns.json").open("w", encoding="utf-8") as f:
        json.dump({"columns": list(x_train.columns)}, f, indent=2)

    with (ARTIFACT_DIR / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with (ARTIFACT_DIR / "training_report.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "metrics": metrics,
                "model_config": config,
                "artifacts": {
                    "iso_model": str(ARTIFACT_DIR / "isolation_forest.joblib"),
                    "xgb_model": str(ARTIFACT_DIR / "xgboost_classifier.joblib"),
                },
            },
            f,
            indent=2,
        )

    _log_to_mlflow(config, metrics, xgb)

    print("Training complete")
    print(json.dumps(metrics, indent=2))
    print(f"Artifacts saved to: {ARTIFACT_DIR}")


def _log_to_mlflow(config: dict, metrics: dict, model: XGBClassifier) -> None:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")

    try:
        mlflow.set_tracking_uri(tracking_uri)
        exp_name = str(config.get("experiment", {}).get("name", "fraud-detection"))
        mlflow.set_experiment(exp_name)

        with mlflow.start_run(run_name="xgb_with_iso_stage"):
            tags = config.get("experiment", {}).get("tags", {})
            if tags:
                mlflow.set_tags({str(k): str(v) for k, v in tags.items()})

            mlflow.log_params({
                "if_n_estimators": config["isolation_forest"].get("n_estimators"),
                "if_contamination": config["isolation_forest"].get("contamination"),
                "xgb_n_estimators": config["xgboost"].get("n_estimators"),
                "xgb_max_depth": config["xgboost"].get("max_depth"),
                "xgb_learning_rate": config["xgboost"].get("learning_rate"),
            })
            mlflow.log_metrics(metrics)

            artifact_path = str(config.get("mlflow", {}).get("artifact_path", "model"))
            model_name = str(config.get("mlflow", {}).get("registered_model_name", "fraud-detector"))

            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path=artifact_path,
                registered_model_name=model_name,
            )
            mlflow.log_artifacts(str(ARTIFACT_DIR), artifact_path="local_artifacts")

    except Exception as exc:
        print(f"[warn] MLflow logging failed: {exc}")
        print("[warn] Training artifacts are still available locally.")


if __name__ == "__main__":
    train()
