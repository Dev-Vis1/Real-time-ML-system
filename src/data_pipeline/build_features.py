import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


RAW_PATH = Path("data/raw/transactions.parquet")
OUTPUT_DIR = Path("data/features/offline")
OUTPUT_PATH = OUTPUT_DIR / "transactions_features.parquet"
FEATURE_CONFIG_PATH = Path("configs/feature_config.yaml")


def _load_config() -> dict:
    with FEATURE_CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _validate_schema(df: pd.DataFrame, config: dict) -> None:
    required = set(config.get("raw_schema", {}).keys())
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required raw columns: {missing}")


def _compute_user_home_country(df: pd.DataFrame) -> pd.Series:
    def _mode_or_first(series: pd.Series) -> str:
        mode = series.mode(dropna=True)
        if not mode.empty:
            return str(mode.iloc[0])
        return str(series.iloc[0]) if len(series) else "US"

    return df.groupby("user_id", sort=False)["country"].transform(_mode_or_first)


def _window_features_for_user(g: pd.DataFrame, windows: list[str]) -> pd.DataFrame:
    g = g.sort_values("timestamp").copy()
    g["merchant_code"] = pd.factorize(g["merchant_id"])[0].astype("float64")
    g["country_code"] = pd.factorize(g["country"])[0].astype("float64")
    g_indexed = g.set_index("timestamp")

    for win in windows:
        roll = g_indexed.rolling(win, closed="left")
        g[f"tx_count_{win}"] = roll["transaction_id"].count().to_numpy()
        g[f"avg_amount_{win}"] = roll["amount"].mean().to_numpy()
        g[f"max_amount_{win}"] = roll["amount"].max().to_numpy()
        g[f"std_amount_{win}"] = roll["amount"].std().to_numpy()
        g[f"unique_merchants_{win}"] = roll["merchant_code"].apply(
            lambda a: float(np.unique(a[~np.isnan(a)]).size), raw=True
        ).to_numpy()
        g[f"unique_countries_{win}"] = roll["country_code"].apply(
            lambda a: float(np.unique(a[~np.isnan(a)]).size), raw=True
        ).to_numpy()

    g = g.drop(columns=["merchant_code", "country_code"])
    return g


def build_features() -> None:
    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {RAW_PATH}. Run generate_data.py first."
        )

    config = _load_config()
    windows = config.get("user_features", {}).get("windows", ["24h"])

    df = pd.read_parquet(RAW_PATH)
    _validate_schema(df, config)

    max_rows_env = os.getenv("MAX_ROWS")
    if max_rows_env:
        df = df.head(int(max_rows_env)).copy()

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

    df["hour_of_day"] = df["timestamp"].dt.hour.astype("int16")
    df["day_of_week"] = df["timestamp"].dt.dayofweek.astype("int16")
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype("int8")
    df["amount_log"] = np.log1p(df["amount"].clip(lower=0.0))

    df["user_home_country"] = _compute_user_home_country(df)
    df["is_foreign_country"] = (df["country"] != df["user_home_country"]).astype("int8")

    featured_parts = []
    for user_id, user_df in df.groupby("user_id", sort=False):
        part = _window_features_for_user(user_df, windows)
        part["user_id"] = user_id
        featured_parts.append(part)

    featured = pd.concat(featured_parts, ignore_index=True)

    fill_cols = [c for c in featured.columns if c.startswith(("tx_count_", "unique_", "avg_amount_", "max_amount_", "std_amount_"))]
    for col in fill_cols:
        featured[col] = featured[col].fillna(0.0)

    featured["is_fraud"] = featured["is_fraud"].astype("int8")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    featured.to_parquet(OUTPUT_PATH, index=False)

    manifest = {
        "rows": int(len(featured)),
        "columns": list(featured.columns),
        "output_path": str(OUTPUT_PATH),
    }
    with (OUTPUT_DIR / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Built features: {len(featured):,} rows")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    build_features()
