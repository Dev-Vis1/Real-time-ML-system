import json
import os
from pathlib import Path

import pandas as pd
import redis
from redis.exceptions import ConnectionError as RedisConnectionError
import yaml


FEATURES_PATH = Path("data/features/offline/transactions_features.parquet")
FEATURE_CONFIG_PATH = Path("configs/feature_config.yaml")


def _load_config() -> dict:
    with FEATURE_CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _latest_user_rows(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    return df.groupby("user_id", as_index=False).tail(1).reset_index(drop=True)


def _build_payload(row: pd.Series, agg_names: list[str], window: str) -> dict[str, float | str]:
    payload: dict[str, float | str] = {}
    for name in agg_names:
        col = f"{name}_{window}"
        value = row.get(col, 0.0)
        payload[name] = float(value) if pd.notna(value) else 0.0

    payload["feature_timestamp"] = row["timestamp"].isoformat()
    return payload


def push_features_online() -> None:
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Feature dataset not found at {FEATURES_PATH}. Run build_features.py first."
        )

    config = _load_config()
    redis_cfg = config.get("redis", {})
    user_feature_cfg = config.get("user_features", {})

    key_prefix = str(redis_cfg.get("key_prefix", "user_features"))
    ttl_seconds = int(redis_cfg.get("ttl_seconds", 86400))

    windows = user_feature_cfg.get("windows", ["24h"])
    default_window = "24h" if "24h" in windows else windows[0]
    target_window = os.getenv("PUSH_WINDOW", default_window)

    if target_window not in windows:
        raise ValueError(
            f"PUSH_WINDOW={target_window} is not in configured windows: {windows}"
        )

    agg_names = [a["name"] for a in user_feature_cfg.get("aggregations", []) if "name" in a]
    if not agg_names:
        raise ValueError("No user feature aggregations configured.")

    df = pd.read_parquet(FEATURES_PATH)
    if "user_id" not in df.columns:
        raise ValueError("Feature dataset must contain user_id column.")

    max_rows_env = os.getenv("MAX_ROWS")
    if max_rows_env:
        df = df.head(int(max_rows_env)).copy()

    latest = _latest_user_rows(df)

    redis_host = os.getenv("REDIS_HOST", "localhost")
    redis_port = int(os.getenv("REDIS_PORT", "6379"))
    redis_db = int(os.getenv("REDIS_DB", "0"))
    redis_password = os.getenv("REDIS_PASSWORD")

    dry_run = os.getenv("DRY_RUN", "false").lower() == "true"

    client: redis.Redis | None = None
    if not dry_run:
        client = redis.Redis(
            host=redis_host,
            port=redis_port,
            db=redis_db,
            password=redis_password,
            decode_responses=True,
            socket_connect_timeout=3,
            socket_timeout=3,
        )
        try:
            client.ping()
        except RedisConnectionError as exc:
            raise RuntimeError(
                "Unable to connect to Redis. Start Redis or set DRY_RUN=true for payload validation. "
                f"Target: {redis_host}:{redis_port}/{redis_db}"
            ) from exc

    pushed = 0
    sample_key = None
    sample_payload = None

    for _, row in latest.iterrows():
        user_id = str(row["user_id"])
        key = f"{key_prefix}:{user_id}:{target_window}"
        payload = _build_payload(row, agg_names, target_window)

        if dry_run:
            if sample_key is None:
                sample_key = key
                sample_payload = payload
        else:
            assert client is not None
            client.setex(key, ttl_seconds, json.dumps(payload))

        pushed += 1

    print(f"Mode: {'DRY_RUN' if dry_run else 'PUBLISH'}")
    print(f"Window: {target_window}")
    print(f"Users processed: {pushed}")
    print(f"TTL seconds: {ttl_seconds}")

    if sample_key is not None and sample_payload is not None:
        print("Sample payload:")
        print(sample_key)
        print(json.dumps(sample_payload, indent=2))


if __name__ == "__main__":
    push_features_online()
