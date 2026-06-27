import json
import os
from datetime import datetime
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import redis
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field
from prometheus_fastapi_instrumentator import Instrumentator


class Settings(BaseModel):
    redis_host: str = Field(default=os.getenv("REDIS_HOST", "localhost"))
    redis_port: int = Field(default=int(os.getenv("REDIS_PORT", "6379")))
    redis_db: int = Field(default=int(os.getenv("REDIS_DB", "0")))
    redis_password: str | None = Field(default=os.getenv("REDIS_PASSWORD"))

    mlflow_tracking_uri: str = Field(default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    model_name: str = Field(default=os.getenv("MODEL_NAME", "fraud-detector"))
    model_stage: str = Field(default=os.getenv("MODEL_STAGE", "Production"))
    suspicious_threshold: float = Field(default=float(os.getenv("SUSPICIOUS_THRESHOLD", "0.15")))
    red_alert_threshold: float = Field(default=float(os.getenv("RED_ALERT_THRESHOLD", "0.40")))
    model_feature_columns_path: str = Field(
        default=os.getenv("MODEL_FEATURE_COLUMNS_PATH", "/app/model_artifacts/feature_columns.json")
    )

    allow_heuristic_fallback: bool = Field(
        default=os.getenv("ALLOW_HEURISTIC_FALLBACK", "true").lower() == "true"
    )


class PredictRequest(BaseModel):
    user_id: str
    merchant_id: str
    amount: float = Field(gt=0)
    merchant_category: str
    country: str
    timestamp: datetime


class PredictResponse(BaseModel):
    score: float
    label: int
    risk_level: str
    model_source: str


settings = Settings()

app = FastAPI(title="Fraud Inference API", version="0.1.0")
Instrumentator().instrument(app).expose(app)

_redis_client: redis.Redis | None = None
_model: Any = None
_model_error: str | None = None
_model_uri: str | None = None
_model_feature_columns: list[str] | None = None


def _load_model() -> None:
    global _model, _model_error, _model_uri

    try:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        stage_uri = f"models:/{settings.model_name}/{settings.model_stage}"

        try:
            _model = mlflow.pyfunc.load_model(stage_uri)
            _model_uri = stage_uri
            _model_error = None
            _hydrate_model_feature_columns_from_model()
            return
        except Exception as stage_exc:
            client = MlflowClient()
            versions = client.search_model_versions(f"name='{settings.model_name}'")
            if not versions:
                raise RuntimeError(
                    f"No model versions found for '{settings.model_name}'. Stage load error: {stage_exc}"
                ) from stage_exc

            latest = sorted(versions, key=lambda v: int(v.version), reverse=True)[0]
            latest_uri = f"models:/{settings.model_name}/{latest.version}"
            _model = mlflow.pyfunc.load_model(latest_uri)
            _model_uri = latest_uri
            _model_error = None
            _hydrate_model_feature_columns_from_model()
    except Exception as exc:  # pragma: no cover - environment dependent
        _model = None
        _model_uri = None
        _model_error = str(exc)


def _connect_redis() -> None:
    global _redis_client

    try:
        _redis_client = redis.Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            db=settings.redis_db,
            password=settings.redis_password,
            decode_responses=True,
            socket_connect_timeout=1,
            socket_timeout=1,
        )
    except Exception:  # pragma: no cover - environment dependent
        _redis_client = None


def _load_feature_columns() -> None:
    global _model_feature_columns

    candidates = [
        settings.model_feature_columns_path,
        "data/processed/model_artifacts/feature_columns.json",
    ]
    for path in candidates:
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            cols = payload.get("columns", [])
            if isinstance(cols, list) and cols:
                _model_feature_columns = [str(c) for c in cols]
                return
        except Exception:
            continue

    _model_feature_columns = None


def _hydrate_model_feature_columns_from_model() -> None:
    global _model_feature_columns

    try:
        impl = getattr(_model, "_model_impl", None)
        sk_model = getattr(impl, "sklearn_model", None)
        if sk_model is None:
            return

        cols: list[str] | None = None
        if hasattr(sk_model, "get_booster"):
            booster = sk_model.get_booster()
            cols = booster.feature_names
        elif hasattr(sk_model, "feature_names_in_"):
            cols = list(sk_model.feature_names_in_)

        if cols:
            _model_feature_columns = [str(c) for c in cols]
    except Exception:
        return


@app.on_event("startup")
def startup() -> None:
    _connect_redis()
    _load_feature_columns()
    _load_model()


@app.get("/")
def root() -> dict[str, str]:
    return {"service": "fraud-inference-api", "status": "ok"}


@app.get("/ui", response_class=HTMLResponse)
def ui() -> str:
        return """
<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Fraud Detection UI</title>
    <style>
        :root {
            --bg-1: #f4f7fb;
            --bg-2: #e8eef8;
            --card: #ffffff;
            --text: #0b1f3a;
            --muted: #5f6f87;
            --primary: #0f62fe;
            --danger: #d32f2f;
            --ok: #1b8f4b;
            --border: #d8e1ef;
        }
        * { box-sizing: border-box; }
        body {
            margin: 0;
            font-family: "Segoe UI", Tahoma, Geneva, Verdana, sans-serif;
            color: var(--text);
            background: radial-gradient(circle at top right, var(--bg-2), var(--bg-1));
            min-height: 100vh;
            display: grid;
            place-items: center;
            padding: 24px;
        }
        .card {
            width: 100%;
            max-width: 880px;
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 16px;
            box-shadow: 0 20px 48px rgba(16, 24, 40, 0.12);
            overflow: hidden;
        }
        .header {
            padding: 24px;
            border-bottom: 1px solid var(--border);
            background: linear-gradient(135deg, #eef4ff, #ffffff);
        }
        .header h1 {
            margin: 0 0 8px;
            font-size: 1.6rem;
        }
        .header p {
            margin: 0;
            color: var(--muted);
        }
        form {
            padding: 24px;
            display: grid;
            gap: 14px;
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
        .full { grid-column: 1 / -1; }
        label {
            display: block;
            font-size: 0.9rem;
            margin-bottom: 6px;
            color: var(--muted);
        }
        input,
        select {
            width: 100%;
            padding: 10px 12px;
            border: 1px solid var(--border);
            border-radius: 10px;
            font-size: 0.95rem;
            outline: none;
            background: #fff;
        }
        input:focus,
        select:focus {
            border-color: var(--primary);
            box-shadow: 0 0 0 3px rgba(15, 98, 254, 0.15);
        }
        button {
            border: none;
            border-radius: 10px;
            padding: 12px 16px;
            font-size: 1rem;
            font-weight: 600;
            color: #fff;
            background: var(--primary);
            cursor: pointer;
        }
        .result {
            margin: 0 24px 24px;
            padding: 16px;
            border-radius: 12px;
            border: 1px solid var(--border);
            background: #f8fbff;
            display: none;
        }
        .result.show { display: block; }
        .risk {
            font-size: 1.2rem;
            font-weight: 700;
            margin-bottom: 6px;
        }
        .risk.ok { color: var(--ok); }
        .risk.danger { color: var(--danger); }
        .meta {
            color: var(--muted);
            font-size: 0.92rem;
        }
        @media (max-width: 760px) {
            form { grid-template-columns: 1fr; }
        }
    </style>
</head>
<body>
    <section class="card">
        <div class="header">
            <h1>Transaction Fraud Detector</h1>
            <p>Enter transaction details and score fraud risk with the deployed model.</p>
        </div>
        <form id="predict-form">
            <div>
                <label for="user_id">User ID</label>
                <input id="user_id" name="user_id" value="U00001" required />
            </div>
            <div>
                <label for="merchant_id">Merchant ID</label>
                <input id="merchant_id" name="merchant_id" value="M00042" required />
            </div>
            <div>
                <label for="amount">Amount</label>
                <input id="amount" name="amount" type="number" min="0.01" step="0.01" value="120.00" required />
            </div>
            <div>
                <label for="merchant_category">Merchant Category</label>
                <select id="merchant_category" name="merchant_category" required>
                    <option value="grocery" selected>Grocery</option>
                    <option value="electronics">Electronics</option>
                    <option value="restaurant">Restaurant</option>
                    <option value="travel">Travel</option>
                    <option value="fashion">Fashion</option>
                    <option value="others">Others</option>
                </select>
            </div>
            <div>
                <label for="country">Country</label>
                <select id="country" name="country" required>
                    <option value="US" selected>US</option>
                    <option value="GB">GB</option>
                    <option value="CA">CA</option>
                    <option value="AU">AU</option>
                    <option value="DE">DE</option>
                    <option value="OTHERS">Others</option>
                </select>
            </div>
            <div>
                <label for="timestamp">Timestamp</label>
                <input id="timestamp" name="timestamp" type="datetime-local" required />
            </div>
            <div class="full">
                <button type="submit">Detect Fraud</button>
            </div>
        </form>
        <div id="result" class="result">
            <div id="risk" class="risk"></div>
            <div id="details" class="meta"></div>
        </div>
    </section>

    <script>
        const form = document.getElementById("predict-form");
        const timestampInput = document.getElementById("timestamp");
        const resultBox = document.getElementById("result");
        const riskEl = document.getElementById("risk");
        const detailsEl = document.getElementById("details");

        const now = new Date();
        timestampInput.value = new Date(now.getTime() - now.getTimezoneOffset() * 60000)
            .toISOString()
            .slice(0, 16);

        form.addEventListener("submit", async (event) => {
            event.preventDefault();

            const payload = {
                user_id: form.user_id.value,
                merchant_id: form.merchant_id.value,
                amount: Number(form.amount.value),
                merchant_category: form.merchant_category.value,
                country: form.country.value,
                timestamp: new Date(form.timestamp.value).toISOString(),
            };

            try {
                const response = await fetch("/predict", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(payload),
                });

                if (!response.ok) {
                    const message = await response.text();
                    throw new Error(message || "Prediction request failed");
                }

                const data = await response.json();
                const scorePct = (Number(data.score) * 100).toFixed(2);
                const level = String(data.risk_level || "likely_legitimate");

                if (level === "red_alert") {
                    riskEl.className = "risk danger";
                    riskEl.textContent = "Red alert";
                } else if (level === "suspicious") {
                    riskEl.className = "risk danger";
                    riskEl.textContent = "Suspicious";
                } else {
                    riskEl.className = "risk ok";
                    riskEl.textContent = "Likely legitimate";
                }

                detailsEl.textContent =
                    "Risk score: " + scorePct + "% | Risk level: " + level + " | Source: " + data.model_source;
                resultBox.classList.add("show");
            } catch (error) {
                riskEl.className = "risk danger";
                riskEl.textContent = "Prediction failed";
                detailsEl.textContent = String(error);
                resultBox.classList.add("show");
            }
        });
    </script>
</body>
</html>
"""


@app.get("/health/live")
def live() -> dict[str, str]:
    return {"status": "alive"}


@app.get("/health/ready")
def ready() -> dict[str, Any]:
    redis_ok = False
    if _redis_client is not None:
        try:
            redis_ok = bool(_redis_client.ping())
        except Exception:  # pragma: no cover - environment dependent
            redis_ok = False

    model_ok = _model is not None or settings.allow_heuristic_fallback
    ready_now = redis_ok and model_ok

    payload = {
        "ready": ready_now,
        "redis": redis_ok,
        "model_loaded": _model is not None,
        "model_uri": _model_uri,
        "heuristic_fallback": settings.allow_heuristic_fallback,
        "model_error": _model_error,
    }

    if not ready_now:
        raise HTTPException(status_code=503, detail=payload)

    return payload


def _read_online_features(user_id: str) -> dict[str, float]:
    if _redis_client is None:
        return {}

    key = f"user_features:{user_id}:24h"
    raw = _redis_client.get(key)
    if not raw:
        return {}

    try:
        decoded = json.loads(raw)
        return {k: float(v) for k, v in decoded.items() if v is not None}
    except Exception:
        return {}


def _heuristic_score(request: PredictRequest, features: dict[str, float]) -> float:
    score = 0.1

    if request.amount > 600:
        score += 0.35

    if request.country not in {"US", "GB", "CA", "AU", "DE"}:
        score += 0.2

    if request.timestamp.hour <= 4:
        score += 0.15

    tx_count = features.get("tx_count", 0)
    if tx_count >= 20:
        score += 0.2

    return max(0.0, min(score, 0.99))


def _risk_band(score: float) -> tuple[int, str]:
    if score >= settings.red_alert_threshold:
        return 1, "red_alert"
    if score >= settings.suspicious_threshold:
        return 1, "suspicious"
    return 0, "likely_legitimate"


def _prepare_model_features(row: dict[str, Any]) -> pd.DataFrame:
    ts = row.get("timestamp")
    hour = int(row.get("hour_of_day", 0))
    day_of_week = int(getattr(ts, "weekday", lambda: 0)()) if ts is not None else 0
    amount = float(row.get("amount", 0.0))
    country = str(row.get("country", ""))
    user_home_country = str(row.get("user_home_country", country))

    row.setdefault("day_of_week", day_of_week)
    row.setdefault("is_weekend", int(day_of_week >= 5))
    row.setdefault("amount_log", float(np.log1p(amount)))
    row.setdefault("is_foreign_country", int(country != user_home_country))
    row.setdefault("iso_forest_score", 0.0)
    row.setdefault("iso_forest_flag", 0)

    x = pd.DataFrame([row]).copy()

    if "timestamp" in x.columns:
        x = x.drop(columns=["timestamp"])

    for c in ["user_id", "merchant_id", "merchant_category", "country", "user_home_country"]:
        if c in x.columns:
            x[c] = x[c].astype(str)

    x = pd.get_dummies(
        x,
        columns=[c for c in ["merchant_category", "country", "user_home_country"] if c in x.columns],
        dummy_na=True,
    )

    if "user_id" in x.columns:
        x["user_id_hash"] = x["user_id"].map(lambda v: hash(v) % 100_000).astype("int32")
        x = x.drop(columns=["user_id"])
    if "merchant_id" in x.columns:
        x["merchant_id_hash"] = x["merchant_id"].map(lambda v: hash(v) % 100_000).astype("int32")
        x = x.drop(columns=["merchant_id"])

    x = x.replace([float("inf"), float("-inf")], pd.NA).fillna(0.0)

    if _model_feature_columns:
        x = x.reindex(columns=_model_feature_columns, fill_value=0.0)

    return x


def _normalize_merchant_category(value: str) -> str:
    raw = (value or "").strip().lower()
    aliases = {
        "restaurant": "restaurants",
        "fashion": "clothing",
        "others": "utilities",
    }
    return aliases.get(raw, raw)


def _normalize_country(value: str) -> str:
    raw = (value or "").strip().upper()
    if raw == "OTHERS":
        return "ZZ"
    return raw


def _predict_score_from_model(x: pd.DataFrame) -> float:
    impl = getattr(_model, "_model_impl", None)
    sk_model = getattr(impl, "sklearn_model", None)

    if sk_model is not None and hasattr(sk_model, "predict_proba"):
        proba = sk_model.predict_proba(x)
        return float(proba[0][1])

    scored = _model.predict(x)
    return float(scored[0])


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    online_features = _read_online_features(payload.user_id)
    merchant_category = _normalize_merchant_category(payload.merchant_category)
    country = _normalize_country(payload.country)

    row = {
        "user_id": payload.user_id,
        "merchant_id": payload.merchant_id,
        "amount": payload.amount,
        "merchant_category": merchant_category,
        "country": country,
        "user_home_country": country,
        "timestamp": payload.timestamp,
        "hour_of_day": payload.timestamp.hour,
        **online_features,
    }

    if _model is not None:
        try:
            prepared = _prepare_model_features(row)
            score = _predict_score_from_model(prepared)
            score = max(0.0, min(score, 1.0))
            label, risk_level = _risk_band(score)
            return PredictResponse(score=score, label=label, risk_level=risk_level, model_source="mlflow")
        except Exception as exc:
            if not settings.allow_heuristic_fallback:
                raise HTTPException(status_code=500, detail=f"Model inference failed: {exc}") from exc

    if settings.allow_heuristic_fallback:
        score = _heuristic_score(payload, online_features)
        label, risk_level = _risk_band(score)
        return PredictResponse(score=score, label=label, risk_level=risk_level, model_source="heuristic")

    raise HTTPException(status_code=503, detail="Model unavailable and fallback disabled")
