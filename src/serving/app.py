import json
import os
from datetime import datetime
from typing import Any

import mlflow
import pandas as pd
import redis
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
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
    model_source: str


settings = Settings()

app = FastAPI(title="Fraud Inference API", version="0.1.0")
Instrumentator().instrument(app).expose(app)

_redis_client: redis.Redis | None = None
_model: Any = None
_model_error: str | None = None


def _load_model() -> None:
    global _model, _model_error

    try:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        model_uri = f"models:/{settings.model_name}/{settings.model_stage}"
        _model = mlflow.pyfunc.load_model(model_uri)
        _model_error = None
    except Exception as exc:  # pragma: no cover - environment dependent
        _model = None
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


@app.on_event("startup")
def startup() -> None:
    _connect_redis()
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
                const isFraud = Number(data.label) === 1;

                riskEl.className = "risk " + (isFraud ? "danger" : "ok");
                riskEl.textContent = isFraud ? "Fraud detected" : "Likely legitimate";
                detailsEl.textContent =
                    "Risk score: " + scorePct + "% | Label: " + data.label + " | Source: " + data.model_source;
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


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    online_features = _read_online_features(payload.user_id)

    row = {
        "user_id": payload.user_id,
        "merchant_id": payload.merchant_id,
        "amount": payload.amount,
        "merchant_category": payload.merchant_category,
        "country": payload.country,
        "hour_of_day": payload.timestamp.hour,
        **online_features,
    }

    if _model is not None:
        try:
            scored = _model.predict(pd.DataFrame([row]))
            score = float(scored[0])
            score = max(0.0, min(score, 1.0))
            return PredictResponse(score=score, label=int(score >= 0.5), model_source="mlflow")
        except Exception as exc:
            if not settings.allow_heuristic_fallback:
                raise HTTPException(status_code=500, detail=f"Model inference failed: {exc}") from exc

    if settings.allow_heuristic_fallback:
        score = _heuristic_score(payload, online_features)
        return PredictResponse(score=score, label=int(score >= 0.5), model_source="heuristic")

    raise HTTPException(status_code=503, detail="Model unavailable and fallback disabled")
