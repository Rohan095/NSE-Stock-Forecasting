from __future__ import annotations

import os
from datetime import datetime, timezone
from time import monotonic
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from inference import TICKERS, load_artifacts, missing_artifacts, predict

# ibm3wO94lucLj6l4IXiDqBobcZil9BzC-gR9lC2N6Vo
app = FastAPI(
    title="NSE Stock Prediction API",
    description="Inference API for pretrained NSE stock direction predictions.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET"],
    allow_headers=["*"],
)

_BATCH_CACHE: dict[str, Any] = {"expires_at": 0.0, "payload": None}
API_KEY_ENV = "PREDICTION_API_KEY"


class HealthResponse(BaseModel):
    status: str
    artifacts_ready: bool
    missing_artifacts: list[str]
    tickers: int
    timestamp: str


class PredictionResponse(BaseModel):
    ticker: str
    generated_at: str
    predictions: dict[str, dict[str, Any]]


class BatchPredictionResponse(BaseModel):
    generated_at: str
    count: int
    results: dict[str, dict[str, Any]]
    errors: dict[str, str] = Field(default_factory=dict)


class SimplePredictRequest(BaseModel):
    api_key: str
    ticker: str


class SimplePredictAllRequest(BaseModel):
    api_key: str
    refresh: bool = False


class SimplePredictionResponse(BaseModel):
    ok: bool
    ticker: str
    result: dict[str, dict[str, Any]]


class SimpleBatchPredictionResponse(BaseModel):
    ok: bool
    count: int
    results: dict[str, dict[str, Any]]
    errors: dict[str, str] = Field(default_factory=dict)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalise_ticker(ticker: str) -> str:
    ticker = ticker.strip().upper()
    if not ticker:
        raise HTTPException(status_code=400, detail="Ticker cannot be empty.")
    return ticker


def require_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None),
) -> None:
    expected = os.environ.get(API_KEY_ENV)
    if not expected:
        raise HTTPException(
            status_code=503,
            detail=f"API key auth is not configured. Set {API_KEY_ENV} on the server.",
        )

    bearer_token = None
    if authorization and authorization.lower().startswith("bearer "):
        bearer_token = authorization.split(" ", 1)[1].strip()

    supplied = x_api_key or bearer_token
    if supplied != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


def validate_api_key(api_key: str) -> None:
    expected = os.environ.get(API_KEY_ENV)
    if not expected:
        raise HTTPException(
            status_code=503,
            detail=f"API key auth is not configured. Set {API_KEY_ENV} on the server.",
        )
    if api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid API key.")


@app.get("/", response_model=HealthResponse)
def root() -> HealthResponse:
    return health()


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    missing = missing_artifacts()
    status = "ok" if not missing else "missing_artifacts"
    return HealthResponse(
        status=status,
        artifacts_ready=not missing,
        missing_artifacts=missing,
        tickers=len(TICKERS),
        timestamp=_utc_now(),
    )


@app.get("/predict/{ticker}", response_model=PredictionResponse)
def predict_ticker(ticker: str, _: None = Depends(require_api_key)) -> PredictionResponse:
    missing = missing_artifacts()
    if missing:
        raise HTTPException(
            status_code=503,
            detail={"message": "Model artifacts are missing.", "missing_artifacts": missing},
        )

    ticker = _normalise_ticker(ticker)
    try:
        result = predict(ticker)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    return PredictionResponse(ticker=ticker, generated_at=_utc_now(), predictions=result)


@app.get("/predict", response_model=PredictionResponse)
def predict_ticker_query(
    ticker: str = Query(..., description="Yahoo Finance ticker, e.g. TCS.NS"),
    _: None = Depends(require_api_key),
) -> PredictionResponse:
    return predict_ticker(ticker)


@app.get("/predict-all", response_model=BatchPredictionResponse)
def predict_all_tickers(
    refresh: bool = Query(False, description="Ignore cached batch predictions."),
    cache_seconds: int = Query(900, ge=0, le=86400, description="Batch cache TTL in seconds."),
    _: None = Depends(require_api_key),
) -> BatchPredictionResponse:
    missing = missing_artifacts()
    if missing:
        raise HTTPException(
            status_code=503,
            detail={"message": "Model artifacts are missing.", "missing_artifacts": missing},
        )

    now = monotonic()
    if not refresh and _BATCH_CACHE["payload"] is not None and now < _BATCH_CACHE["expires_at"]:
        return _BATCH_CACHE["payload"]

    load_artifacts()
    results: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}

    for ticker in TICKERS:
        try:
            results[ticker] = predict(ticker)
        except Exception as exc:
            errors[ticker] = f"{type(exc).__name__}: {exc}"

    payload = BatchPredictionResponse(
        generated_at=_utc_now(),
        count=len(results),
        results=results,
        errors=errors,
    )
    _BATCH_CACHE["payload"] = payload
    _BATCH_CACHE["expires_at"] = now + cache_seconds
    return payload


@app.get("/tickers")
def list_tickers() -> dict[str, list[str]]:
    return {"tickers": TICKERS}


@app.post("/simple/predict", response_model=SimplePredictionResponse)
def simple_predict(body: SimplePredictRequest) -> SimplePredictionResponse:
    validate_api_key(body.api_key)
    ticker = _normalise_ticker(body.ticker)
    try:
        result = predict(ticker)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc
    return SimplePredictionResponse(ok=True, ticker=ticker, result=result)


@app.post("/simple/predict-all", response_model=SimpleBatchPredictionResponse)
def simple_predict_all(body: SimplePredictAllRequest) -> SimpleBatchPredictionResponse:
    validate_api_key(body.api_key)
    payload = predict_all_tickers(refresh=body.refresh, cache_seconds=900, _=None)
    return SimpleBatchPredictionResponse(
        ok=True,
        count=payload.count,
        results=payload.results,
        errors=payload.errors,
    )
