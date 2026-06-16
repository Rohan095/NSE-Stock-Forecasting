from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yfinance as yf


SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = Path("models")

sector_map = {
    "TCS.NS": "Tech",
    "INFY.NS": "Tech",
    "HCLTECH.NS": "Tech",
    "WIPRO.NS": "Tech",
    "HDFCBANK.NS": "Finance",
    "ICICIBANK.NS": "Finance",
    "SBIN.NS": "Finance",
    "KOTAKBANK.NS": "Finance",
    "RELIANCE.NS": "Energy",
    "NTPC.NS": "Energy",
    "ONGC.NS": "Energy",
    "SUNPHARMA.NS": "Pharma",
    "CIPLA.NS": "Pharma",
    "DRREDDY.NS": "Pharma",
    "HINDUNILVR.NS": "Consumer",
    "ITC.NS": "Consumer",
    "ASIANPAINT.NS": "Consumer",
    "LT.NS": "Industrial",
    "ULTRACEMCO.NS": "Industrial",
    "TATASTEEL.NS": "Industrial",
}
TICKERS = list(sector_map.keys())

MACRO_TICKERS = {
    "^NSEI": "nifty50",
    "^INDIAVIX": "india_vix",
    "USDINR=X": "usdinr",
    "BZ=F": "brent_crude",
}

TCN_FEATURES = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "log_return",
    "hl_range",
    "oc_return",
    "volume_change",
    "ema12",
    "ema26",
    "price_sma20",
    "price_sma50",
    "mom21",
    "mom63",
    "mom126",
    "vol21",
    "vol63",
    "atr_pct",
]

STOCK_FEATURES = [
    "price_sma20",
    "price_sma50",
    "mom21",
    "mom63",
    "mom126",
    "vol21",
    "vol63",
    "atr_pct",
    "rsi14",
    "macd_signal",
    "bb_pos",
    "ret5",
    "ret10",
    "vol10",
    "cross_zscore",
]

MACRO_FEATURES = [
    "nifty_ret21",
    "nifty_ret63",
    "nifty_above_sma50",
    "vix_level",
    "vix_change21",
    "usdinr_ret21",
    "usdinr_ret63",
    "nifty_vol_regime",
    "sector_rank",
    "nifty_ret126",
    "vix_avg63",
    "oil_ret21",
    "oil_ret63",
]

SECTOR_OIL_WEIGHT = {
    "Energy": 1.00,
    "Industrial": 0.50,
    "Consumer": 0.50,
    "Pharma": 0.25,
    "Finance": 0.15,
    "Tech": 0.05,
}

_QUANT_BASE = [
    "vol21",
    "vol63",
    "atr_pct",
    "bb_pos",
    "rsi14",
    "cross_zscore",
    "sector_rank",
    "nifty_ret21",
    "nifty_ret63",
    "nifty_above_sma50",
    "vix_level",
    "vix_change21",
    "nifty_vol_regime",
    "pos_52w",
    "vol_price_div",
    "oil_impact_21",
    "oil_vol_adj",
]
QUANT_FEATURES_R21 = ["mom21", "ret5", "ret10", "macd_signal", "price_sma20"] + _QUANT_BASE
QUANT_FEATURES_R63 = [
    "mom63",
    "mom21",
    "macd_signal",
    "price_sma20",
    "price_sma50",
    "usdinr_ret21",
] + _QUANT_BASE
QUANT_FEATURES_R126 = [
    "mom126",
    "mom63",
    "mom21",
    "price_sma50",
    "usdinr_ret63",
    "earnings_sin",
    "earnings_cos",
    "is_results_season",
    "hist_earn_vol",
    "fy_sin",
    "fy_cos",
    "is_budget_month",
    "quarter_end_proximity",
    "mean_reversion_2y",
    "sector_rank_126",
    "nifty_ret126",
    "vix_avg63",
    "oil_impact_126",
] + _QUANT_BASE

TARGETS = ["r21", "r63", "r126"]
HORIZON_MAP = {"r21": 21, "r63": 63, "r126": 126}
HORIZON_VOL_SCALE = {"r21": 1.0, "r63": np.sqrt(63 / 21), "r126": np.sqrt(126 / 21)}
QUANT_FEATURES_MAP = {
    "r21": QUANT_FEATURES_R21,
    "r63": QUANT_FEATURES_R63,
    "r126": QUANT_FEATURES_R126,
}
SEQ_LEN = 63

TFORMER_CFG = dict(
    n_features=len(TCN_FEATURES),
    d_model=64,
    n_heads=4,
    n_layers=2,
    d_ff=256,
    dropout=0.3,
    seq_len=SEQ_LEN,
    n_targets=3,
)

REQUIRED_ARTIFACTS = [
    "transformer_v4e_best.pt",
    "scaler_v4.pkl",
    "ensemble_weights_v4.pkl",
    "cqr_offsets_v4b.pkl",
    "lgbm_clf_r21_v4.pkl",
    "lgbm_clf_r63_v4.pkl",
    "lgbm_clf_r126_v4.pkl",
    "lgbm_mac_r21_v4.pkl",
    "lgbm_mac_r63_v4.pkl",
    "lgbm_mac_r126_v4.pkl",
    "lgbm_q10_r21_v4e.pkl",
    "lgbm_q10_r63_v4e.pkl",
    "lgbm_q10_r126_v4e.pkl",
    "lgbm_q50_r21_v4e.pkl",
    "lgbm_q50_r63_v4e.pkl",
    "lgbm_q50_r126_v4e.pkl",
    "lgbm_q90_r21_v4e.pkl",
    "lgbm_q90_r63_v4e.pkl",
    "lgbm_q90_r126_v4e.pkl",
]


class LearnablePositionalEncoding(nn.Module):
    def __init__(self, seq_len, d_model, dropout=0.1):
        super().__init__()
        self.pe = nn.Embedding(seq_len, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device)
        return self.drop(x + self.pe(positions))


class CausalTransformerEncoder(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, n_layers, dropout):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

    def forward(self, x):
        size = x.size(1)
        mask = torch.triu(torch.full((size, size), float("-inf"), device=x.device), diagonal=1)
        return self.encoder(x, mask=mask)


class TemporalTransformer(nn.Module):
    def __init__(self, n_features, d_model, n_heads, n_layers, d_ff, dropout, seq_len, n_targets):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_enc = LearnablePositionalEncoding(seq_len, d_model, dropout)
        self.encoder = CausalTransformerEncoder(d_model, n_heads, d_ff, n_layers, dropout)
        self.norm = nn.LayerNorm(d_model)
        self.cls_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, n_targets),
        )

    def forward(self, x):
        z = self.pos_enc(self.input_proj(x))
        z = self.encoder(z)
        z = self.norm(z[:, -1, :])
        return self.cls_head(z)

    def embed(self, x):
        z = self.pos_enc(self.input_proj(x))
        z = self.encoder(z)
        return self.norm(z[:, -1, :])


def missing_artifacts() -> list[str]:
    return [name for name in REQUIRED_ARTIFACTS if not (MODEL_DIR / name).exists()]


def _download_close_series(ticker: str, start: str, end: str) -> pd.Series | None:
    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw.columns = raw.columns.str.lower()
    return raw["close"]


def download_macro_data(start: str, end: str) -> pd.DataFrame:
    frames = {}
    for yf_ticker, name in MACRO_TICKERS.items():
        series = _download_close_series(yf_ticker, start, end)
        if series is not None:
            frames[name] = series.rename(name)
    if set(frames) != set(MACRO_TICKERS.values()):
        missing = sorted(set(MACRO_TICKERS.values()) - set(frames))
        raise RuntimeError(f"Could not download macro data for: {', '.join(missing)}")
    macro = pd.concat(frames.values(), axis=1)
    macro.index = pd.to_datetime(macro.index)
    macro.index.name = "date"
    return macro.sort_index().ffill()


def build_macro_features(df_macro: pd.DataFrame) -> pd.DataFrame:
    m = df_macro.copy()
    nifty = m["nifty50"]
    m["nifty_ret21"] = np.log(nifty / nifty.shift(21))
    m["nifty_ret63"] = np.log(nifty / nifty.shift(63))
    m["nifty_above_sma50"] = (nifty > nifty.rolling(50).mean()).astype(float)
    vix = m["india_vix"]
    m["vix_level"] = vix
    m["vix_change21"] = vix.pct_change(21)
    nifty_vol = np.log(nifty / nifty.shift(1)).rolling(63).std()
    q33 = nifty_vol.rolling(252).quantile(0.33)
    q66 = nifty_vol.rolling(252).quantile(0.66)
    m["nifty_vol_regime"] = np.where(nifty_vol < q33, 0, np.where(nifty_vol < q66, 1, 2)).astype(float)
    fx = m["usdinr"]
    m["usdinr_ret21"] = np.log(fx / fx.shift(21))
    m["usdinr_ret63"] = np.log(fx / fx.shift(63))
    m["nifty_ret126"] = np.log(nifty / nifty.shift(126))
    m["vix_avg63"] = m["india_vix"].rolling(63).mean()
    oil = m["brent_crude"]
    m["oil_ret21"] = np.log(oil / oil.shift(21))
    m["oil_ret63"] = np.log(oil / oil.shift(63))
    m["oil_ret126"] = np.log(oil / oil.shift(126))
    m["oil_vol21"] = np.log(oil / oil.shift(1)).rolling(21).std()
    m["oil_above_sma50"] = (oil > oil.rolling(50).mean()).astype(float)
    cols = [
        "nifty_ret21",
        "nifty_ret63",
        "nifty_above_sma50",
        "vix_level",
        "vix_change21",
        "usdinr_ret21",
        "usdinr_ret63",
        "nifty_vol_regime",
        "nifty_ret126",
        "vix_avg63",
        "oil_ret21",
        "oil_ret63",
        "oil_ret126",
        "oil_vol21",
        "oil_above_sma50",
    ]
    return m[cols].dropna(how="all")


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    return 100 - 100 / (1 + gain / loss.replace(0, np.nan))


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    results = []
    for ticker, grp in df.groupby("ticker"):
        g = grp.sort_values("date").copy()
        close = g["close"]
        high = g["high"]
        low = g["low"]
        volume = g["volume"]
        g["log_return"] = np.log(close / close.shift(1))
        g["hl_range"] = (high - low) / close.shift(1)
        g["oc_return"] = (close - g["open"]) / g["open"]
        g["volume_change"] = volume.pct_change()
        g["ema12"] = close.ewm(span=12, adjust=False).mean() / close - 1
        g["ema26"] = close.ewm(span=26, adjust=False).mean() / close - 1
        g["price_sma20"] = close / close.rolling(20).mean() - 1
        g["price_sma50"] = close / close.rolling(50).mean() - 1
        g["mom21"] = np.log(close / close.shift(21))
        g["mom63"] = np.log(close / close.shift(63))
        g["mom126"] = np.log(close / close.shift(126))
        lr = g["log_return"]
        g["vol21"] = lr.rolling(21).std()
        g["vol63"] = lr.rolling(63).std()
        g["vol10"] = lr.rolling(10).std()
        tr = pd.concat([(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
        g["atr_pct"] = tr.rolling(14).mean() / close
        g["rsi14"] = _rsi(close, 14)
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        g["macd_signal"] = macd - macd.ewm(span=9, adjust=False).mean()
        sma20 = close.rolling(20).mean()
        std20 = close.rolling(20).std()
        g["bb_pos"] = (close - (sma20 - 2 * std20)) / (4 * std20).replace(0, np.nan)
        g["ret5"] = np.log(close / close.shift(5))
        g["ret10"] = np.log(close / close.shift(10))
        for target, horizon in HORIZON_MAP.items():
            g[target] = np.log(close.shift(-horizon) / close)
        g["pos_52w"] = close / close.rolling(252).max().replace(0, np.nan) - 1
        vol_chg = g["vol21"].pct_change(21)
        g["vol_price_div"] = vol_chg * np.sign(-g["mom21"])
        dates = pd.to_datetime(g["date"])
        month = dates.dt.month
        doy_frac = (dates.dt.dayofyear - 1) / 365.0
        earn_angle = doy_frac * 2 * np.pi * 4
        earn_angle = earn_angle - (91 / 365.0) * 2 * np.pi * 4
        g["earnings_sin"] = np.sin(earn_angle)
        g["earnings_cos"] = np.cos(earn_angle)
        g["is_results_season"] = month.isin([4, 7, 10, 1]).astype(float)
        abs_ret = np.abs(g["log_return"])
        earn_mask = month.isin([4, 7, 10, 1])
        earn_vol_raw = abs_ret.where(earn_mask).rolling(126, min_periods=5).mean()
        earn_vol_base = abs_ret.rolling(126, min_periods=20).mean()
        g["hist_earn_vol"] = (earn_vol_raw / earn_vol_base.replace(0, np.nan)).fillna(1.0)
        fy_day = ((dates.dt.month - 4) % 12) * 30 + dates.dt.day
        fy_angle = fy_day / 365.0 * 2 * np.pi
        g["fy_sin"] = np.sin(fy_angle)
        g["fy_cos"] = np.cos(fy_angle)
        g["is_budget_month"] = (month == 2).astype(float)
        qend_days = np.array([90, 181, 273, 365])
        doy = dates.dt.dayofyear.values
        dist_to_qend = np.min(np.abs(doy[:, None] - qend_days[None, :]), axis=1)
        g["quarter_end_proximity"] = 1.0 / (1.0 + dist_to_qend / 30.0)
        sma504 = close.rolling(504, min_periods=126).mean()
        g["mean_reversion_2y"] = close / sma504.replace(0, np.nan) - 1
        results.append(g)
    out = pd.concat(results, ignore_index=True)
    return out.sort_values(["ticker", "date"])


def merge_macro(df: pd.DataFrame, macro_feat: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    mf = macro_feat.copy()
    mf.index = pd.to_datetime(mf.index)
    mf = mf.reset_index()
    merged = df.merge(mf, on="date", how="left")
    macro_cols = mf.columns.drop("date").tolist()
    merged[macro_cols] = merged.groupby("ticker")[macro_cols].ffill()
    return merged


def add_oil_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    weights = df["sector"].map(SECTOR_OIL_WEIGHT).fillna(0.15).values
    df["oil_impact_21"] = df["oil_ret21"].values * weights
    df["oil_impact_63"] = df["oil_ret63"].values * weights
    df["oil_impact_126"] = df["oil_ret126"].values * weights
    df["oil_vol_adj"] = df["oil_vol21"].values * weights
    return df


_ARTIFACT_CACHE = None
_MACRO_FEATURE_CACHE = None


def load_artifacts():
    global _ARTIFACT_CACHE
    if _ARTIFACT_CACHE is not None:
        return _ARTIFACT_CACHE

    missing = missing_artifacts()
    if missing:
        raise FileNotFoundError("Missing model artifacts: " + ", ".join(missing))

    transformer = TemporalTransformer(**TFORMER_CFG).to(DEVICE)
    transformer.load_state_dict(torch.load(MODEL_DIR / "transformer_v4e_best.pt", map_location=DEVICE))
    transformer.eval()

    artifacts = {
        "transformer": transformer,
        "scaler": joblib.load(MODEL_DIR / "scaler_v4.pkl"),
        "ensemble_weights": joblib.load(MODEL_DIR / "ensemble_weights_v4.pkl"),
        "cqr_offsets": joblib.load(MODEL_DIR / "cqr_offsets_v4b.pkl"),
        "lgbm_clf": {target: joblib.load(MODEL_DIR / f"lgbm_clf_{target}_v4.pkl") for target in TARGETS},
        "lgbm_mac": {target: joblib.load(MODEL_DIR / f"lgbm_mac_{target}_v4.pkl") for target in TARGETS},
        "lgbm_qnt": {
            quantile: {
                target: joblib.load(MODEL_DIR / f"lgbm_{quantile}_{target}_v4e.pkl")
                for target in TARGETS
            }
            for quantile in ["q10", "q50", "q90"]
        },
    }
    _ARTIFACT_CACHE = artifacts
    return artifacts


def get_macro_features(lookback_days: int = 1200) -> pd.DataFrame:
    global _MACRO_FEATURE_CACHE
    if _MACRO_FEATURE_CACHE is not None:
        return _MACRO_FEATURE_CACHE
    end = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.today() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    _MACRO_FEATURE_CACHE = build_macro_features(download_macro_data(start, end))
    return _MACRO_FEATURE_CACHE


def predict(ticker: str, lookback_days: int = 900) -> dict:
    artifacts = load_artifacts()
    ticker = ticker.strip().upper()
    end = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.today() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")

    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if raw.empty:
        raise ValueError(f"No data found for {ticker}")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw.columns = raw.columns.str.lower()
    raw = raw[["open", "high", "low", "close", "volume"]].copy()
    raw["ticker"] = ticker
    raw["sector"] = sector_map.get(ticker, "Unknown")
    raw.index.name = "date"

    df_f = engineer_features(raw.reset_index())
    df_f["sector_rank"] = 0.5
    df_f["sector_rank_126"] = 0.5
    df_f["cross_zscore"] = 0.0
    df_f = merge_macro(df_f, get_macro_features(),)
    df_f = add_oil_features(df_f)
    df_f.replace([np.inf, -np.inf], np.nan, inplace=True)

    required = list(dict.fromkeys(TCN_FEATURES + STOCK_FEATURES + MACRO_FEATURES + QUANT_FEATURES_R126))
    df_f.dropna(subset=required, inplace=True)
    if len(df_f) < SEQ_LEN:
        raise ValueError(f"Need at least {SEQ_LEN} usable rows after feature engineering; got {len(df_f)}")

    current_close = float(df_f.iloc[-1]["close"])
    raw_vol21 = df_f.iloc[-1]["vol21"]
    current_vol21 = float(raw_vol21) if pd.notna(raw_vol21) and raw_vol21 > 0 else 0.01

    scaler = artifacts["scaler"]
    df_f[TCN_FEATURES] = scaler.transform(df_f[TCN_FEATURES])
    window = df_f.iloc[-SEQ_LEN:]
    x_in = torch.tensor(window[TCN_FEATURES].values.astype(np.float32)).unsqueeze(0).to(DEVICE)

    transformer = artifacts["transformer"]
    with torch.no_grad():
        logits = transformer(x_in)
        emb_np = transformer.embed(x_in).cpu().numpy()
        p_tr = logits.sigmoid().cpu().numpy()[0]

    last_stock = df_f.iloc[[-1]][STOCK_FEATURES].values.astype(np.float32)
    last_macro = df_f.iloc[[-1]][MACRO_FEATURES].values.astype(np.float32)
    last_quant = {
        target: df_f.iloc[[-1]][QUANT_FEATURES_MAP[target]].values.astype(np.float32)
        for target in TARGETS
    }
    x_stock = np.hstack([emb_np, last_stock])

    output = {}
    for i, target in enumerate(TARGETS):
        p_st = artifacts["lgbm_clf"][target].predict_proba(x_stock)[0, 1]
        p_ma = artifacts["lgbm_mac"][target].predict_proba(last_macro)[0, 1]
        weights = artifacts["ensemble_weights"][target]
        p_ens = weights["w_tr"] * p_tr[i] + weights["w_st"] * p_st + weights["w_ma"] * p_ma

        cv = current_vol21 * HORIZON_VOL_SCALE[target]
        offset = artifacts["cqr_offsets"][target]
        q10_vn = float(artifacts["lgbm_qnt"]["q10"][target].predict(last_quant[target])[0])
        q50_vn = float(artifacts["lgbm_qnt"]["q50"][target].predict(last_quant[target])[0])
        q90_vn = float(artifacts["lgbm_qnt"]["q90"][target].predict(last_quant[target])[0])
        q10_vn = np.clip(q10_vn, -10.0, 10.0)
        q50_vn = np.clip(q50_vn, -10.0, 10.0)
        q90_vn = np.clip(q90_vn, -10.0, 10.0)

        r10 = q10_vn * cv - offset
        r50 = q50_vn * cv
        r90 = q90_vn * cv + offset
        p_reg_sign = 1.0 if r50 > 0 else 0.0
        p_final = 0.85 * p_ens + 0.15 * p_reg_sign

        direction = "UP" if p_final > 0.5 else "DOWN"
        margin = abs(p_final - 0.5)
        confidence = "HIGH" if margin > 0.15 else ("MEDIUM" if margin > 0.07 else "LOW")

        if (direction == "UP") != (r50 > 0):
            half = abs(r90 - r10) / 2
            r50 = abs(r50) if direction == "UP" else -abs(r50)
            r10, r90 = r50 - half, r50 + half

        output[target] = {
            "direction": direction,
            "prob_up": round(float(p_final), 4),
            "confidence": confidence,
            "current_price": round(current_close, 2),
            "predicted_price": round(current_close * np.exp(r50), 2),
            "predicted_return": round(r50 * 100, 2),
            "low_return": round(r10 * 100, 2),
            "high_return": round(r90 * 100, 2),
            "horizon_days": HORIZON_MAP[target],
        }
    return output
