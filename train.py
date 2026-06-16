import warnings; warnings.filterwarnings("ignore")
import subprocess, sys, os, joblib, json, math
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, balanced_accuracy_score,
                             mean_absolute_error, mean_squared_error, r2_score)

def pip(*pkgs):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])
if os.environ.get("HF_SPACE_AUTO_PIP", "0") == "1":
    pip("yfinance","pandas","numpy","scikit-learn",
        "lightgbm","torch","matplotlib","joblib","tqdm","pyarrow")

SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR  = Path("data");   DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR = Path("models"); MODEL_DIR.mkdir(exist_ok=True)
print(f"Device: {DEVICE}")


# =============================================================================
# 1. CONFIGURATION
# =============================================================================
sector_map = {
    "TCS.NS":"Tech",        "INFY.NS":"Tech",
    "HCLTECH.NS":"Tech",    "WIPRO.NS":"Tech",
    "HDFCBANK.NS":"Finance","ICICIBANK.NS":"Finance",
    "SBIN.NS":"Finance",    "KOTAKBANK.NS":"Finance",
    "RELIANCE.NS":"Energy", "NTPC.NS":"Energy",   "ONGC.NS":"Energy",
    "SUNPHARMA.NS":"Pharma","CIPLA.NS":"Pharma",  "DRREDDY.NS":"Pharma",
    "HINDUNILVR.NS":"Consumer","ITC.NS":"Consumer","ASIANPAINT.NS":"Consumer",
    "LT.NS":"Industrial",  "ULTRACEMCO.NS":"Industrial","TATASTEEL.NS":"Industrial",
}
TICKERS = list(sector_map.keys())

MACRO_TICKERS = {
    "^NSEI"    : "nifty50",
    "^INDIAVIX": "india_vix",
    "USDINR=X" : "usdinr",
    "BZ=F"     : "brent_crude",   # Brent crude oil — sector-weighted for NSE
}

# Transformer input features (raw OHLCV + derived, scaled)
TCN_FEATURES = [
    "open","high","low","close","volume",
    "log_return","hl_range","oc_return","volume_change",
    "ema12","ema26","price_sma20","price_sma50",
    "mom21","mom63","mom126","vol21","vol63","atr_pct",
]

# Stock LGBM: transformer embedding + these features (NO macro)
STOCK_FEATURES = [
    "price_sma20","price_sma50",
    "mom21","mom63","mom126",
    "vol21","vol63","atr_pct",
    "rsi14","macd_signal","bb_pos",
    "ret5","ret10","vol10","cross_zscore",
]

# Macro LGBM: ONLY macro (no stock tech, no embeddings)
MACRO_FEATURES = [
    "nifty_ret21","nifty_ret63","nifty_above_sma50",
    "vix_level","vix_change21",
    "usdinr_ret21","usdinr_ret63",
    "nifty_vol_regime","sector_rank",
    "nifty_ret126","vix_avg63",
    "oil_ret21","oil_ret63",            # unweighted oil for macro LGBM classifier
]

# ── Sector oil sensitivity weights ───────────────────────────────────────────
# Energy=1.0 (direct revenue), Industrial/Consumer=0.5 (input costs),
# Pharma=0.25 (partial linkage), Finance=0.15 (indirect), Tech=0.05
SECTOR_OIL_WEIGHT = {
    "Energy":     1.00,
    "Industrial": 0.50,
    "Consumer":   0.50,
    "Pharma":     0.25,
    "Finance":    0.15,
    "Tech":       0.05,
}

# ── Horizon-specific quantile regressor feature sets ─────────────────────────
_QUANT_BASE = [
    "vol21","vol63","atr_pct",
    "bb_pos","rsi14",
    "cross_zscore","sector_rank",
    "nifty_ret21","nifty_ret63","nifty_above_sma50",
    "vix_level","vix_change21","nifty_vol_regime",
    "pos_52w","vol_price_div",
    "oil_impact_21","oil_vol_adj",      # sector-weighted oil signals
]
QUANT_FEATURES_R21  = ["mom21","ret5","ret10","macd_signal",
                        "price_sma20"] + _QUANT_BASE
QUANT_FEATURES_R63  = ["mom63","mom21","macd_signal",
                        "price_sma20","price_sma50",
                        "usdinr_ret21"] + _QUANT_BASE
# r126 gets dedicated long-horizon features (R_r126):
#   earnings_sin/cos: cyclical encoding of NSE results season proximity
#   is_results_season: 1 during Apr/Jul/Oct/Jan (earnings months)
#   hist_earn_vol: how much this stock historically moves around results
#   days_in_fy: position in Indian FY (Apr=0, Mar≈365) as sin/cos
#   is_budget_month: Feb = 1 (Union Budget effect)
#   quarter_end_proximity: days to nearest quarter-end (Mar/Jun/Sep/Dec)
#   mean_reversion_2y: distance from 2-year price mean (longer lookback than pos_52w)
#   sector_rank_126: 6-month relative strength (vs sector_rank which uses 1M)
#   nifty_ret126: 6-month Nifty trend (most relevant macro for 6M horizon)
#   vix_avg63: 63-day average VIX (structural uncertainty for next 6M)
QUANT_FEATURES_R126 = [
    "mom126","mom63","mom21",
    "price_sma50","usdinr_ret63",
    "earnings_sin","earnings_cos",
    "is_results_season",
    "hist_earn_vol",
    "fy_sin","fy_cos",
    "is_budget_month",
    "quarter_end_proximity",
    "mean_reversion_2y",
    "sector_rank_126",
    "nifty_ret126",
    "vix_avg63",
    "oil_impact_126",               # 6M sector-weighted oil trend
] + _QUANT_BASE

QUANT_FEATURES_MAP  = {"r21": QUANT_FEATURES_R21,
                        "r63": QUANT_FEATURES_R63,
                        "r126": QUANT_FEATURES_R126}

# Keep a flat union for dropna check
QUANT_FEATURES_ALL  = list(dict.fromkeys(
    QUANT_FEATURES_R21 + QUANT_FEATURES_R63 + QUANT_FEATURES_R126
))

TARGETS     = ["r21","r63","r126"]
HORIZON_MAP = {"r21":21,"r63":63,"r126":126}
SEQ_LEN     = 63
TRAIN_RATIO = 0.75
VAL_RATIO   = 0.10

# Transformer hyper-params
TFORMER_CFG = dict(
    n_features  = len(TCN_FEATURES),
    d_model     = 64,
    n_heads     = 4,
    n_layers    = 2,
    d_ff        = 256,       # FFN inner dim = 4×d_model
    dropout     = 0.3,
    seq_len     = SEQ_LEN,
    n_targets   = 3,
)

_LGBM_BASE = dict(
    learning_rate=0.03, num_leaves=47, max_depth=-1,
    min_child_samples=40, subsample=0.75, colsample_bytree=0.75,
    reg_alpha=0.2, reg_lambda=0.2, random_state=SEED, verbose=-1,
)
LGBM_CLF_PARAMS   = dict(**_LGBM_BASE, n_estimators=800,
                          objective="binary", metric="binary_logloss",
                          is_unbalance=True)
LGBM_MACRO_PARAMS = dict(**_LGBM_BASE, n_estimators=800,
                          objective="binary", metric="binary_logloss",
                          is_unbalance=True)
# Quantile regressors — more trees, lower LR
_LGBM_REG = {**_LGBM_BASE, "n_estimators": 1200, "learning_rate": 0.02}  # overrides base LR
LGBM_Q10_PARAMS = dict(**_LGBM_REG, objective="quantile", alpha=0.10, metric="quantile")
LGBM_Q50_PARAMS = dict(**_LGBM_REG, objective="quantile", alpha=0.50, metric="quantile")
LGBM_Q90_PARAMS = dict(**_LGBM_REG, objective="quantile", alpha=0.90, metric="quantile")

print(f"Config: {len(TICKERS)} tickers | seq_len={SEQ_LEN}")
print(f"  Stock feat={len(STOCK_FEATURES)} | Macro feat={len(MACRO_FEATURES)}")
print(f"  Quant feat: r21={len(QUANT_FEATURES_R21)} r63={len(QUANT_FEATURES_R63)} r126={len(QUANT_FEATURES_R126)}")


# =============================================================================
# 2. DATA DOWNLOAD
# =============================================================================
END_DATE   = datetime.today().strftime("%Y-%m-%d")
START_DATE = (datetime.today() - timedelta(days=15*365+4)).strftime("%Y-%m-%d")
RAW_FILE   = DATA_DIR / "raw_ohlcv.parquet"
MACRO_FILE = DATA_DIR / "macro_daily.parquet"


def download_stock_data(tickers, start, end, cache=RAW_FILE):
    if cache.exists():
        print(f"Loading cached stock data"); return pd.read_parquet(cache)
    frames = []
    for t in tqdm(tickers, desc="Downloading"):
        try:
            raw = yf.download(t, start=start, end=end, auto_adjust=True, progress=False)
            if raw.empty: continue
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            raw.columns = raw.columns.str.lower()
            raw = raw[["open","high","low","close","volume"]].copy()
            raw["ticker"] = t; raw["sector"] = sector_map[t]
            raw.index.name = "date"; frames.append(raw.reset_index())
        except Exception as e: print(f"  ✗ {t}: {e}")
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df.sort_values(["ticker","date"], inplace=True)
    df.to_parquet(cache, index=False)
    return df


def download_macro_data(start, end, cache=MACRO_FILE):
    if cache.exists():
        print(f"Loading cached macro data"); return pd.read_parquet(cache)
    frames = {}
    for yt, name in MACRO_TICKERS.items():
        try:
            raw = yf.download(yt, start=start, end=end, auto_adjust=True, progress=False)
            if raw.empty: continue
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            raw.columns = raw.columns.str.lower()
            frames[name] = raw["close"].rename(name)
        except Exception as e: print(f"  ✗ {yt}: {e}")
    macro = pd.concat(frames.values(), axis=1)
    macro.index = pd.to_datetime(macro.index); macro.index.name = "date"
    macro = macro.sort_index().ffill()
    macro.to_parquet(cache); return macro


df_raw   = download_stock_data(TICKERS, START_DATE, END_DATE)
df_macro = download_macro_data(START_DATE, END_DATE)
print(f"Stock: {df_raw.shape} | Macro: {df_macro.shape}")


# =============================================================================
# 3. MACRO FEATURE ENGINEERING
# =============================================================================
def build_macro_features(df_macro):
    m = df_macro.copy()
    n = m["nifty50"]
    m["nifty_ret21"]       = np.log(n / n.shift(21))
    m["nifty_ret63"]       = np.log(n / n.shift(63))
    m["nifty_above_sma50"] = (n > n.rolling(50).mean()).astype(float)
    v = m["india_vix"]
    m["vix_level"]    = v
    m["vix_change21"] = v.pct_change(21)
    nifty_vol = np.log(n / n.shift(1)).rolling(63).std()
    q33 = nifty_vol.rolling(252).quantile(0.33)
    q66 = nifty_vol.rolling(252).quantile(0.66)
    m["nifty_vol_regime"] = np.where(nifty_vol < q33, 0,
                             np.where(nifty_vol < q66, 1, 2)).astype(float)
    fx = m["usdinr"]
    m["usdinr_ret21"] = np.log(fx / fx.shift(21))
    m["usdinr_ret63"] = np.log(fx / fx.shift(63))

    # r126-specific macro features
    m["nifty_ret126"] = np.log(n / n.shift(126))
    m["vix_avg63"]    = m["india_vix"].rolling(63).mean()

    # Oil price signals (unweighted — sector weighting applied per stock later)
    oil = m["brent_crude"]
    m["oil_ret21"]  = np.log(oil / oil.shift(21))
    m["oil_ret63"]  = np.log(oil / oil.shift(63))
    m["oil_ret126"] = np.log(oil / oil.shift(126))
    m["oil_vol21"]  = np.log(oil / oil.shift(1)).rolling(21).std()
    m["oil_above_sma50"] = (oil > oil.rolling(50).mean()).astype(float)

    cols = ["nifty_ret21","nifty_ret63","nifty_above_sma50",
            "vix_level","vix_change21","usdinr_ret21","usdinr_ret63",
            "nifty_vol_regime","nifty_ret126","vix_avg63",
            "oil_ret21","oil_ret63","oil_ret126","oil_vol21","oil_above_sma50"]
    return m[cols].dropna(how="all")

df_macro_feat = build_macro_features(df_macro)
print(f"Macro features: {df_macro_feat.shape}")


# =============================================================================
# 4. STOCK FEATURE ENGINEERING
# =============================================================================
def _rsi(close, p=14):
    d = close.diff()
    g = d.clip(lower=0).rolling(p).mean()
    l = (-d.clip(upper=0)).rolling(p).mean()
    return 100 - 100 / (1 + g / l.replace(0, np.nan))


def engineer_features(df):
    results = []
    for ticker, grp in tqdm(df.groupby("ticker"), desc="Features", leave=True):
        g = grp.sort_values("date").copy()
        c, h, lo, v = g["close"], g["high"], g["low"], g["volume"]
        g["log_return"]    = np.log(c / c.shift(1))
        g["hl_range"]      = (h - lo) / c.shift(1)
        g["oc_return"]     = (c - g["open"]) / g["open"]
        g["volume_change"] = v.pct_change()
        g["ema12"]         = c.ewm(span=12, adjust=False).mean() / c - 1
        g["ema26"]         = c.ewm(span=26, adjust=False).mean() / c - 1
        g["price_sma20"]   = c / c.rolling(20).mean() - 1
        g["price_sma50"]   = c / c.rolling(50).mean() - 1
        g["mom21"]         = np.log(c / c.shift(21))
        g["mom63"]         = np.log(c / c.shift(63))
        g["mom126"]        = np.log(c / c.shift(126))
        lr = g["log_return"]
        g["vol21"]  = lr.rolling(21).std()
        g["vol63"]  = lr.rolling(63).std()
        g["vol10"]  = lr.rolling(10).std()
        tr = pd.concat([h-lo,(h-c.shift(1)).abs(),(lo-c.shift(1)).abs()],axis=1).max(axis=1)
        g["atr_pct"]     = tr.rolling(14).mean() / c
        g["rsi14"]       = _rsi(c, 14)
        ema12a = c.ewm(span=12, adjust=False).mean()
        ema26a = c.ewm(span=26, adjust=False).mean()
        macd   = ema12a - ema26a
        g["macd_signal"] = macd - macd.ewm(span=9, adjust=False).mean()
        sma20 = c.rolling(20).mean(); std20 = c.rolling(20).std()
        g["bb_pos"]  = (c - (sma20 - 2*std20)) / (4*std20).replace(0, np.nan)
        g["ret5"]    = np.log(c / c.shift(5))
        g["ret10"]   = np.log(c / c.shift(10))
        for tgt, h_ in HORIZON_MAP.items():
            g[tgt] = np.log(c.shift(-h_) / c)

        # ── New regression features (R4) ──────────────────────────────────
        # 52-week position: distance from 52-week high (mean-reversion signal)
        g["pos_52w"] = c / c.rolling(252).max().replace(0, np.nan) - 1

        # Vol-price divergence: vol accelerating while price falls = distribution
        vol_chg = g["vol21"].pct_change(21)
        g["vol_price_div"] = vol_chg * np.sign(-g["mom21"])

        # ── r126-dedicated long-horizon features ──────────────────────────
        dates = pd.to_datetime(g["date"])

        # NSE earnings seasons: Apr, Jul, Oct, Jan
        # Map month → angular position on a 3-month cycle (π period = quarterly)
        # sin/cos encoding captures proximity to results season cyclically
        # months 4,7,10,1 → peak of earnings activity
        results_months = {1: 0, 4: 1, 7: 2, 10: 3}  # earnings quarter index
        # Nearest earnings month distance (in days) using yearly cycle
        month = dates.dt.month
        day   = dates.dt.day
        # Day-of-year fraction → map onto earnings cycle (4 peaks per year)
        doy_frac  = (dates.dt.dayofyear - 1) / 365.0          # 0→1 over year
        earn_angle = doy_frac * 2 * np.pi * 4                  # 4 cycles/year
        # Shift so that Apr(~day 91)/Jul(~182)/Oct(~274)/Jan(~1) are peaks
        earn_angle = earn_angle - (91/365.0) * 2 * np.pi * 4  # phase shift
        g["earnings_sin"] = np.sin(earn_angle)
        g["earnings_cos"] = np.cos(earn_angle)

        # Binary: is this month an earnings month? (Apr/Jul/Oct/Jan)
        g["is_results_season"] = month.isin([4, 7, 10, 1]).astype(float)

        # Historical earnings-day volatility for this stock:
        # Compute mean |5-day return| centered on earnings months over history
        # This measures how much THIS stock reacts to results
        abs_ret = np.abs(g["log_return"])
        earn_mask = month.isin([4, 7, 10, 1])
        earn_vol_raw = abs_ret.where(earn_mask).rolling(126, min_periods=5).mean()
        earn_vol_base = abs_ret.rolling(126, min_periods=20).mean()
        g["hist_earn_vol"] = (earn_vol_raw / earn_vol_base.replace(0, np.nan)).fillna(1.0)

        # Indian FY position: Apr 1 = day 0, Mar 31 ≈ day 365
        # Cyclical sin/cos encoding
        fy_day = ((dates.dt.month - 4) % 12) * 30 + dates.dt.day
        fy_angle = fy_day / 365.0 * 2 * np.pi
        g["fy_sin"] = np.sin(fy_angle)
        g["fy_cos"] = np.cos(fy_angle)

        # Union Budget month (Feb = 1, otherwise 0)
        g["is_budget_month"] = (month == 2).astype(float)

        # Quarter-end proximity: days to nearest Mar/Jun/Sep/Dec 31
        # Quarter ends at days ~90, 181, 273, 365 of calendar year
        qend_days = np.array([90, 181, 273, 365])
        doy = dates.dt.dayofyear.values
        dist_to_qend = np.min(
            np.abs(doy[:, None] - qend_days[None, :]), axis=1
        )
        g["quarter_end_proximity"] = 1.0 / (1.0 + dist_to_qend / 30.0)

        # Mean-reversion from 2-year mean (longer signal than pos_52w)
        sma504 = c.rolling(504, min_periods=126).mean()
        g["mean_reversion_2y"] = (c / sma504.replace(0, np.nan) - 1)

        # Horizon-scaled vol-normalised targets
        scale21  = g["vol21"].replace(0, np.nan)
        scale63  = g["vol21"].replace(0, np.nan) * np.sqrt(63.0  / 21.0)
        scale126 = g["vol21"].replace(0, np.nan) * np.sqrt(126.0 / 21.0)
        g["r21_vn"]  = g["r21"]  / scale21
        g["r63_vn"]  = g["r63"]  / scale63
        g["r126_vn"] = g["r126"] / scale126
        results.append(g)
    out = pd.concat(results, ignore_index=True)
    out.sort_values(["ticker","date"], inplace=True)
    return out


def add_cross_sectional(df):
    df = df.copy()
    grp21  = df.groupby(["date","sector"])["mom21"]
    grp126 = df.groupby(["date","sector"])["mom126"]
    df["sector_rank"]     = grp21.rank(pct=True)
    df["sector_rank_126"] = grp126.rank(pct=True)
    df["cross_zscore"]    = grp21.transform(
        lambda x: (x - x.mean()) / max(float(x.std()), 1e-8)
    )
    return df


def add_oil_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute sector-weighted oil sensitivity features per stock row.
    oil_impact_X  = oil_retX  × sector_oil_weight
    oil_vol_adj   = oil_vol21 × sector_oil_weight
    oil_impact_126 = oil_ret126 × sector_oil_weight  (for r126 regressor)

    Sector weights (from impact analysis):
      Energy=1.00, Industrial/Consumer=0.50, Pharma=0.25,
      Finance=0.15, Tech=0.05
    """
    df = df.copy()
    w = df["sector"].map(SECTOR_OIL_WEIGHT).fillna(0.15).values

    df["oil_impact_21"]  = df["oil_ret21"].values  * w
    df["oil_impact_63"]  = df["oil_ret63"].values  * w
    df["oil_impact_126"] = df["oil_ret126"].values * w
    df["oil_vol_adj"]    = df["oil_vol21"].values  * w
    return df


def merge_macro(df, macro_feat):
    df["date"] = pd.to_datetime(df["date"])
    mf = macro_feat.copy(); mf.index = pd.to_datetime(mf.index)
    mf = mf.reset_index()
    merged = df.merge(mf, on="date", how="left")
    macro_cols = mf.columns.drop("date").tolist()
    merged[macro_cols] = merged.groupby("ticker")[macro_cols].ffill()
    return merged


FEAT_FILE = DATA_DIR / "features_v4e.parquet"
if FEAT_FILE.exists():
    print(f"Loading cached features"); df_feat = pd.read_parquet(FEAT_FILE)
else:
    print("Building features...")
    df_feat = engineer_features(df_raw)
    df_feat = add_cross_sectional(df_feat)
    df_feat = merge_macro(df_feat, df_macro_feat)
    df_feat = add_oil_features(df_feat)     # sector-weighted oil signals
    df_feat.to_parquet(FEAT_FILE, index=False)
    print(f"Saved → {FEAT_FILE}")
print(f"Feature dataframe: {df_feat.shape}")


# =============================================================================
# 5. LABELS & SPLIT
# =============================================================================
# vol-normalised regression targets — horizon-scaled (Sharpe-ratio units)
VN_TARGETS = ["r21_vn", "r63_vn", "r126_vn"]
# Rescale factor at inference: pred_return = pred_vn × vol21 × sqrt(horizon/21)
HORIZON_VOL_SCALE = {"r21": 1.0, "r63": np.sqrt(63/21), "r126": np.sqrt(126/21)}

for t in TARGETS:
    df_feat[f"{t}_label"] = (df_feat[t] > 0).astype(int)

all_req = (TCN_FEATURES + STOCK_FEATURES + MACRO_FEATURES
           + QUANT_FEATURES_ALL + TARGETS + VN_TARGETS
           + [f"{t}_label" for t in TARGETS])
df_clean = df_feat.dropna(subset=all_req).copy()
print(f"After dropna: {len(df_clean):,} rows")


def time_split(grp):
    grp = grp.copy()
    if "ticker" not in grp.columns:
        grp["ticker"] = grp.name
    n = len(grp)
    t1 = int(n*TRAIN_RATIO); t2 = int(n*(TRAIN_RATIO+VAL_RATIO))
    tr = grp.iloc[:t1].copy(); tr["split"]="train"
    va = grp.iloc[t1:t2].copy(); va["split"]="val"
    te = grp.iloc[t2:].copy(); te["split"]="test"
    return pd.concat([tr,va,te])

df_split = df_clean.groupby("ticker", group_keys=False).apply(time_split).reset_index(drop=True)
for s in ["train","val","test"]:
    print(f"  {s}: {(df_split.split==s).sum():>7,}")


# =============================================================================
# 6. SCALER
# =============================================================================
if df_split[TCN_FEATURES].isin([np.inf,-np.inf]).any().any():
    df_split.replace([np.inf,-np.inf], np.nan, inplace=True)
    df_split.dropna(subset=TCN_FEATURES, inplace=True)

train_df = df_split[df_split.split=="train"]
scaler   = StandardScaler()
scaler.fit(train_df[TCN_FEATURES])
joblib.dump(scaler, MODEL_DIR/"scaler_v4.pkl")
df_split[TCN_FEATURES] = scaler.transform(df_split[TCN_FEATURES])
print("Scaler fitted.")


# =============================================================================
# 7. TEMPORAL TRANSFORMER ARCHITECTURE
# =============================================================================
class LearnablePositionalEncoding(nn.Module):
    """Learnable positional encoding — captures day-of-sequence patterns."""
    def __init__(self, seq_len, d_model, dropout=0.1):
        super().__init__()
        self.pe   = nn.Embedding(seq_len, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, T, d_model)
        positions = torch.arange(x.size(1), device=x.device)
        return self.drop(x + self.pe(positions))


class CausalTransformerEncoder(nn.Module):
    """
    Stack of causal (masked) multi-head self-attention layers.
    Causal mask ensures position t cannot attend to t+1, ..., T.
    """
    def __init__(self, d_model, n_heads, d_ff, n_layers, dropout):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, norm_first=True,  # pre-norm is more stable
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

    def forward(self, x):
        # Build causal mask: upper triangle = -inf
        T = x.size(1)
        mask = torch.triu(torch.full((T,T), float("-inf"), device=x.device), diagonal=1)
        return self.encoder(x, mask=mask)


class TemporalTransformer(nn.Module):
    """
    Temporal Transformer for stock direction prediction.

    Forward pass:
      1. Project input features → d_model
      2. Add learnable positional encoding
      3. Causal self-attention (T layers)
      4. Take last timestep as sequence embedding
      5. Two heads:
           cls_head → direction logits (n_targets,)
           (embedding used by downstream LGBM)

    Compared to TCN:
      - Self-attention selects WHICH past days matter per prediction
      - Not constrained to local receptive field
      - Heads can specialize across attention layers
    """
    def __init__(self, n_features, d_model, n_heads, n_layers,
                 d_ff, dropout, seq_len, n_targets):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_enc    = LearnablePositionalEncoding(seq_len, d_model, dropout)
        self.encoder    = CausalTransformerEncoder(d_model, n_heads, d_ff, n_layers, dropout)
        self.norm       = nn.LayerNorm(d_model)
        self.cls_head   = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, n_targets),
        )

    def forward(self, x):
        # x: (B, T, n_features)
        z = self.pos_enc(self.input_proj(x))   # (B, T, d_model)
        z = self.encoder(z)                     # (B, T, d_model)
        z = self.norm(z[:, -1, :])              # last timestep (B, d_model)
        return self.cls_head(z)                 # (B, n_targets)

    def embed(self, x):
        z = self.pos_enc(self.input_proj(x))
        z = self.encoder(z)
        return self.norm(z[:, -1, :])           # (B, d_model)


transformer = TemporalTransformer(**TFORMER_CFG).to(DEVICE)
n_params = sum(p.numel() for p in transformer.parameters())
print(f"\nTemporal Transformer parameters: {n_params:,}")


# =============================================================================
# 8. DATASET
# =============================================================================
class StockDataset(Dataset):
    def __init__(self, df, seq_len=SEQ_LEN):
        self.samples = []
        for _, grp in df.groupby("ticker"):
            grp   = grp.sort_values("date").reset_index(drop=True)
            feats = grp[TCN_FEATURES].values.astype(np.float32)
            cls_l = grp[[f"{t}_label" for t in TARGETS]].values.astype(np.float32)
            reg_l = grp[TARGETS].values.astype(np.float32)
            vn_l  = grp[VN_TARGETS].values.astype(np.float32)
            for i in range(seq_len, len(grp)):
                self.samples.append((feats[i-seq_len:i], cls_l[i], reg_l[i], vn_l[i]))

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        x, yc, yr, yv = self.samples[idx]
        return (torch.tensor(x), torch.tensor(yc),
                torch.tensor(yr), torch.tensor(yv))


print("Building datasets...")
train_ds = StockDataset(df_split[df_split.split=="train"])
val_ds   = StockDataset(df_split[df_split.split=="val"])
test_ds  = StockDataset(df_split[df_split.split=="test"])

train_dl = DataLoader(train_ds, batch_size=256, shuffle=True,  num_workers=0, pin_memory=True)
val_dl   = DataLoader(val_ds,   batch_size=512, shuffle=False, num_workers=0)
test_dl  = DataLoader(test_ds,  batch_size=512, shuffle=False, num_workers=0)
print(f"  Batches: train={len(train_dl)} val={len(val_dl)} test={len(test_dl)}")


# =============================================================================
# 9. TRANSFORMER TRAINING
#    Loss: class-weighted BCE + label smoothing
#    Label smoothing prevents overconfident probabilities (0.99/0.01)
#    which made the TCN's calibration poor and collapsed ensemble blending.
# =============================================================================
TFORMER_CKPT = MODEL_DIR / "transformer_v4e_best.pt"
EPOCHS = 30
LR     = 3e-4
LABEL_SMOOTHING = 0.1


def smooth_bce_loss(logits, targets, pos_weight, smoothing=LABEL_SMOOTHING):
    """BCE with label smoothing: target 1→(1-ε), target 0→ε."""
    targets_smooth = targets * (1 - smoothing) + 0.5 * smoothing
    return F.binary_cross_entropy_with_logits(
        logits, targets_smooth, pos_weight=pos_weight
    )


def train_transformer(model, train_dl, val_dl, epochs=EPOCHS, lr=LR):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, steps_per_epoch=len(train_dl), epochs=epochs,
        pct_start=0.2,   # warm up for 20% of training
    )

    # Class weights from training set
    all_cls = np.vstack([np.array(s[1]) for s in train_dl.dataset.samples])
    pos_cnt = all_cls.sum(0); neg_cnt = len(all_cls) - pos_cnt
    pos_w   = torch.tensor(neg_cnt / pos_cnt, dtype=torch.float32).to(DEVICE)

    history  = {"train_loss":[], "val_loss":[], "val_acc":[], "val_bac":[]}
    best_val = float("inf")

    for epoch in range(1, epochs+1):
        model.train()
        t_loss = 0
        for xb, yb_cls, _, __ in train_dl:
            xb, yb_cls = xb.to(DEVICE), yb_cls.to(DEVICE)
            optimizer.zero_grad()
            logits = model(xb)
            loss   = smooth_bce_loss(logits, yb_cls, pos_w)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step()
            t_loss += loss.item()
        t_loss /= len(train_dl)

        model.eval()
        v_loss, preds_all, trues_all = 0, [], []
        with torch.no_grad():
            for xb, yb_cls, _, __ in val_dl:
                xb, yb_cls = xb.to(DEVICE), yb_cls.to(DEVICE)
                logits = model(xb)
                v_loss += smooth_bce_loss(logits, yb_cls, pos_w).item()
                preds_all.append((logits.sigmoid()>0.5).cpu().numpy())
                trues_all.append(np.array(yb_cls.cpu()))
        v_loss /= len(val_dl)
        preds = np.vstack(preds_all); trues = np.vstack(trues_all)
        acc_h = [(preds[:,i]==trues[:,i]).mean() for i in range(3)]
        bac_h = [balanced_accuracy_score(trues[:,i], preds[:,i]) for i in range(3)]

        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)
        history["val_acc"].append(acc_h)
        history["val_bac"].append(bac_h)

        if v_loss < best_val:
            best_val = v_loss
            torch.save(model.state_dict(), TFORMER_CKPT)

        if epoch % 5 == 0 or epoch == 1:
            print(f"Ep {epoch:3d}/{epochs}  "
                  f"loss={t_loss:.4f}/{v_loss:.4f}  "
                  f"acc=[{acc_h[0]:.3f},{acc_h[1]:.3f},{acc_h[2]:.3f}]  "
                  f"bac=[{bac_h[0]:.3f},{bac_h[1]:.3f},{bac_h[2]:.3f}]")
    return history


if TFORMER_CKPT.exists():
    print(f"Loading saved Transformer from {TFORMER_CKPT}")
    transformer.load_state_dict(torch.load(TFORMER_CKPT, map_location=DEVICE))
    history = None
else:
    print("Training Temporal Transformer...")
    history = train_transformer(transformer, train_dl, val_dl)

if history is not None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    axes[0].plot(history["train_loss"], label="Train")
    axes[0].plot(history["val_loss"],   label="Val")
    axes[0].set_title("Loss (BCE + label smoothing)"); axes[0].legend()
    accs = np.array(history["val_acc"])
    bacs = np.array(history["val_bac"])
    for i, t in enumerate(TARGETS):
        axes[1].plot(accs[:,i], label=t)
        axes[2].plot(bacs[:,i], label=t)
    axes[1].set_title("Val Accuracy"); axes[1].legend()
    axes[2].set_title("Val Balanced Accuracy"); axes[2].legend()
    axes[2].axhline(0.5, color="red", linestyle="--", alpha=0.5, label="random")
    plt.tight_layout()
    plt.savefig(MODEL_DIR/"transformer_v4_training.png", dpi=120)
    plt.show()


# =============================================================================
# 10. EXTRACT TRANSFORMER EMBEDDINGS
# =============================================================================
def extract_embeddings(model, dl):
    model.eval()
    embs, cls_lb, reg_lb, vn_lb = [], [], [], []
    with torch.no_grad():
        for xb, yb_cls, yb_reg, yb_vn in tqdm(dl, desc="Embeddings", leave=False):
            embs.append(model.embed(xb.to(DEVICE)).cpu().numpy())
            cls_lb.append(np.array(yb_cls))
            reg_lb.append(np.array(yb_reg))
            vn_lb.append(np.array(yb_vn))
    return (np.vstack(embs), np.vstack(cls_lb),
            np.vstack(reg_lb), np.vstack(vn_lb))


transformer.load_state_dict(torch.load(TFORMER_CKPT, map_location=DEVICE))
print("Extracting embeddings...")
emb_tr, lbl_tr, ret_tr, vn_tr = extract_embeddings(transformer, train_dl)
emb_va, lbl_va, ret_va, vn_va = extract_embeddings(transformer, val_dl)
emb_te, lbl_te, ret_te, vn_te = extract_embeddings(transformer, test_dl)
print(f"Embeddings: train={emb_tr.shape} val={emb_va.shape} test={emb_te.shape}")


# =============================================================================
# 11. BUILD LGBM FEATURE MATRICES
# =============================================================================
def aligned_rows(df_sub, cols, seq_len=SEQ_LEN):
    frames = []
    for _, grp in df_sub.groupby("ticker"):
        grp = grp.sort_values("date").reset_index(drop=True)
        frames.append(grp.iloc[seq_len:][cols])
    return pd.concat(frames, ignore_index=True).values.astype(np.float32)


train_sub = df_split[df_split.split=="train"]
val_sub   = df_split[df_split.split=="val"]
test_sub  = df_split[df_split.split=="test"]

# Stock LGBM: transformer embedding + stock tech (NO macro)
Xs_tr = np.hstack([emb_tr, aligned_rows(train_sub, STOCK_FEATURES)])
Xs_va = np.hstack([emb_va, aligned_rows(val_sub,   STOCK_FEATURES)])
Xs_te = np.hstack([emb_te, aligned_rows(test_sub,  STOCK_FEATURES)])

# Macro LGBM: ONLY macro features
Xm_tr = aligned_rows(train_sub, MACRO_FEATURES)
Xm_va = aligned_rows(val_sub,   MACRO_FEATURES)
Xm_te = aligned_rows(test_sub,  MACRO_FEATURES)

# Horizon-specific quantile reg matrices (R2)
Xq_tr = {t: aligned_rows(train_sub, QUANT_FEATURES_MAP[t]) for t in TARGETS}
Xq_va = {t: aligned_rows(val_sub,   QUANT_FEATURES_MAP[t]) for t in TARGETS}
Xq_te = {t: aligned_rows(test_sub,  QUANT_FEATURES_MAP[t]) for t in TARGETS}

# Vol-normalised regression labels — horizon-matched
vn_tr = np.column_stack([aligned_rows(train_sub, [f"{t}_vn"]) for t in TARGETS])
vn_va = np.column_stack([aligned_rows(val_sub,   [f"{t}_vn"]) for t in TARGETS])
vn_te = np.column_stack([aligned_rows(test_sub,  [f"{t}_vn"]) for t in TARGETS])

# Vol for rescaling: always vol21, horizon scaling applied at inference
vol21_tr = aligned_rows(train_sub, ["vol21"])[:,0]
vol21_va = aligned_rows(val_sub,   ["vol21"])[:,0]
vol21_te = aligned_rows(test_sub,  ["vol21"])[:,0]

# Pre-compute horizon-scaled vol arrays for evaluation
vol_tr = {t: vol21_tr * HORIZON_VOL_SCALE[t] for t in TARGETS}
vol_va = {t: vol21_va * HORIZON_VOL_SCALE[t] for t in TARGETS}
vol_te = {t: vol21_te * HORIZON_VOL_SCALE[t] for t in TARGETS}

n_emb       = emb_tr.shape[1]
stock_names = [f"tr_emb_{j}" for j in range(n_emb)] + STOCK_FEATURES
macro_names = MACRO_FEATURES

print(f"Stock matrix:  train={Xs_tr.shape}")
print(f"Macro matrix:  train={Xm_tr.shape}")
for t in TARGETS:
    print(f"Quant [{t}]:    train={Xq_tr[t].shape}")


# =============================================================================
# 12a. STOCK LGBM CLASSIFIERS
# =============================================================================
lgbm_clf = {}
for i, tgt in enumerate(TARGETS):
    ckpt = MODEL_DIR / f"lgbm_clf_{tgt}_v4.pkl"
    if ckpt.exists():
        print(f"  Loading stock clf [{tgt}]"); lgbm_clf[tgt] = joblib.load(ckpt); continue
    print(f"Training stock LGBM [{tgt}]...")
    clf = lgb.LGBMClassifier(**LGBM_CLF_PARAMS)
    clf.fit(Xs_tr, lbl_tr[:,i], eval_set=[(Xs_va, lbl_va[:,i])],
            callbacks=[lgb.early_stopping(60,verbose=False), lgb.log_evaluation(300)])
    lgbm_clf[tgt] = clf; joblib.dump(clf, ckpt)
print("Stock classifiers ready.")


# =============================================================================
# 12b. MACRO LGBM CLASSIFIERS
# =============================================================================
lgbm_mac = {}
for i, tgt in enumerate(TARGETS):
    ckpt = MODEL_DIR / f"lgbm_mac_{tgt}_v4.pkl"
    if ckpt.exists():
        print(f"  Loading macro clf [{tgt}]"); lgbm_mac[tgt] = joblib.load(ckpt); continue
    print(f"Training macro LGBM [{tgt}]...")
    clf = lgb.LGBMClassifier(**LGBM_MACRO_PARAMS)
    clf.fit(Xm_tr, lbl_tr[:,i], eval_set=[(Xm_va, lbl_va[:,i])],
            callbacks=[lgb.early_stopping(60,verbose=False), lgb.log_evaluation(300)])
    lgbm_mac[tgt] = clf; joblib.dump(clf, ckpt)
print("Macro classifiers ready.")


# =============================================================================
# 12c. ENSEMBLE WEIGHT CALIBRATION
#    Grid-search on val set using balanced_accuracy_score.
#    If Transformer val_bal_acc < 0.50, its weight is forced to 0
#    (prevents a broken transformer from dragging the ensemble).
# =============================================================================
print("\nCalibrating ensemble weights on val set...")
transformer.eval()
tr_val_probs = []
with torch.no_grad():
    for xb, _, __, ___ in tqdm(val_dl, desc="Transformer val probs", leave=False):
        tr_val_probs.append(transformer(xb.to(DEVICE)).sigmoid().cpu().numpy())
tr_val_probs = np.vstack(tr_val_probs)

ensemble_weights = {}

for i, tgt in enumerate(TARGETS):
    y_va     = lbl_va[:, i]
    p_tr     = tr_val_probs[:, i]
    p_st     = lgbm_clf[tgt].predict_proba(Xs_va)[:, 1]
    p_ma     = lgbm_mac[tgt].predict_proba(Xm_va)[:, 1]

    # Check if transformer is useful
    tr_bac = balanced_accuracy_score(y_va, (p_tr > 0.5).astype(int))
    tr_useful = tr_bac >= 0.50

    best_bac, best_w = -1, (0.0, 0.5, 0.5)
    for wt in (np.arange(0.1, 0.6, 0.1) if tr_useful else [0.0]):
        for ws in np.arange(0.1, 0.7, 0.1):
            wm = 1.0 - wt - ws
            if wm < 0.05: continue
            p  = wt*p_tr + ws*p_st + wm*p_ma
            bac = balanced_accuracy_score(y_va, (p > 0.5).astype(int))
            if bac > best_bac:
                best_bac, best_w = bac, (wt, ws, wm)

    wt, ws, wm = best_w
    s = wt + ws + wm
    ensemble_weights[tgt] = {"w_tr": wt/s, "w_st": ws/s, "w_ma": wm/s}

    p_ens = (wt*p_tr + ws*p_st + wm*p_ma) / s
    acc   = accuracy_score(y_va, (p_ens > 0.5).astype(int))
    bac   = balanced_accuracy_score(y_va, (p_ens > 0.5).astype(int))
    print(f"  {tgt}: tr_bac={tr_bac:.3f} {'✓' if tr_useful else '✗ (zeroed)'}  "
          f"w=[TR:{wt/s:.2f} ST:{ws/s:.2f} MA:{wm/s:.2f}]  "
          f"val_acc={acc:.4f}  val_bac={bac:.4f}")

joblib.dump(ensemble_weights, MODEL_DIR/"ensemble_weights_v4.pkl")


# =============================================================================
# 12d. HORIZON-SPECIFIC VOL-NORMALISED QUANTILE REGRESSORS (R1 + R2)
#
#  Each horizon uses its own feature set and its own vol denominator.
#  r21 → Xq_tr["r21"] features, normalised by vol21
#  r63 → Xq_tr["r63"] features, normalised by vol63
#  r126 → Xq_tr["r126"] features, normalised by vol63
# =============================================================================
QUANTILE_LEVELS = {"q10": LGBM_Q10_PARAMS,
                   "q50": LGBM_Q50_PARAMS,
                   "q90": LGBM_Q90_PARAMS}
lgbm_qnt = {q: {} for q in QUANTILE_LEVELS}

for q_name, q_params in QUANTILE_LEVELS.items():
    for i, tgt in enumerate(TARGETS):
        ckpt = MODEL_DIR / f"lgbm_{q_name}_{tgt}_v4e.pkl"
        if ckpt.exists():
            print(f"  Loading {q_name} [{tgt}]")
            lgbm_qnt[q_name][tgt] = joblib.load(ckpt); continue
        y_tr_vn = vn_tr[:, i]
        y_va_vn = vn_va[:, i]
        clip = np.percentile(np.abs(y_tr_vn[np.isfinite(y_tr_vn)]), 99)
        y_tr_vn = np.clip(y_tr_vn, -clip, clip)
        print(f"Training {q_name} [{tgt}]  "
              f"features={Xq_tr[tgt].shape[1]}  "
              f"scale=vol21×√({HORIZON_MAP[tgt]}/21)={HORIZON_VOL_SCALE[tgt]:.3f}...")
        reg = lgb.LGBMRegressor(**q_params)
        reg.fit(Xq_tr[tgt], y_tr_vn,
                eval_set=[(Xq_va[tgt], y_va_vn)],
                callbacks=[lgb.early_stopping(80,verbose=False),
                           lgb.log_evaluation(300)])
        lgbm_qnt[q_name][tgt] = reg; joblib.dump(reg, ckpt)
print("Quantile regressors ready.")


# =============================================================================
# 12e. CONFORMALIZED QUANTILE REGRESSION (CQR)  — R3
#
#  Uses the calibration (val) set to compute additive correction offsets
#  so that the final intervals achieve exactly 80% empirical coverage
#  on held-out data. No model retraining required.
#
#  For target coverage α (here 0.80):
#    - Compute residuals: r_low[i] = q10_pred[i] - y_true[i]
#                         r_high[i] = y_true[i] - q90_pred[i]
#    - CQR score: s[i] = max(r_low[i], r_high[i])
#    - Correction: q̂ = quantile(s, ceil((n+1)(1-α)/n))
#    - Final interval: [q10_pred - q̂,  q90_pred + q̂]
# =============================================================================
cqr_offsets = {}  # {tgt: scalar correction to add/subtract from q10/q90}

print("\nComputing CQR calibration offsets on val set...")
for i, tgt in enumerate(TARGETS):
    y_val_vn = vn_va[:, i]
    cv_val   = vol_va[tgt].clip(1e-6)

    q10_vn = lgbm_qnt["q10"][tgt].predict(Xq_va[tgt])
    q90_vn = lgbm_qnt["q90"][tgt].predict(Xq_va[tgt])

    # Rescale to raw return space for score computation
    y_raw   = y_val_vn * cv_val
    q10_raw = q10_vn   * cv_val
    q90_raw = q90_vn   * cv_val

    # CQR nonconformity scores
    scores = np.maximum(q10_raw - y_raw, y_raw - q90_raw)

    # Target coverage = 0.80 → α = 0.20
    alpha  = 0.20
    n      = len(scores)
    level  = np.ceil((n + 1) * (1 - alpha)) / n
    level  = min(level, 1.0)
    q_hat  = np.quantile(scores, level)

    cqr_offsets[tgt] = float(q_hat)

    # Verify coverage on val set
    q10_cal = q10_raw - q_hat
    q90_cal = q90_raw + q_hat
    cov = np.mean((y_raw >= q10_cal) & (y_raw <= q90_cal))
    print(f"  {tgt}: raw_cov_before={np.mean((y_raw>=q10_raw)&(y_raw<=q90_raw)):.3f}  "
          f"q̂={q_hat:.5f}  cov_after={cov:.3f}")

joblib.dump(cqr_offsets, MODEL_DIR / "cqr_offsets_v4b.pkl")
print("CQR offsets saved.")


# =============================================================================
# 13. EVALUATION
# =============================================================================

# Transformer test probabilities
transformer.eval()
tr_test_probs = []
with torch.no_grad():
    for xb, _, __, ___ in tqdm(test_dl, desc="Transformer test probs", leave=False):
        tr_test_probs.append(transformer(xb.to(DEVICE)).sigmoid().cpu().numpy())
tr_test_probs = np.vstack(tr_test_probs)

lbl_te_arr = np.vstack([np.array(s[1]) for s in test_ds.samples])
vn_te_arr  = np.vstack([np.array(s[3]) for s in test_ds.samples])


# ── 13a. Direction Evaluation ────────────────────────────────────────────────
def evaluate_direction(ew, clf, mac, tr_probs, Xs_te, Xm_te, lbl_te):
    print("\n" + "="*62)
    results = {}
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for i, tgt in enumerate(TARGETS):
        y  = lbl_te[:, i].astype(int)
        pt = tr_probs[:, i]
        ps = clf[tgt].predict_proba(Xs_te)[:, 1]
        pm = mac[tgt].predict_proba(Xm_te)[:, 1]
        w  = ew[tgt]
        pe = w["w_tr"]*pt + w["w_st"]*ps + w["w_ma"]*pm

        acc_t  = accuracy_score(y, (pt > 0.5).astype(int))
        acc_s  = accuracy_score(y, (ps > 0.5).astype(int))
        acc_m  = accuracy_score(y, (pm > 0.5).astype(int))
        acc_e  = accuracy_score(y, (pe > 0.5).astype(int))
        bac_t  = balanced_accuracy_score(y, (pt > 0.5).astype(int))
        bac_e  = balanced_accuracy_score(y, (pe > 0.5).astype(int))

        results[tgt] = dict(transformer=acc_t, lgbm_stock=acc_s,
                            lgbm_macro=acc_m, ensemble=acc_e,
                            bac_transformer=bac_t, bac_ensemble=bac_e)

        print(f"Horizon: {tgt}")
        print(f"  Transformer  acc={acc_t:.4f}  bac={bac_t:.4f}  "
              f"w={w['w_tr']:.2f}")
        print(f"  LGBM(stock)  acc={acc_s:.4f}  w={w['w_st']:.2f}")
        print(f"  LGBM(macro)  acc={acc_m:.4f}  w={w['w_ma']:.2f}")
        print(f"  Ensemble     acc={acc_e:.4f}  bac={bac_e:.4f}")
        pred_e = (pe > 0.5).astype(int)
        print(classification_report(y, pred_e, target_names=["Down","Up"], digits=4))

        cm = confusion_matrix(y, pred_e)
        ax = axes[i]
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0,1]); ax.set_yticks([0,1])
        ax.set_xticklabels(["Down","Up"]); ax.set_yticklabels(["Down","Up"])
        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(cm[r,c]), ha="center", va="center",
                        color="white" if cm[r,c]>cm.max()/2 else "black")
        ax.set_title(f"{tgt}  acc={acc_e:.3f}  bac={bac_e:.3f}")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(MODEL_DIR/"confusion_v4.png", dpi=120)
    plt.show()

    print("\nSUMMARY")
    print(pd.DataFrame(results).T.to_string(float_format="{:.4f}".format))
    return results


dir_results = evaluate_direction(
    ensemble_weights, lgbm_clf, lgbm_mac,
    tr_test_probs, Xs_te, Xm_te, lbl_te_arr
)


# ── 13b. Quantile Regression Evaluation ──────────────────────────────────────
def winkler_score(y, q_lo, q_hi, alpha=0.20):
    """
    Winkler score: width + penalty for misses. Lower = better.
    width + (2/alpha)*(q_lo-y) if y<q_lo else (2/alpha)*(y-q_hi) if y>q_hi
    """
    width   = q_hi - q_lo
    pen_lo  = np.where(y < q_lo, (2/alpha)*(q_lo - y), 0)
    pen_hi  = np.where(y > q_hi, (2/alpha)*(y - q_hi), 0)
    return np.mean(width + pen_lo + pen_hi)


def evaluate_quantile(qnt, Xq_te, vn_te, vol_te, cqr_offsets):
    print("\n" + "="*62)
    print("QUANTILE REGRESSION EVALUATION (horizon-matched vol-norm + CQR)")
    print("="*62)
    results = {}
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    for i, tgt in enumerate(TARGETS):
        y_vn  = vn_te[:, i]
        cv    = vol_te[tgt].clip(1e-6)

        q10_vn = qnt["q10"][tgt].predict(Xq_te[tgt])
        q50_vn = qnt["q50"][tgt].predict(Xq_te[tgt])
        q90_vn = qnt["q90"][tgt].predict(Xq_te[tgt])

        # Clip OOD extrapolation — same cap as inference
        VN_CLIP = 10.0
        q10_vn = np.clip(q10_vn, -VN_CLIP, VN_CLIP)
        q50_vn = np.clip(q50_vn, -VN_CLIP, VN_CLIP)
        q90_vn = np.clip(q90_vn, -VN_CLIP, VN_CLIP)

        # Rescale to raw return space
        y_raw   = y_vn    * cv
        q10_raw = q10_vn  * cv
        q50_raw = q50_vn  * cv
        q90_raw = q90_vn  * cv

        # Raw (uncalibrated) coverage
        raw_cov = np.mean((y_raw >= q10_raw) & (y_raw <= q90_raw))

        # CQR-calibrated intervals (R3)
        offset   = cqr_offsets[tgt]
        q10_cal  = q10_raw - offset
        q90_cal  = q90_raw + offset
        cal_cov  = np.mean((y_raw >= q10_cal) & (y_raw <= q90_cal))

        mae     = mean_absolute_error(y_raw, q50_raw)
        rmse    = np.sqrt(mean_squared_error(y_raw, q50_raw))
        r2      = r2_score(y_raw, q50_raw)
        dir_acc = np.mean((q50_raw > 0) == (y_raw > 0))
        spread  = np.std(q50_raw)
        winkler_raw = winkler_score(y_raw, q10_raw, q90_raw)
        winkler_cal = winkler_score(y_raw, q10_cal, q90_cal)

        results[tgt] = dict(
            mae=mae, rmse=rmse, r2=r2, dir_acc=dir_acc,
            coverage_raw=raw_cov, coverage_cqr=cal_cov,
            winkler_raw=winkler_raw, winkler_cqr=winkler_cal,
            interval_raw=np.mean(q90_raw-q10_raw),
            interval_cqr=np.mean(q90_cal-q10_cal),
            pred_spread=spread,
        )

        print(f"\nHorizon: {tgt}  (scale=vol21×{HORIZON_VOL_SCALE[tgt]:.3f})")
        print(f"  MAE         : {mae:.5f}")
        print(f"  RMSE        : {rmse:.5f}")
        print(f"  R²          : {r2:.4f}  {'✓' if r2>0 else '✗'}")
        print(f"  Dir acc     : {dir_acc:.4f}")
        print(f"  Coverage raw: {raw_cov:.3f}  → CQR: {cal_cov:.3f}  (target 0.80)")
        print(f"  Width   raw : {np.mean(q90_raw-q10_raw):.5f}  → CQR: {np.mean(q90_cal-q10_cal):.5f}")
        print(f"  Winkler raw : {winkler_raw:.5f}  → CQR: {winkler_cal:.5f}  (lower=better)")
        print(f"  Pred σ      : {spread:.5f}  {'✓ discriminating' if spread>0.005 else '✗ collapsed'}")

        # Top plot: raw quantile scatter
        ax = axes[0, i]
        idx = np.random.choice(len(y_raw), size=min(2000,len(y_raw)), replace=False)
        si  = np.argsort(y_raw[idx])
        ax.scatter(y_raw[idx][si], q50_raw[idx][si], s=4, alpha=0.3,
                   label="q50", color="#3498db")
        ax.fill_between(y_raw[idx][si], q10_raw[idx][si], q90_raw[idx][si],
                        alpha=0.2, color="#e67e22", label=f"raw [{raw_cov:.2f}]")
        lim = np.abs(y_raw).max() * 1.05
        ax.plot([-lim,lim],[-lim,lim],"r--",lw=1)
        ax.set_xlim(-lim,lim); ax.set_ylim(-lim*1.5,lim*1.5)
        ax.set_title(f"{tgt} Raw  R²={r2:.3f}")
        ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
        ax.legend(fontsize=7)

        # Bottom plot: CQR-calibrated intervals
        ax2 = axes[1, i]
        ax2.scatter(y_raw[idx][si], q50_raw[idx][si], s=4, alpha=0.3,
                    label="q50", color="#3498db")
        ax2.fill_between(y_raw[idx][si], q10_cal[idx][si], q90_cal[idx][si],
                         alpha=0.2, color="#27ae60", label=f"CQR [{cal_cov:.2f}]")
        ax2.plot([-lim,lim],[-lim,lim],"r--",lw=1)
        ax2.set_xlim(-lim,lim); ax2.set_ylim(-lim*1.5,lim*1.5)
        ax2.set_title(f"{tgt} CQR-calibrated")
        ax2.set_xlabel("Actual"); ax2.set_ylabel("Predicted")
        ax2.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(MODEL_DIR/"quantile_v4b.png", dpi=120)
    plt.show()
    print("\n", pd.DataFrame(results).T.to_string(float_format="{:.5f}".format))
    return results


quant_results = evaluate_quantile(lgbm_qnt, Xq_te, vn_te_arr, vol_te, cqr_offsets)


# ── 13c. Feature Importance ──────────────────────────────────────────────────
fig, axes = plt.subplots(3, 3, figsize=(20, 15))
for i, tgt in enumerate(TARGETS):
    pd.Series(lgbm_clf[tgt].feature_importances_, index=stock_names) \
      .nlargest(15).sort_values().plot.barh(ax=axes[0,i])
    axes[0,i].set_title(f"Stock Clf – {tgt}")
    pd.Series(lgbm_mac[tgt].feature_importances_, index=macro_names) \
      .sort_values().plot.barh(ax=axes[1,i])
    axes[1,i].set_title(f"Macro Clf – {tgt}")
    qnames = QUANT_FEATURES_MAP[tgt]
    pd.Series(lgbm_qnt["q50"][tgt].feature_importances_, index=qnames) \
      .nlargest(15).sort_values().plot.barh(ax=axes[2,i])
    axes[2,i].set_title(f"q50 Reg – {tgt}")
plt.tight_layout()
plt.savefig(MODEL_DIR/"importance_v4.png", dpi=120)
plt.show()


# =============================================================================
# 14. PREDICTION FUNCTION
# =============================================================================
def predict(
    ticker: str,
    transformer         = transformer,
    lgbm_clf            = lgbm_clf,
    lgbm_mac            = lgbm_mac,
    lgbm_qnt            = lgbm_qnt,
    ensemble_weights    = ensemble_weights,
    cqr_offsets         = cqr_offsets,
    scaler              = scaler,
    df_macro_feat       = df_macro_feat,
    seq_len: int        = SEQ_LEN,
    lookback_days: int  = 400,
    verbose: bool       = True,
) -> dict:
    end   = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.today() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")

    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if raw.empty: raise ValueError(f"No data for '{ticker}'")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw.columns = raw.columns.str.lower()
    raw = raw[["open","high","low","close","volume"]].copy()
    raw["ticker"] = ticker; raw["sector"] = sector_map.get(ticker,"Unknown")
    raw.index.name = "date"
    df = raw.reset_index()

    df_f = engineer_features(df)
    # Cross-sectional features: neutral for single-ticker inference
    df_f["sector_rank"]     = 0.5
    df_f["sector_rank_126"] = 0.5
    df_f["cross_zscore"]    = 0.0
    df_f = merge_macro(df_f, df_macro_feat)
    df_f = add_oil_features(df_f)   # sector-weighted oil at inference
    df_f.replace([np.inf,-np.inf], np.nan, inplace=True)
    df_f.dropna(subset=TCN_FEATURES, inplace=True)

    if len(df_f) < seq_len:
        raise ValueError(f"Need {seq_len} rows; got {len(df_f)}")

    # Extract raw values BEFORE scaling — vol21 is in TCN_FEATURES and will be
    # z-scored by scaler.transform(). Reading it after scaling gives a z-score
    # (~1.6) not a daily vol (~0.012), which blows up the rescaling by 100×.
    current_close = float(df_f.iloc[-1]["close"])
    v21_raw       = df_f.iloc[-1]["vol21"]
    current_vol21 = float(v21_raw) if pd.notna(v21_raw) and v21_raw > 0 else 0.01

    # Scale AFTER extracting raw vol
    df_f[TCN_FEATURES] = scaler.transform(df_f[TCN_FEATURES])
    window = df_f.iloc[-seq_len:]

    x_in = torch.tensor(
        window[TCN_FEATURES].values.astype(np.float32)
    ).unsqueeze(0).to(DEVICE)

    transformer.eval()
    with torch.no_grad():
        logits   = transformer(x_in)
        emb_np   = transformer.embed(x_in).cpu().numpy()
        p_tr     = logits.sigmoid().cpu().numpy()[0]

    last_stock = df_f.iloc[[-1]][STOCK_FEATURES].values.astype(np.float32)
    last_macro = df_f.iloc[[-1]][MACRO_FEATURES].values.astype(np.float32)
    last_quant = {t: df_f.iloc[[-1]][QUANT_FEATURES_MAP[t]].values.astype(np.float32)
                  for t in TARGETS}

    X_stock = np.hstack([emb_np, last_stock])

    output = {}; rows = []

    for i, tgt in enumerate(TARGETS):
        p_st  = lgbm_clf[tgt].predict_proba(X_stock)[0, 1]
        p_ma  = lgbm_mac[tgt].predict_proba(last_macro)[0, 1]
        w     = ensemble_weights[tgt]
        p_ens = w["w_tr"]*p_tr[i] + w["w_st"]*p_st + w["w_ma"]*p_ma

        # Horizon-scaled rescaling: pred_return = pred_vn × vol21 × sqrt(h/21)
        cv     = current_vol21 * HORIZON_VOL_SCALE[tgt]
        offset = cqr_offsets[tgt]

        q10_vn = float(lgbm_qnt["q10"][tgt].predict(last_quant[tgt])[0])
        q50_vn = float(lgbm_qnt["q50"][tgt].predict(last_quant[tgt])[0])
        q90_vn = float(lgbm_qnt["q90"][tgt].predict(last_quant[tgt])[0])

        # Clip to ±10 vol-units before rescaling.
        # LGBM extrapolates freely on OOD features → 163-sigma predictions.
        # ±10 vol-units = ±12/21/29% max return for r21/r63/r126 — 3-sigma cap.
        VN_CLIP = 10.0
        q10_vn = np.clip(q10_vn, -VN_CLIP, VN_CLIP)
        q50_vn = np.clip(q50_vn, -VN_CLIP, VN_CLIP)
        q90_vn = np.clip(q90_vn, -VN_CLIP, VN_CLIP)

        # Rescale to log-return space and apply CQR correction
        r10 = q10_vn * cv - offset
        r50 = q50_vn * cv
        r90 = q90_vn * cv + offset

        # Blend regressor sign into direction
        REG_BLEND  = 0.15
        p_reg_sign = 1.0 if r50 > 0 else 0.0
        p_final    = (1 - REG_BLEND) * p_ens + REG_BLEND * p_reg_sign

        direction  = "UP" if p_final > 0.5 else "DOWN"
        margin     = abs(p_final - 0.5)
        confidence = "HIGH" if margin > 0.15 else ("MEDIUM" if margin > 0.07 else "LOW")

        # Force return sign to match direction
        if (direction == "UP") != (r50 > 0):
            half = abs(r90 - r10) / 2
            r50  =  abs(r50) if direction == "UP" else -abs(r50)
            r10, r90 = r50 - half, r50 + half

        p50 = round(current_close * np.exp(r50), 2)

        output[tgt] = dict(
            direction        = direction,
            prob_up          = round(float(p_final), 4),
            confidence       = confidence,
            current_price    = round(current_close, 2),
            predicted_price  = p50,
            predicted_return = round(r50 * 100, 2),   # in % for readability
            horizon_days     = HORIZON_MAP[tgt],
        )
        rows.append({
            "Horizon"        : tgt,
            "Days"           : HORIZON_MAP[tgt],
            "Direction"      : direction,
            "P(Up)"          : f"{p_final:.2%}",
            "Confidence"     : confidence,
            "Current \u20b9" : f"{current_close:,.2f}",
            "Predicted \u20b9": f"{p50:,.2f}",
            "Est. Gain/Loss" : f"{r50*100:+.2f}%",
        })

    if verbose:
        print(f"\n{'─'*80}")
        print(f"  {ticker}  ({sector_map.get(ticker,'?')})  "
              f"as of {df_f.iloc[-1]['date'].date()}  "
              f"current \u20b9{current_close:,.2f}")
        print(f"{'─'*80}")
        print(pd.DataFrame(rows).set_index("Horizon").to_string())
        print(f"{'─'*80}")
        tw = {t: ensemble_weights[t]['w_tr'] for t in TARGETS}
        print(f"  Transformer weights: {tw}")
    return output


PREDICT_TICKER = os.environ.get("PREDICT_TICKER", "TCS.NS")
print(f"\nTesting predict() on {PREDICT_TICKER} ...")
result = predict(PREDICT_TICKER)
print(json.dumps(result, indent=2))


# =============================================================================
# 15. BATCH PREDICTION
# =============================================================================
def predict_all(tickers=TICKERS, verbose=False):
    records = []
    for ticker in tqdm(tickers, desc="Predicting"):
        try:
            res = predict(ticker, verbose=verbose)
            row = {"ticker": ticker, "sector": sector_map[ticker]}
            for tgt, info in res.items():
                row[f"{tgt}_direction"]       = info["direction"]
                row[f"{tgt}_prob_up"]         = f"{info['prob_up']:.2%}"
                row[f"{tgt}_confidence"]      = info["confidence"]
                row[f"{tgt}_current_price"]   = info["current_price"]
                row[f"{tgt}_predicted_price"] = info["predicted_price"]
                row[f"{tgt}_est_gain_loss"]   = f"{info['predicted_return']:+.2f}%"
            records.append(row)
        except Exception as e:
            print(f"  \u2717 {ticker}: {e}")
    return pd.DataFrame(records).set_index("ticker")


if os.environ.get("RUN_BATCH_PREDICTIONS", "1") == "1":
    print("\nRunning batch predictions...")
    batch_df = predict_all(verbose=False)
    print("\n" + "="*90)
    print("BATCH PREDICTION SUMMARY")
    print("="*90)
    print(batch_df.to_string())
    batch_df.to_csv(MODEL_DIR/"latest_predictions_v4.csv")
    print(f"\nSaved \u2192 {MODEL_DIR/'latest_predictions_v4.csv'}")


    # =============================================================================
    # 16. VISUALISATION — Current vs Predicted Price
    # =============================================================================
    fig, axes = plt.subplots(1, 3, figsize=(22, 8))
    for ax, tgt in zip(axes, TARGETS):
        tp   = batch_df.index.tolist()
        x    = np.arange(len(tp))
        cur  = batch_df[f"{tgt}_current_price"].values
        pred = batch_df[f"{tgt}_predicted_price"].values
        dirs = batch_df[f"{tgt}_direction"].values
        bc   = ["#2ecc71" if d=="UP" else "#e74c3c" for d in dirs]

        width = 0.35
        ax.bar(x - width/2, cur,  width, label="Current",   color="#3498db", alpha=0.7)
        ax.bar(x + width/2, pred, width, label="Predicted", color=bc,        alpha=0.85)

        # Annotate gain/loss % above each predicted bar
        for xi, (c_val, p_val, d) in enumerate(zip(cur, pred, dirs)):
            ret = (p_val / c_val - 1) * 100
            ax.text(xi + width/2, p_val * 1.005, f"{ret:+.1f}%",
                    ha="center", va="bottom", fontsize=6.5,
                    color="#27ae60" if d=="UP" else "#c0392b")

        ax.set_xticks(x)
        ax.set_xticklabels([t.replace(".NS","") for t in tp], rotation=45, ha="right")
        ax.set_ylabel("Price (\u20b9)")
        ax.set_title(f"{tgt} ({HORIZON_MAP[tgt]}d)\n\U0001f7e2=UP  \U0001f534=DOWN")
        ax.legend(fontsize=8)

    plt.suptitle("Predicted Prices — Temporal Transformer Ensemble", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(MODEL_DIR/"price_predictions_v4b.png", dpi=120, bbox_inches="tight")
    plt.show()
print("\nDone. All outputs \u2192 models/")
