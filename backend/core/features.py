import json
import warnings

import numpy as np
import pandas as pd

# Requires at least 500 rows of history before computing features.
MIN_ROWS = 500
REQUIRED_COLS = ["Open", "High", "Low", "Close", "Volume"]

VOL_WINDOW = 20
SMA_FAST, SMA_SLOW = 5, 20
RSI_PERIOD = 14
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9

RET5_PCTS = [10, 35, 65, 90]
RET3_PCTS = [100 / 3, 200 / 3]
VOL3_PCTS = [100 / 3, 200 / 3]
RSI_PCTS = [100 / 3, 200 / 3]

VOLUME_LOW, VOLUME_HIGH = 0.8, 1.5
TREND_FLAT_BAND = 0.005

LABEL_HORIZON = 5
LABEL_THRESH_MULT = 0.5

MAX_ABS_RET = 0.20

RET5_NAMES = ["Big down", "Down", "Flat", "Up", "Big up"]
RSI_NAMES = ["Low", "Mid", "High"]


# Raised when the data is too short or malformed.
class InsufficientDataError(ValueError):
    pass


def _validate(df: pd.DataFrame, min_rows: int) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise InsufficientDataError("Input must be a pandas DataFrame.")
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise InsufficientDataError(f"Missing columns: {missing}")
    if len(df) < min_rows:
        raise InsufficientDataError(
            f"Insufficient data: {len(df)} rows, need at least {min_rows}."
        )

    out = df.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index)
    if out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    out = out[~out.index.duplicated(keep="last")].sort_index()

    if out[REQUIRED_COLS].isna().any().any():
        raise InsufficientDataError(
            "NaN values in OHLCV. Clean them in data_loader.py (use .ffill())."
        )
    if (out["Close"] <= 0).any():
        raise InsufficientDataError("Non-positive Close prices found.")

    daily = out["Close"].pct_change().abs()
    if (daily > MAX_ABS_RET).any():
        bad = daily[daily > MAX_ABS_RET].index[0].date()
        warnings.warn(
            f"Daily return above {MAX_ABS_RET:.0%} (first on {bad}). "
            "Check that data_loader uses split/dividend-adjusted prices "
            "(auto_adjust=True)."
        )
    return out


# Adds the indicator columns and drops the warm-up rows.
def add_indicators(df: pd.DataFrame, min_rows: int = MIN_ROWS) -> pd.DataFrame:
    out = _validate(df, min_rows)
    close, volume = out["Close"], out["Volume"].astype(float)

    # Computes the daily return and its 20-day volatility.
    out["ret"] = close.pct_change()
    out["vol20"] = out["ret"].rolling(VOL_WINDOW, min_periods=VOL_WINDOW).std()

    out["sma5"] = close.rolling(SMA_FAST, min_periods=SMA_FAST).mean()
    out["sma20"] = close.rolling(SMA_SLOW, min_periods=SMA_SLOW).mean()

    # Computes RSI from smoothed average gains and losses.
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / RSI_PERIOD, min_periods=RSI_PERIOD, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / RSI_PERIOD, min_periods=RSI_PERIOD, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = rsi.where(~((avg_loss == 0.0) & avg_gain.notna()), 100.0)
    rsi = rsi.where(~((avg_loss == 0.0) & (avg_gain == 0.0)), 50.0)
    out["rsi"] = rsi

    ema_fast = close.ewm(span=MACD_FAST, min_periods=MACD_FAST, adjust=False).mean()
    ema_slow = close.ewm(span=MACD_SLOW, min_periods=MACD_SLOW, adjust=False).mean()
    out["macd"] = ema_fast - ema_slow
    out["macd_signal"] = out["macd"].ewm(
        span=MACD_SIGNAL, min_periods=MACD_SIGNAL, adjust=False
    ).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    avg_vol = volume.rolling(VOL_WINDOW, min_periods=VOL_WINDOW).mean()
    out["vol_ratio"] = volume / avg_vol.replace(0.0, np.nan)

    indicator_cols = [
        "ret", "vol20", "sma5", "sma20", "rsi",
        "macd", "macd_signal", "macd_hist", "vol_ratio",
    ]
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.dropna(subset=indicator_cols)
    if out.empty:
        raise InsufficientDataError("No rows left after dropping indicator warm-up.")
    return out


# Accepts either raw price data or data that already has indicators.
def _ensure_indicators(df: pd.DataFrame) -> pd.DataFrame:
    needed = {"ret", "vol20", "sma5", "sma20", "rsi", "macd_hist", "vol_ratio"}
    if needed.issubset(df.columns):
        return df
    return add_indicators(df, min_rows=SMA_SLOW + MACD_SLOW + MACD_SIGNAL + 1)


def fit_bins(train_df: pd.DataFrame, min_rows: int = MIN_ROWS) -> dict:
    if not {"ret", "vol20", "rsi"}.issubset(train_df.columns):
        feats = add_indicators(train_df, min_rows=min_rows)
    else:
        feats = _validate_enriched(train_df, min_rows)

    ret = feats["ret"].to_numpy()
    vol = feats["vol20"].to_numpy()
    rsi = feats["rsi"].to_numpy()

    # Learns the cut points and the Up threshold from the training rows only.
    edges = {
        "ret5": _pcts(ret, RET5_PCTS),
        "ret3": _pcts(ret, RET3_PCTS),
        "vol3": _pcts(vol, VOL3_PCTS),
        "rsi3": _pcts(rsi, RSI_PCTS),
        "volume_low": VOLUME_LOW,
        "volume_high": VOLUME_HIGH,
        "trend_flat_band": TREND_FLAT_BAND,
        "label_thresh": float(LABEL_THRESH_MULT * np.std(ret) * np.sqrt(LABEL_HORIZON)),
        "n_train_rows": int(len(feats)),
        "train_start": str(feats.index[0].date()),
        "train_end": str(feats.index[-1].date()),
    }

    for key in ("ret5", "ret3", "vol3", "rsi3"):
        cuts = edges[key]
        if len(set(cuts)) < len(cuts):
            warnings.warn(
                f"fit_bins: duplicate edges in '{key}' {cuts}; a bin will be empty. "
                "Make sure hmm.py smooths the emission matrix."
            )
    return edges


def _validate_enriched(df: pd.DataFrame, min_rows: int) -> pd.DataFrame:
    if len(df) < min_rows:
        raise InsufficientDataError(
            f"Insufficient data: {len(df)} rows, need at least {min_rows}."
        )
    out = df.dropna(subset=["ret", "vol20", "rsi"])
    if len(out) < min_rows - 60:
        raise InsufficientDataError("Too few valid indicator rows to fit bins.")
    return out


# Computes percentile cut points that never decrease.
def _pcts(x: np.ndarray, pcts) -> list:
    cuts = np.percentile(x, pcts)
    cuts = np.maximum.accumulate(cuts)
    return [float(c) for c in cuts]


# Turns each day into a numeric symbol for the HMM.
def make_hmm_obs(df: pd.DataFrame, edges: dict, n_symbols: int = 5):
    feats = _ensure_indicators(df)

    if n_symbols == 5:
        obs = np.digitize(feats["ret"].to_numpy(), edges["ret5"])
    elif n_symbols == 9:
        r = np.digitize(feats["ret"].to_numpy(), edges["ret3"])
        v = np.digitize(feats["vol20"].to_numpy(), edges["vol3"])
        obs = r * 3 + v
    else:
        raise ValueError("n_symbols must be 5 (V1) or 9 (V2).")

    obs = obs.astype(int)
    assert obs.min() >= 0 and obs.max() < n_symbols
    return obs, feats.index


# Labels the RSI, MACD, trend and volume of each day as text evidence for bayes.py.
def make_evidence(df: pd.DataFrame, edges: dict) -> pd.DataFrame:
    feats = _ensure_indicators(df)

    rsi_idx = np.digitize(feats["rsi"].to_numpy(), edges["rsi3"])
    rsi_lab = np.array(RSI_NAMES)[rsi_idx]

    macd_lab = np.where(feats["macd_hist"].to_numpy() > 0, "Bullish", "Bearish")

    gap = (feats["sma5"] - feats["sma20"]) / feats["sma20"]
    band = edges["trend_flat_band"]
    trend_lab = np.where(gap > band, "Up", np.where(gap < -band, "Down", "Flat"))

    vr = feats["vol_ratio"].to_numpy()
    vol_lab = np.where(
        vr < edges["volume_low"], "Low",
        np.where(vr > edges["volume_high"], "High", "Normal"),
    )

    return pd.DataFrame(
        {"RSI": rsi_lab, "MACD": macd_lab, "Trend": trend_lab, "Volume": vol_lab},
        index=feats.index,
    )


def _forward_return(df: pd.DataFrame, horizon: int) -> pd.Series:
    feats = _ensure_indicators(df)
    close = feats["Close"]
    # The forward return compares the close a few days ahead with today's close.
    fwd = close.shift(-horizon) / close - 1.0
    return fwd.iloc[:-horizon] if horizon > 0 else fwd


# Returns the actual future return that bayes.py uses for mu and sigma.
def make_forward_returns(df: pd.DataFrame, horizon: int = LABEL_HORIZON) -> pd.Series:
    fwd = _forward_return(df, horizon)
    fwd.name = "fwd_ret"
    return fwd


# Labels each day Up if the future return beats the stock's own threshold, otherwise Down.
def make_labels(df: pd.DataFrame, edges: dict, horizon: int = LABEL_HORIZON) -> pd.Series:
    fwd = _forward_return(df, horizon)
    labels = pd.Series(
        np.where(fwd > edges["label_thresh"], "Up", "Down"),
        index=fwd.index,
        name="Outcome",
    )
    return labels


def train_index_with_embargo(index: pd.DatetimeIndex, train_end, horizon: int = LABEL_HORIZON):
    # Drops the last few training days so their labels do not reach into the test period.
    idx = index[index <= pd.Timestamp(train_end)]
    return idx[:-horizon] if horizon > 0 else idx


def save_edges(edges: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(edges, f, indent=2)


def load_edges(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def _synthetic_prices(n: int = 900, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0004, 0.015, n)
    close = 100 * np.exp(np.cumsum(rets))
    high = close * (1 + rng.uniform(0, 0.01, n))
    low = close * (1 - rng.uniform(0, 0.01, n))
    open_ = np.r_[close[0], close[:-1]]
    volume = rng.integers(500_000, 2_000_000, n)
    idx = pd.bdate_range("2022-01-03", periods=n)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=idx,
    )


if __name__ == "__main__":
    raw = _synthetic_prices()
    feats = add_indicators(raw)
    train = raw.iloc[: int(len(raw) * 0.7)]

    edges = fit_bins(train)
    obs5, d5 = make_hmm_obs(raw, edges, 5)
    obs9, _ = make_hmm_obs(raw, edges, 9)
    ev = make_evidence(raw, edges)
    lab = make_labels(raw, edges)
    fwd = make_forward_returns(raw)

    print(f"raw rows={len(raw)}  after warm-up drop={len(feats)}")
    print("obs5 counts:", np.bincount(obs5, minlength=5))
    print("obs9 counts:", np.bincount(obs9, minlength=9))
    print(ev.tail(3))
    print("labels:", lab.value_counts().to_dict(), " rows:", len(lab))

    cut = raw.iloc[:700]
    f_cut, f_full = add_indicators(cut), add_indicators(raw)
    common = f_cut.index
    assert np.allclose(
        f_cut[["rsi", "macd_hist", "vol20", "vol_ratio"]].to_numpy(),
        f_full.loc[common, ["rsi", "macd_hist", "vol20", "vol_ratio"]].to_numpy(),
    ), "look-ahead detected"
    assert not feats.isna().any().any()
    assert len(obs5) == len(ev) == len(feats)
    assert lab.index[-1] < raw.index[-1]
    assert edges["train_end"] <= str(raw.index[int(len(raw) * 0.7) - 1].date())
    try:
        add_indicators(raw.iloc[:100])
        raise SystemExit("short data was not rejected")
    except InsufficientDataError as e:
        print("short-data check OK:", e)
    assert lab.index.equals(fwd.index)
    assert ((fwd > edges["label_thresh"]).to_numpy() == (lab == "Up").to_numpy()).all()
    assert edges["label_thresh"] > 0
    up_rate = (lab == "Up").mean()
    print(f"label_thresh={edges['label_thresh']:.4f}  Up rate={up_rate:.2%}")
    assert 0.1 < up_rate < 0.6
    tr_end = raw.index[int(len(raw) * 0.7) - 1]
    emb = train_index_with_embargo(feats.index, tr_end)
    assert len(emb) == (feats.index <= tr_end).sum() - LABEL_HORIZON
    print("ALL CHECKS PASSED")