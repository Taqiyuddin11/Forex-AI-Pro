from __future__ import annotations
import numpy as np
import pandas as pd

FEATURES = [
    "return_1", "return_3", "return_5",
    "ema_10_gap", "ema_20_gap", "ema_50_gap",
    "rsi_14", "macd", "macd_signal", "macd_hist",
    "bb_position", "bb_width", "atr_pct",
    "volatility_10", "volatility_20",
    "high_low_range", "close_open_change",
]

def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def build_features(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    df["return_1"] = close.pct_change(1)
    df["return_3"] = close.pct_change(3)
    df["return_5"] = close.pct_change(5)

    for period in (10, 20, 50):
        ema = close.ewm(span=period, adjust=False).mean()
        df[f"ema_{period}_gap"] = close / ema - 1

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    df["rsi_14"] = _rsi(close, 14)

    middle = close.rolling(20).mean()
    std = close.rolling(20).std()
    upper = middle + 2 * std
    lower = middle - 2 * std
    width = (upper - lower).replace(0, np.nan)
    df["bb_position"] = (close - lower) / width
    df["bb_width"] = width / middle.replace(0, np.nan)

    prev_close = close.shift(1)
    true_range = pd.concat(
        [(high-low), (high-prev_close).abs(), (low-prev_close).abs()], axis=1
    ).max(axis=1)
    atr = true_range.rolling(14).mean()
    df["atr_pct"] = atr / close

    daily_returns = close.pct_change()
    df["volatility_10"] = daily_returns.rolling(10).std()
    df["volatility_20"] = daily_returns.rolling(20).std()
    df["high_low_range"] = (high - low) / close
    df["close_open_change"] = (close - open_) / open_

    return df.replace([np.inf, -np.inf], np.nan)

def make_learning_frame(data: pd.DataFrame) -> pd.DataFrame:
    """Target=1 when the next candle closes higher than the current close."""
    features = build_features(data)
    features["target"] = (features["close"].shift(-1) > features["close"]).astype(int)
    # Last row has no known next-candle label.
    features.loc[features.index[-1], "target"] = np.nan
    return features.dropna(subset=FEATURES + ["target"])
