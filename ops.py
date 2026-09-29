"""Causal operators for factor expressions.

Operator names and semantics follow phandas-modify
(https://github.com/LionHYE/phandas-modify), so any expression that passes
this pipeline can be pasted into phandas directly:

    from phandas import *
    factor = reverse(ts_delta(close, 5))

All time-series ops are strictly backward-looking (rolling / shift only).
All inputs/outputs are pandas DataFrames shaped (dates x symbols).
"""
import numpy as np
import pandas as pd

EPS = 1e-9

# ---- arithmetic (phandas: add / subtract / multiply / divide) ----
def add(x, y):
    return x + y

def subtract(x, y):
    return x - y

def multiply(x, y):
    return x * y

def divide(x, y):
    # phandas: division by 0 -> NaN
    y = y.where(y.abs() > EPS)
    return x / y

# ---- elementary math (phandas: reverse / sign / s_log_1p) ----
def reverse(x):
    return -x

def sign(x):
    return np.sign(x)

def s_log_1p(x):
    # phandas: sign(x) * ln(1 + |x|)
    return np.log1p(x.abs()) * np.sign(x)

# ---- cross-sectional (phandas: rank / zscore) ----
def rank(x):
    return x.rank(axis=1, pct=True)

def zscore(x):
    mu = x.mean(axis=1)
    sd = x.std(axis=1)
    return x.sub(mu, axis=0).div(sd + EPS, axis=0)

# ---- time-series, causal (phandas: ts_*) ----
def ts_delay(x, w):
    return x.shift(int(w))

def ts_delta(x, w):
    return x - x.shift(int(w))

def ts_mean(x, w):
    return x.rolling(int(w), min_periods=int(w)).mean()

def ts_std_dev(x, w):
    return x.rolling(int(w), min_periods=int(w)).std()

def ts_sum(x, w):
    return x.rolling(int(w), min_periods=int(w)).sum()

def ts_min(x, w):
    return x.rolling(int(w), min_periods=int(w)).min()

def ts_max(x, w):
    return x.rolling(int(w), min_periods=int(w)).max()

def _windows(x, w):
    """(values, windows[n-w+1, k, w], window-has-nonfinite mask)."""
    vals = x.to_numpy(dtype=float)
    win = np.lib.stride_tricks.sliding_window_view(vals, w, axis=0)
    bad = ~np.isfinite(win).all(axis=-1)
    return vals, win, bad


def _from_windows(x, w, body, bad):
    out = np.full(x.shape, np.nan)
    if len(body):
        out[w - 1:] = np.where(bad, np.nan, body)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def ts_rank(x, w):
    """Fraction of the previous w-1 values strictly below the current one."""
    w = int(w)
    if len(x) < w:
        return pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    _, win, bad = _windows(x, w)
    with np.errstate(invalid="ignore"):
        body = (win[..., :-1] < win[..., -1:]).mean(axis=-1)
    return _from_windows(x, w, body, bad)

def ts_zscore(x, w):
    w = int(w)
    mu = x.rolling(w, min_periods=w).mean()
    sd = x.rolling(w, min_periods=w).std()
    return (x - mu) / (sd + EPS)

def ts_av_diff(x, w):
    w = int(w)
    return x - x.rolling(w, min_periods=w).mean()

def ts_decay_linear(x, w):
    """Linearly weighted mean over w bars (newest weight w)."""
    w = int(w)
    if len(x) < w:
        return pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    wts = np.arange(1, w + 1, dtype=float)
    _, win, bad = _windows(x, w)
    body = np.where(bad[..., None], 0.0, win) @ wts / wts.sum()
    return _from_windows(x, w, body, bad)

BINARY = ["add", "subtract", "multiply", "divide"]
UNARY = ["reverse", "sign", "s_log_1p", "rank", "zscore"]
TS = ["ts_delay", "ts_delta", "ts_mean", "ts_std_dev", "ts_sum", "ts_min",
      "ts_max", "ts_rank", "ts_zscore", "ts_av_diff", "ts_decay_linear"]

# Dimensionless terminals for GP generation
TERMINALS = ["returns", "log_ret", "body", "hl_range", "upper_wick",
             "lower_wick", "close_pos", "rel_dvol", "log_dvol", "funding", "oi_chg"]

# Raw OHLCV terminals (only in manually parsed expressions, never generated)
RAW_TERMINALS = ["open", "high", "low", "close", "volume", "dollar_volume"]

# Unit strings for all terminals
UNITS = {
    "returns": "ret",
    "log_ret": "ret",
    "body": "ret",
    "hl_range": "ret",
    "upper_wick": "ret",
    "lower_wick": "ret",
    "funding": "funding",
    "oi_chg": "oi",
    "close_pos": "score",
    "rel_dvol": "ratio",
    "log_dvol": "logsize",
    "open": "price",
    "high": "price",
    "low": "price",
    "close": "price",
    "volume": "volume",
    "dollar_volume": "dollar",
}

# Terminals that are guaranteed non-negative
NONNEG_TERMINALS = {"hl_range", "upper_wick", "lower_wick", "close_pos",
                    "rel_dvol", "log_dvol", "open", "high", "low", "close",
                    "volume", "dollar_volume"}

WINDOWS = [3, 5, 10, 20, 60]

OPS = {name: obj for name, obj in list(globals().items())
       if callable(obj) and name in BINARY + UNARY + TS}
