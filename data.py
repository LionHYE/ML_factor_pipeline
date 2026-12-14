"""Data layer: local CSV cache first; fetch Bybit v5 kline only for missing/stale data.

Cache layout: {data_dir}/{SYMBOL}_{timeframe}.csv  (UTC index; open,high,low,close,volume,turnover)
"""
import hashlib
import json
import os
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

BYBIT_KLINE = "https://api.bybit.com/v5/market/kline"
INTERVALS = {"1d": "D", "4h": "240", "1h": "60", "15m": "15"}
BAR_MS = {"1d": 86400000, "4h": 14400000, "1h": 3600000, "15m": 900000}
COLS = ["open", "high", "low", "close", "volume", "turnover"]

# Bars per day for each timeframe
BARS_PER_DAY = {"1d": 1, "4h": 6, "1h": 24, "15m": 96}


def _http_get_json(url):
    """Helper to fetch JSON from URL. retCode != 0 raises RuntimeError."""
    with urllib.request.urlopen(url, timeout=30) as resp:
        payload = json.loads(resp.read().decode())
    if payload.get("retCode") != 0:
        raise RuntimeError(f"API error: {payload.get('retMsg')}")
    return payload


def fetch_bybit_ohlcv(symbol, timeframe="1d", start_ms=None, end_ms=None,
                      category="linear", pause=0.15):
    interval = INTERVALS[timeframe]
    end_ms = int(end_ms or time.time() * 1000)
    start_ms = int(start_ms if start_ms is not None else end_ms - 1500 * BAR_MS[timeframe])
    rows = {}
    cur_end = end_ms
    while True:
        params = {"category": category, "symbol": symbol, "interval": interval,
                  "start": start_ms, "end": cur_end, "limit": 1000}
        url = BYBIT_KLINE + "?" + urllib.parse.urlencode(params)
        payload = _http_get_json(url)
        batch = payload["result"]["list"]  # newest first
        if not batch:
            break
        for r in batch:
            rows[int(r[0])] = [float(r[1]), float(r[2]), float(r[3]),
                               float(r[4]), float(r[5]), float(r[6])]
        oldest = min(int(r[0]) for r in batch)
        if oldest <= start_ms or len(batch) < 1000:
            break
        cur_end = oldest - 1
        time.sleep(pause)
    if not rows:
        return pd.DataFrame(columns=COLS)
    df = pd.DataFrame.from_dict(rows, orient="index", columns=COLS).sort_index()
    df.index = pd.to_datetime(df.index, unit="ms", utc=True)
    return df


def load_or_fetch(symbol, timeframe="1d", data_dir="data_cache", refresh=True,
                  lookback_bars=1500, category="linear"):
    """Local file first. Fetch from Bybit only when the file is missing or stale,
    then persist -- so the network is hit only on first run or when updating."""
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, f"{symbol}_{timeframe}.csv")
    now_ms = int(time.time() * 1000)
    df = None
    if os.path.exists(path):
        df = pd.read_csv(path, index_col=0, parse_dates=True)
    if df is None or df.empty:
        df = fetch_bybit_ohlcv(symbol, timeframe,
                               now_ms - lookback_bars * BAR_MS[timeframe], now_ms, category)
        if df.empty:
            raise RuntimeError(f"no data for {symbol}")
        df.to_csv(path)
    elif refresh:
        last_ms = int(df.index[-1].timestamp() * 1000)
        if now_ms - last_ms > 2 * BAR_MS[timeframe]:
            new = fetch_bybit_ohlcv(symbol, timeframe, last_ms + 1, now_ms, category)
            if not new.empty:
                df = pd.concat([df, new])
                df = df[~df.index.duplicated(keep="last")].sort_index()
                df.to_csv(path)
    # drop possibly-unfinished current bar
    if len(df):
        last_ms = int(df.index[-1].timestamp() * 1000)
        if now_ms - last_ms < BAR_MS[timeframe]:
            df = df.iloc[:-1]
    return df


def derive_fields(raw, timeframe="1d", universe_cfg=None):
    """Derive factor fields from raw OHLCV.

    raw: dict with DataFrames open, high, low, close, volume, and optionally funding, open_interest.
    universe_cfg: optional dict with min_history_bars, window_bars, min_daily_dollar_volume.
    Returns: dict with raw fields plus derived fields.
    """
    result = {}

    # Copy raw fields
    for k in ["open", "high", "low", "close", "volume"]:
        result[k] = raw[k]

    close = raw["close"]
    open_ = raw["open"]
    high = raw["high"]
    low = raw["low"]
    volume = raw["volume"]

    # Derived fields
    result["returns"] = close.pct_change()
    result["log_ret"] = np.log(close).diff()
    result["dollar_volume"] = volume * close

    # body = (close - open) / open
    result["body"] = (close - open_) / open_

    # hl_range = (high - low) / close
    result["hl_range"] = (high - low) / close

    # upper_wick = (high - max(open, close)) / close
    result["upper_wick"] = (high - np.fmax(open_.values, close.values)) / close

    # lower_wick = (min(open, close) - low) / close
    result["lower_wick"] = (np.fmin(open_.values, close.values) - low) / close

    # close_pos = (close - low) / (high - low), NaN where high <= low
    hl_diff = high - low
    result["close_pos"] = (close - low) / hl_diff
    result["close_pos"] = result["close_pos"].where(hl_diff > 0)

    # rel_dvol = dollar_volume / 20-bar rolling mean
    dv_mean = result["dollar_volume"].rolling(20, min_periods=20).mean()
    result["rel_dvol"] = result["dollar_volume"] / dv_mean

    # log_dvol = log1p(dollar_volume)
    result["log_dvol"] = np.log1p(result["dollar_volume"])

    # Optional fields: funding and open_interest
    if "funding" in raw:
        result["funding"] = raw["funding"]
    if "open_interest" in raw:
        result["open_interest"] = raw["open_interest"]
        result["oi_chg"] = raw["open_interest"].pct_change()

    # Eligible field
    if universe_cfg is None:
        result["eligible"] = close.notna()
    else:
        min_history_bars = universe_cfg.get("min_history_bars", 0)
        window_bars = universe_cfg.get("window_bars", 1)
        min_daily_dollar_volume = universe_cfg.get("min_daily_dollar_volume", 0.0)

        # Cumulative history check
        has_history = (close.notna().cumsum() >= min_history_bars)

        # Rolling dollar volume check (no look-ahead)
        dv_rolling_mean = result["dollar_volume"].rolling(window_bars, min_periods=window_bars).mean()
        threshold = min_daily_dollar_volume / BARS_PER_DAY[timeframe]
        has_volume = dv_rolling_mean >= threshold

        result["eligible"] = close.notna() & has_history & has_volume

    return result


def fetch_bybit_funding(symbol, start_ms, end_ms, pause=0.15):
    """Fetch funding rates. Returns DataFrame with index=UTC datetime, column='fundingRate'."""
    rows = {}
    cur_end = end_ms

    while True:
        params = {
            "category": "linear",
            "symbol": symbol,
            "startTime": start_ms,
            "endTime": cur_end,
            "limit": 200,
        }
        url = "https://api.bybit.com/v5/market/funding/history?" + urllib.parse.urlencode(params)
        payload = _http_get_json(url)
        batch = payload["result"]["list"]  # newest first

        if not batch:
            break

        for r in batch:
            ts = int(r["fundingRateTimestamp"])
            rows[ts] = float(r["fundingRate"])

        oldest = min(int(r["fundingRateTimestamp"]) for r in batch)
        if oldest <= start_ms or len(batch) < 200:
            break

        cur_end = oldest - 1
        time.sleep(pause)

    if not rows:
        return pd.DataFrame(columns=["fundingRate"])

    df = pd.DataFrame(list(rows.items()), columns=["timestamp", "fundingRate"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.set_index("timestamp").sort_index()
    df.columns = ["fundingRate"]
    return df


def fetch_bybit_open_interest(symbol, timeframe, start_ms, end_ms, pause=0.15):
    """Fetch open interest. Returns DataFrame with index=UTC datetime, column='openInterest'."""
    interval_map = {"1d": "1d", "4h": "4h", "1h": "1h", "15m": "15min"}
    interval_time = interval_map[timeframe]

    rows = {}
    cursor = None

    while True:
        params = {
            "category": "linear",
            "symbol": symbol,
            "intervalTime": interval_time,
            "startTime": start_ms,
            "endTime": end_ms,
            "limit": 200,
        }
        if cursor:
            params["cursor"] = cursor

        url = "https://api.bybit.com/v5/market/open-interest?" + urllib.parse.urlencode(params)
        payload = _http_get_json(url)
        batch = payload["result"]["openInterestList"]

        if not batch:
            break

        for r in batch:
            ts = int(r["timestamp"])
            rows[ts] = float(r["openInterest"])

        # Pagination
        cursor = payload["result"].get("nextPageCursor")
        if not cursor:
            break

        oldest = min(int(r["timestamp"]) for r in batch)
        if oldest <= start_ms:
            break

        time.sleep(pause)

    if not rows:
        return pd.DataFrame(columns=["openInterest"])

    df = pd.DataFrame(list(rows.items()), columns=["timestamp", "openInterest"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.set_index("timestamp").sort_index()
    df.columns = ["openInterest"]
    return df


def load_or_fetch_extra(symbol, kind, timeframe, data_dir, refresh, lookback_bars=1500):
    """Load or fetch extra fields (funding or open_interest).

    kind: "funding" or "open_interest"
    Returns: DataFrame with datetime index and single column.
    """
    os.makedirs(data_dir, exist_ok=True)

    if kind == "funding":
        filename = f"{symbol}_funding.csv"
    elif kind == "open_interest":
        filename = f"{symbol}_{timeframe}_oi.csv"
    else:
        raise ValueError(f"unknown kind: {kind}")

    path = os.path.join(data_dir, filename)
    now_ms = int(time.time() * 1000)
    end_ms = now_ms
    start_ms = now_ms - lookback_bars * BAR_MS[timeframe]

    df = None
    if os.path.exists(path):
        df = pd.read_csv(path, index_col=0, parse_dates=True)

    if df is None or df.empty:
        if kind == "funding":
            df = fetch_bybit_funding(symbol, start_ms, end_ms)
        else:
            df = fetch_bybit_open_interest(symbol, timeframe, start_ms, end_ms)
        if not df.empty:
            df.to_csv(path)
    elif refresh:
        if len(df):
            last_ms = int(df.index[-1].timestamp() * 1000)
            if now_ms - last_ms > 2 * BAR_MS[timeframe]:
                if kind == "funding":
                    new = fetch_bybit_funding(symbol, last_ms + 1, now_ms)
                else:
                    new = fetch_bybit_open_interest(symbol, timeframe, last_ms + 1, now_ms)
                if not new.empty:
                    df = pd.concat([df, new])
                    df = df[~df.index.duplicated(keep="last")].sort_index()
                    df.to_csv(path)

    return df


def align_asof(series_df, bar_index, timeframe):
    """Align per-bar data (funding, OI) to bar index.

    bar_index: bar OPEN times (UTC datetime).
    series_df: DataFrame with datetime index.
    Returns: Series aligned to bar_index, NaN for bars with no valid record.
    """
    if series_df.empty or len(series_df.columns) == 0:
        return pd.Series(np.nan, index=bar_index)

    # Extract single column
    if isinstance(series_df, pd.DataFrame):
        series = series_df.iloc[:, 0]
    else:
        series = series_df

    # Bar close time = bar open + bar length
    bar_length_ms = BAR_MS[timeframe]
    bar_close = bar_index + pd.Timedelta(milliseconds=bar_length_ms)

    # Tolerance = 2 * max(bar_length, 8 hours)
    tolerance_ms = 2 * max(bar_length_ms, 8 * 3600 * 1000)
    tolerance = pd.Timedelta(milliseconds=tolerance_ms)

    # merge_asof: take most recent record with timestamp <= bar_close
    series = series[~series.index.duplicated(keep="last")].sort_index()
    left = pd.DataFrame({"bar_close": bar_close})
    right = pd.DataFrame({"ts": series.index, "value": series.values})
    result = pd.merge_asof(
        left,
        right,
        left_on="bar_close",
        right_on="ts",
        direction="backward",
        tolerance=tolerance,
    )

    return pd.Series(result["value"].values, index=bar_index)


def read_universe(path):
    """Read a daily UTC membership snapshot and retain its exact content hash."""
    from io import BytesIO
    from pathlib import Path

    content = Path(path).read_bytes()
    members = pd.read_csv(BytesIO(content), dtype=str)
    if list(members.columns) != ["date", "symbol"]:
        raise ValueError("Universe CSV must have header date,symbol")
    if members.empty or members.isna().any().any():
        raise ValueError("Universe CSV must contain date,symbol rows")
    if not members["date"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError("Universe dates must be YYYY-MM-DD UTC")
    members["date"] = pd.to_datetime(members["date"], format="%Y-%m-%d", utc=True)
    if not members["symbol"].str.fullmatch(r"[A-Z0-9]+USDT").all():
        raise ValueError("Universe symbols must be Bybit USDT tickers")
    members.attrs["universe_hash"] = hashlib.sha256(content).hexdigest()
    return members


def resolve_symbols(symbols_file=None, universe_file=None, symbols=()):
    """Union explicit symbols and all historical members, preserving order."""
    names = list(symbols)
    if symbols_file:
        with open(symbols_file, encoding="utf-8") as handle:
            names.extend(line.strip() for line in handle
                         if line.strip() and not line.strip().startswith("#"))
    if universe_file:
        names.extend(read_universe(universe_file)["symbol"])
    return list(dict.fromkeys(names))


def configure_universe(cfg, universe_file):
    if universe_file:
        cfg["universe_membership_hash"] = read_universe(universe_file).attrs["universe_hash"]


def apply_universe(fields, members):
    eligible = fields["eligible"]
    daily = members.assign(member=True).pivot_table(
        index="date", columns="symbol", values="member", aggfunc="any", fill_value=False)
    dates = pd.to_datetime(eligible.index, utc=True).normalize()
    membership = daily.reindex(index=dates, columns=eligible.columns, fill_value=False)
    membership.index = eligible.index
    fields["eligible"] = eligible & membership
    fields["eligible"].attrs["universe_hash"] = members.attrs["universe_hash"]
    return fields


def build_panel(symbols, timeframe="1d", data_dir="data_cache", refresh=True,
                extra_fields=("funding", "open_interest"), universe_cfg=None, universe_file=None, **kw):
    """Build factor panel with optional extra fields.

    extra_fields: tuple of field names to load ("funding", "open_interest").
    """
    per = {}
    for s in symbols:
        try:
            d = load_or_fetch(s, timeframe, data_dir, refresh, **kw)
            if len(d):
                per[s] = d
        except Exception as e:
            print(f"[data] skip {s}: {e}")

    skipped = [s for s in symbols if s not in per]
    if skipped:
        print(f"[data] skipped symbols: {', '.join(skipped)}")
    if len(per) < 2:
        raise RuntimeError("fewer than 2 symbols loaded")
    print(f"[data] loaded {len(per)}/{len(symbols)} symbols")

    # Build raw OHLCV
    raw = {}
    for f in ["open", "high", "low", "close", "volume"]:
        raw[f] = pd.DataFrame({s: d[f] for s, d in per.items()}).sort_index()

    # Load extra fields if requested
    for kind in extra_fields or []:
        if kind not in ("funding", "open_interest"):
            continue

        extra_data = {}
        for s in per:
            try:
                extra_df = load_or_fetch_extra(s, kind, timeframe, data_dir, refresh)
                if not extra_df.empty:
                    aligned = align_asof(extra_df, raw["close"].index, timeframe)
                    extra_data[s] = aligned
            except Exception as e:
                print(f"[data] {kind} unavailable for {s}: {e}")

        if extra_data:
            # Combine into DataFrame
            raw[kind] = pd.DataFrame(extra_data).sort_index()

    # Derive fields
    fields = derive_fields(raw, timeframe, universe_cfg)
    if universe_file:
        apply_universe(fields, read_universe(universe_file))
    return fields


def dataset_fingerprint(fields):
    """Return first 12 hex of sha256 over: column names, len, first/last index, close sum."""
    close = fields["close"]
    cols = sorted(close.columns)
    idx_first = close.index[0].isoformat()
    idx_last = close.index[-1].isoformat()
    close_sum = np.round(close.sum().values, 6)

    data_str = (
        ",".join(cols) + "|" +
        str(len(close.index)) + "|" +
        idx_first + "|" +
        idx_last + "|" +
        ",".join(str(x) for x in close_sum)
    )

    universe_hash = fields.get("eligible", pd.DataFrame()).attrs.get("universe_hash")
    if universe_hash:
        data_str += "|universe:" + universe_hash
    h = hashlib.sha256(data_str.encode()).hexdigest()
    return h[:12]


def trim_holdout(fields, holdout_fraction):
    """Trim fields to train/holdout split.

    Returns: (search_fields, holdout_start_ts)
    """
    close = fields["close"]
    n = len(close)
    cut = int(n * (1 - holdout_fraction))

    if holdout_fraction <= 0 or cut >= n:
        return fields, None

    result = {}
    for k, v in fields.items():
        if isinstance(v, pd.DataFrame):
            result[k] = v.iloc[:cut]
        elif isinstance(v, pd.Series):
            result[k] = v.iloc[:cut]
        else:
            result[k] = v

    holdout_start_ts = close.index[cut]
    return result, holdout_start_ts
