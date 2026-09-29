"""Contract tests for ops / expression / metrics / data / synthetic."""
import random

import numpy as np
import pandas as pd
import pytest

import data
import expression as ex
import metrics as mx
import ops
from synthetic import make_synthetic


def _panel(n=120, k=12, seed=0, nan_frac=0.0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")
    cols = [f"S{i:02d}" for i in range(k)]
    df = pd.DataFrame(rng.normal(size=(n, k)), index=idx, columns=cols)
    if nan_frac:
        df = df.mask(rng.random((n, k)) < nan_frac)
    return df


# ---------------------------------------------------------------- ops
def _ts_rank_ref(x, w):
    return x.rolling(w, min_periods=w).apply(lambda a: (a[:-1] < a[-1]).mean(), raw=True)


def _decay_ref(x, w):
    wts = np.arange(1, w + 1, dtype=float)
    return x.rolling(w, min_periods=w).apply(lambda a: (a * wts).sum() / wts.sum(), raw=True)


@pytest.mark.parametrize("w", [3, 5, 20])
def test_ts_rank_and_decay_match_reference_including_nan_windows(w):
    x = _panel(nan_frac=0.05)
    pd.testing.assert_frame_equal(ops.ts_rank(x, w), _ts_rank_ref(x, w), check_freq=False)
    pd.testing.assert_frame_equal(ops.ts_decay_linear(x, w), _decay_ref(x, w), check_freq=False)
    # a NaN anywhere in the window must make the output NaN
    col = x.columns[0]
    nan_rows = np.flatnonzero(x[col].isna().values)
    if len(nan_rows):
        r = nan_rows[0]
        assert ops.ts_rank(x, w)[col].iloc[r:r + w].isna().all()


def test_terminal_lists_and_units():
    assert "close" not in ops.TERMINALS and "open" not in ops.TERMINALS
    assert set(ops.RAW_TERMINALS) == {"open", "high", "low", "close", "volume", "dollar_volume"}
    for t in ops.TERMINALS + ops.RAW_TERMINALS:
        assert t in ops.UNITS
    assert ops.UNITS["returns"] == ops.UNITS["body"] == "ret"
    assert ops.UNITS["funding"] != ops.UNITS["returns"]


# ---------------------------------------------------------------- metrics
def test_vectorized_ic_matches_loop_on_tie_free_data():
    f = _panel(seed=1, nan_frac=0.1)
    r = _panel(seed=2, nan_frac=0.1)
    a = mx.ic_series(f, r, min_names=5)
    b = mx._ic_series_loop(f, r, min_names=5)
    assert a.notna().sum() > 100
    np.testing.assert_allclose(a.values, b.values, atol=1e-10, equal_nan=True)


def test_ic_is_nan_below_min_names():
    f = _panel(k=6, seed=3)
    r = _panel(k=6, seed=4)
    assert mx.ic_series(f, r, min_names=7).isna().all()


def test_rank_autocorr():
    base = _panel(seed=5)
    frozen = pd.DataFrame(np.tile(base.iloc[0].values, (len(base), 1)), index=base.index, columns=base.columns)
    assert mx.rank_autocorr(frozen, 5) == pytest.approx(1.0)
    assert abs(mx.rank_autocorr(_panel(n=400, seed=6), 5)) < 0.1


# ---------------------------------------------------------------- units / validate
@pytest.mark.parametrize("expr", [
    "add(returns, rel_dvol)",
    "subtract(log_dvol, returns)",
    "add(rank(returns), returns)",
    "add(multiply(returns, rel_dvol), returns)",
])
def test_unit_mismatch_rejected(expr):
    with pytest.raises(ValueError):
        ex.parse(expr)


@pytest.mark.parametrize("expr,unit", [
    ("add(returns, body)", "ret"),
    ("add(rank(returns), rank(rel_dvol))", "score"),
    ("divide(returns, ts_std_dev(returns, 20))", "score"),
    ("multiply(rank(funding), returns)", "ret"),
    ("ts_mean(funding, 5)", "funding"),
    ("divide(returns, rel_dvol)", "mixed"),
])
def test_unit_propagation(expr, unit):
    assert ex.unit(ex.parse(expr)) == unit


def test_raw_terminals_only_when_allowed():
    t = ex.parse("reverse(ts_delta(close, 5))")  # manual parse allows raw
    with pytest.raises(ValueError):
        ex.validate(t)
    ex.validate(t, allow_raw=True)
    with pytest.raises(ValueError):
        ex.parse("rank(close)", allow_raw=False)


def test_random_expr_always_valid_and_scale_free():
    rng = random.Random(7)
    for _ in range(2000):
        t = ex.random_expr(rng, max_depth=4)
        ex.validate(t)
        assert ex.depth(t) <= 4
        assert not any(n.kind == "terminal" and n.name in ops.RAW_TERMINALS for n in ex.nodes(t))


def test_random_expr_respects_terminal_subset():
    rng = random.Random(8)
    allowed = {"returns", "log_ret"}
    for _ in range(300):
        t = ex.random_expr(rng, 4, terminals=sorted(allowed))
        assert {n.name for n in ex.nodes(t) if n.kind == "terminal"} <= allowed


# ---------------------------------------------------------------- canonicalize
@pytest.mark.parametrize("src,dst", [
    ("rank(rank(returns))", "rank(returns)"),
    ("rank(zscore(returns))", "rank(returns)"),
    ("rank(s_log_1p(returns))", "rank(returns)"),
    ("zscore(zscore(returns))", "zscore(returns)"),
    ("reverse(reverse(returns))", "returns"),
    ("sign(sign(returns))", "sign(returns)"),
    ("sign(reverse(returns))", "reverse(sign(returns))"),
    ("sign(s_log_1p(returns))", "sign(returns)"),
    ("ts_mean(rank(rank(rank(returns))), 5)", "ts_mean(rank(returns), 5)"),
    ("rank(zscore(rank(s_log_1p(body))))", "rank(body)"),
])
def test_canonicalize_rules(src, dst):
    assert ex.canonicalize(ex.parse(src)).to_str() == dst


def test_canonicalize_does_not_mutate_input():
    t = ex.parse("rank(rank(reverse(reverse(returns))))")
    before = t.to_str()
    ex.canonicalize(t)
    assert t.to_str() == before


@pytest.mark.parametrize("expr", [
    "sign(rank(returns))",
    "sign(hl_range)",
    "sign(ts_mean(rel_dvol, 5))",
    "subtract(ts_mean(returns, 5), ts_mean(returns, 5))",
    "divide(body, body)",
    "rank(sign(ts_std_dev(returns, 20)))",
])
def test_structural_constants_raise(expr):
    with pytest.raises(ex.ConstantExpression):
        ex.canonicalize(ex.parse(expr))


def test_sign_of_signed_series_is_not_constant():
    assert ex.canonicalize(ex.parse("sign(returns)")).to_str() == "sign(returns)"


def test_signal_key_and_normal_form():
    t = ex.parse("rank(rank(reverse(reverse(ts_sum(log_ret, 5)))))")
    assert ex.signal_key(t) == "ts_sum(log_ret, 5)"
    assert ex.normal_form(t).to_str() == "rank(ts_sum(log_ret, 5))"
    assert ex.signal_key(ex.parse("reverse(zscore(ts_sum(log_ret, 5)))")) == "ts_sum(log_ret, 5)"
    # inner wrappers are NOT stripped
    assert ex.signal_key(ex.parse("ts_mean(rank(returns), 5)")) == "ts_mean(rank(returns), 5)"


def test_outer_wrappers_do_not_change_ic():
    f = make_synthetic(n_symbols=20, n_days=200, seed=3)
    fwd = mx.forward_returns(f["close"], 1, 1)
    a = mx.ic_series(ex.evaluate_factor(ex.parse("ts_sum(log_ret, 5)"), f), fwd)
    b = mx.ic_series(ex.evaluate_factor(ex.parse("reverse(rank(zscore(ts_sum(log_ret, 5))))"), f), fwd)
    assert a.notna().sum() > 150
    np.testing.assert_allclose(a.values, -b.values, atol=1e-9, equal_nan=True)


def test_evaluate_factor_masks_ineligible_and_inf():
    f = make_synthetic(n_symbols=12, n_days=60, seed=4)
    f["eligible"] = f["close"].notna()
    f["eligible"].iloc[:, 0] = False
    out = ex.evaluate_factor(ex.parse("rank(returns)"), f)
    assert out.iloc[:, 0].isna().all()
    assert out.iloc[5:, 1:].notna().all().all()
    f2 = dict(f)
    f2["returns"] = f["returns"].copy()
    f2["returns"].iloc[10, 2] = np.inf
    out2 = ex.evaluate_factor(ex.parse("returns"), f2)
    assert np.isnan(out2.iloc[10, 2])


# ---------------------------------------------------------------- data
def _raw(n=80, k=4, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")
    cols = [f"C{i}USDT" for i in range(k)]
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.02, (n, k)), axis=0)), index=idx, columns=cols)
    open_ = close.shift(1).fillna(close) * 1.001
    high = np.fmax(open_, close) * 1.01
    low = np.fmin(open_, close) * 0.99
    volume = pd.DataFrame(rng.uniform(1e3, 2e3, (n, k)), index=idx, columns=cols)
    return {"open": open_, "high": high, "low": low, "close": close, "volume": volume}


def test_derive_fields_formulas():
    raw = _raw()
    f = data.derive_fields(raw)
    c, o, h, l = raw["close"], raw["open"], raw["high"], raw["low"]
    pd.testing.assert_frame_equal(f["body"], (c - o) / o)
    pd.testing.assert_frame_equal(f["hl_range"], (h - l) / c)
    pd.testing.assert_frame_equal(f["upper_wick"], (h - np.fmax(o, c)) / c)
    pd.testing.assert_frame_equal(f["lower_wick"], (np.fmin(o, c) - l) / c)
    pd.testing.assert_frame_equal(f["log_ret"], np.log(c).diff())
    dv = raw["volume"] * c
    pd.testing.assert_frame_equal(f["rel_dvol"], dv / dv.rolling(20, min_periods=20).mean())
    assert "funding" not in f and "oi_chg" not in f
    assert f["eligible"].equals(c.notna())
    # scale-free: multiplying one coin's price by 1000 leaves its derived terminals unchanged
    raw2 = {k: v.copy() for k, v in raw.items()}
    for k in ("open", "high", "low", "close"):
        raw2[k]["C0USDT"] *= 1000
    raw2["volume"]["C0USDT"] /= 1000
    f2 = data.derive_fields(raw2)
    for t in ("returns", "log_ret", "body", "hl_range", "upper_wick", "lower_wick", "close_pos", "rel_dvol", "log_dvol"):
        pd.testing.assert_series_equal(f[t]["C0USDT"], f2[t]["C0USDT"], check_names=False, rtol=1e-9)


def test_close_pos_nan_when_flat_bar():
    raw = _raw()
    raw["high"].iloc[5, 0] = raw["low"].iloc[5, 0]
    assert np.isnan(data.derive_fields(raw)["close_pos"].iloc[5, 0])


def test_extra_fields_derived():
    raw = _raw()
    raw["funding"] = raw["close"] * 0 + 0.0001
    raw["open_interest"] = raw["volume"].cumsum()
    f = data.derive_fields(raw)
    pd.testing.assert_frame_equal(f["funding"], raw["funding"])
    pd.testing.assert_frame_equal(f["oi_chg"], raw["open_interest"].pct_change())


def test_point_in_time_eligibility():
    raw = _raw(n=80, k=3)
    raw["close"].iloc[:30, 2] = np.nan  # listed late
    for k in ("open", "high", "low"):
        raw[k].iloc[:30, 2] = np.nan
    raw["volume"].iloc[:, 1] = 1.0  # illiquid coin: ~$100/day
    raw["volume"].iloc[:, 0] = 1000.0  # coin 0: dollar volume = close * 1000, roughly 50k..200k
    cfg = {"min_history_bars": 10, "window_bars": 5, "min_daily_dollar_volume": 20_000}
    f = data.derive_fields(raw, "1d", cfg)
    el = f["eligible"]
    assert not el.iloc[:, 1].any()
    assert not el.iloc[:39, 2].any() and el.iloc[45:, 2].all()
    assert el.iloc[20:, 0].all()
    # 4h bars: threshold is scaled by 1/6 per bar
    assert raw["close"].iloc[:, 0].between(20, 200).all()
    # per-bar thresholds: 20k passes, 500k fails. An unscaled threshold (120k/bar) would not pass everywhere.
    f4 = data.derive_fields(raw, "4h", {"min_history_bars": 1, "window_bars": 5, "min_daily_dollar_volume": 6 * 20_000})
    f4b = data.derive_fields(raw, "4h", {"min_history_bars": 1, "window_bars": 5, "min_daily_dollar_volume": 6 * 500_000})
    assert raw["close"].iloc[10:, 0].min() < 120  # so an unscaled 120k/bar threshold would fail somewhere
    assert f4["eligible"].iloc[10:, 0].all() and not f4b["eligible"].iloc[10:, 0].any()
    # no look-ahead: changing future data does not change past eligibility
    raw2 = {k: v.copy() for k, v in raw.items()}
    raw2["volume"].iloc[60:, :] *= 1000
    el2 = data.derive_fields(raw2, "1d", cfg)["eligible"]
    assert el2.iloc[:60].equals(el.iloc[:60])


def test_align_asof_uses_bar_close_and_tolerance():
    idx = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")
    rec = pd.DataFrame(
        {"fundingRate": [0.1, 0.2, 0.3]},
        index=pd.to_datetime(["2024-01-02 00:00:00", "2024-01-02 08:00:00", "2024-01-03 00:00:01"], utc=True),
    )
    s = data.align_asof(rec, idx, "1d")
    s = pd.Series(np.asarray(s, dtype=float), index=idx)
    # bar opened 2024-01-01 closes 2024-01-02 00:00 -> record exactly at close is known
    assert s.iloc[0] == pytest.approx(0.1)
    # bar 2024-01-02 closes 2024-01-03 00:00 -> the 00:00:01 record is in the future
    assert s.iloc[1] == pytest.approx(0.2)
    assert s.iloc[2] == pytest.approx(0.3)
    # tolerance 2 days for 1d bars: bar 2024-01-05 closes 01-06, last record 01-03 00:00:01 -> stale
    assert np.isnan(s.iloc[4])


def test_funding_fetch_paginates(monkeypatch):
    base = int(pd.Timestamp("2024-01-10", tz="UTC").timestamp() * 1000)
    h8 = 8 * 3600 * 1000
    all_rows = [{"symbol": "X", "fundingRate": str(i * 1e-5), "fundingRateTimestamp": str(base - i * h8)} for i in range(450)]
    calls = []

    def fake(url):
        calls.append(url)
        q = dict(p.split("=", 1) for p in url.split("?", 1)[1].split("&"))
        end = int(q["endTime"])
        start = int(q["startTime"])
        rows = [r for r in all_rows if start <= int(r["fundingRateTimestamp"]) <= end][:200]
        return {"retCode": 0, "result": {"list": rows}}

    monkeypatch.setattr(data, "_http_get_json", fake)
    monkeypatch.setattr(data.time, "sleep", lambda *_: None)
    df = data.fetch_bybit_funding("X", base - 449 * h8, base)
    assert len(df) == 450 and len(calls) >= 3
    assert df.index.is_monotonic_increasing
    assert df["fundingRate"].iloc[-1] == pytest.approx(0.0)


def _write_cache(tmp_path, raw):
    for sym in raw["close"].columns:
        df = pd.DataFrame({k: raw[k][sym] for k in ("open", "high", "low", "close", "volume")})
        df["turnover"] = df["volume"] * df["close"]
        df.to_csv(tmp_path / f"{sym}_1d.csv")


def test_build_panel_drops_unavailable_extras(tmp_path, monkeypatch, capsys):
    raw = _raw()
    _write_cache(tmp_path, raw)

    def boom(url):
        raise RuntimeError("offline")

    monkeypatch.setattr(data, "_http_get_json", boom)
    f = data.build_panel(list(raw["close"].columns), "1d", str(tmp_path), refresh=False)
    assert "funding" not in f and "oi_chg" not in f
    assert "unavailable" in capsys.readouterr().out
    assert set(ops.TERMINALS) - {"funding", "oi_chg"} <= set(f)


def test_build_panel_uses_cached_funding(tmp_path, monkeypatch):
    raw = _raw()
    _write_cache(tmp_path, raw)
    for sym in raw["close"].columns:
        ts = pd.date_range("2024-01-01", periods=80 * 3, freq="8h", tz="UTC")
        pd.DataFrame({"fundingRate": np.full(len(ts), 1e-4)}, index=ts).to_csv(tmp_path / f"{sym}_funding.csv")
    monkeypatch.setattr(data, "_http_get_json", lambda url: (_ for _ in ()).throw(RuntimeError("offline")))
    f = data.build_panel(list(raw["close"].columns), "1d", str(tmp_path), refresh=False,
                         extra_fields=("funding",))
    assert "funding" in f
    assert f["funding"].iloc[1:].stack().eq(1e-4).all()


def test_fingerprint_and_holdout():
    f = make_synthetic(n_symbols=10, n_days=100, seed=1)
    fp = data.dataset_fingerprint(f)
    assert len(fp) == 12 and fp == data.dataset_fingerprint(make_synthetic(n_symbols=10, n_days=100, seed=1))
    g = dict(f)
    g["close"] = f["close"].copy()
    g["close"].iloc[50, 3] *= 1.01
    assert data.dataset_fingerprint(g) != fp
    s, start = data.trim_holdout(f, 0.2)
    assert len(s["close"]) == 80 and len(s["returns"]) == 80 and start == f["close"].index[80]
    assert all(len(v) == 80 for v in s.values() if isinstance(v, pd.DataFrame))
    s0, start0 = data.trim_holdout(f, 0.0)
    assert start0 is None and len(s0["close"]) == 100


def test_synthetic_has_derived_terminals():
    f = make_synthetic(n_symbols=10, n_days=60, seed=0)
    for t in ops.TERMINALS:
        if t in ("funding", "oi_chg"):
            continue
        assert t in f, t
    assert f["eligible"].values.dtype == bool
