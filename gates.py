"""Single-factor validation gates G1-G11 (G12 = registry, handled by the runner).
Thresholds live in config.yaml and must be frozen before running any candidate.

Gates run in cfg["gate_order"]; G4-G11 share one context (factor, IS/OOS split,
IS IC and direction) that is built once up front. Gates listed in
cfg["non_blocking_gates"] are reported but never decide the verdict.

Verdict tiers (cfg["standalone_gates"], default G8):
  PASS      every blocking gate passed: valid and tradable on its own.
  COMPONENT only standalone gates failed: a real, out-of-sample signal that is
            not worth trading alone after cost, kept as a composite ingredient.
  REJECT    any other blocking gate failed.
"""
import hashlib
import json
import os
import random
from statistics import NormalDist

import numpy as np
import pandas as pd

import data as dataio
import expression as ex
import metrics as mx
import ops

DEFAULT_ORDER = [
    "G1_data",
    "G2_lookahead",
    "G3_complexity",
    "G4_is_ic",
    "G5_placebo",
    "G6_decay_tradability",
    "G7_neutralization",
    "G8_after_cost",
    "G9_robustness",
    "G10_oos",
    "G11_bootstrap",
]
DEFAULT_GATE_ORDER = DEFAULT_ORDER
DEFAULT_NON_BLOCKING = ["G4_is_ic", "G11_bootstrap"]
DEFAULT_STANDALONE = ["G8_after_cost"]
MINED_SKIPPED = {"G2_lookahead", "G3_complexity"}
PLACEBO_SEED = 12345

# hard dependency constraints: gate -> gates that must run before it
_MUST_PRECEDE = {
    "G1_data": set(),
    "G2_lookahead": {"G1_data"},
    "G3_complexity": {"G1_data"},
    "G4_is_ic": {"G1_data", "G2_lookahead"},
    "G5_placebo": {"G4_is_ic"},
    "G6_decay_tradability": {"G4_is_ic"},
    "G7_neutralization": {"G4_is_ic"},
    "G8_after_cost": {"G4_is_ic"},
    "G9_robustness": {"G4_is_ic"},
    "G10_oos": {"G4_is_ic"},
    "G11_bootstrap": {"G4_is_ic"},
}


def resolve_gate_order(cfg):
    """Validate and return the gate execution order from config.

    Raises ValueError on missing/unknown gates or dependency violations.
    """
    order = [str(x) for x in (cfg.get("gate_order") or DEFAULT_ORDER)]
    if sorted(order) != sorted(DEFAULT_ORDER) or len(set(order)) != len(order):
        missing = sorted(set(DEFAULT_ORDER) - set(order))
        extra = sorted(set(order) - set(DEFAULT_ORDER))
        raise ValueError(
            f"gate_order must contain exactly G1-G11 once each "
            f"(missing={missing}, unknown={extra})")
    pos = {name: i for i, name in enumerate(order)}
    for gate, deps in _MUST_PRECEDE.items():
        for dep in deps:
            if pos[dep] > pos[gate]:
                raise ValueError(f"gate_order invalid: {dep} must run before {gate}")
    return order


def _num(v):
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    return v


def _res(gate, status, blocking=True, **detail):
    return {
        "gate": gate,
        "status": status,
        "passed": status == "PASS",
        "blocking": bool(blocking),
        "detail": {k: _num(v) for k, v in detail.items()},
    }


def resolve_periods_per_year(cfg):
    """'auto' (or missing) -> 365 * bars per day of cfg['timeframe']."""
    ppy = cfg.get("periods_per_year")
    if ppy in (None, "auto"):
        return 365 * dataio.BARS_PER_DAY[cfg.get("timeframe", "1d")]
    return int(ppy)


def g8_buffer_positions(ranks, entry_q, exit_q):
    """Path-dependent buffered long-short weights.

    Long at t if rank >= 1-entry_q, or (long at t-1 and rank >= 1-exit_q);
    short if rank <= entry_q, or (short at t-1 and rank <= exit_q).
    NaN rank -> flat (state resets). Each side is equal-weighted to +1 / -1.
    """
    r = ranks.to_numpy(dtype=float)
    out = np.zeros_like(r)
    prev = np.zeros(r.shape[1])
    for i in range(r.shape[0]):
        x = r[i]
        fin = np.isfinite(x)
        xs = np.where(fin, x, 0.5)
        is_long = fin & ((xs >= 1.0 - entry_q) | ((prev > 0) & (xs >= 1.0 - exit_q)))
        is_short = fin & ~is_long & ((xs <= entry_q) | ((prev < 0) & (xs <= exit_q)))
        nl, ns = int(is_long.sum()), int(is_short.sum())
        if nl:
            out[i, is_long] = 1.0 / nl
        if ns:
            out[i, is_short] = -1.0 / ns
        prev = np.where(is_long, 1.0, np.where(is_short, -1.0, 0.0))
    return pd.DataFrame(out, index=ranks.index, columns=ranks.columns)


def g5_threshold(null_ts, percentile, alpha, independence, breadth):
    """Family-wise G5 threshold.

    The candidate is the best of `breadth` searched expressions, so it is
    compared with sigma_null * z(alpha / (2 * m_eff)), m_eff = breadth *
    independence, where sigma_null is a robust scale of the placebo |t|
    (median |Z| = 0.6745 sigma). Never below the placebo percentile.
    """
    null_array = np.asarray(null_ts, dtype=float)
    pctile = float(np.percentile(null_array, percentile))
    sigma = float(np.median(null_array) / 0.6745)
    m_eff = max(1, breadth * independence)
    breadth_threshold = sigma * NormalDist().inv_cdf(1 - alpha / (2 * m_eff))
    return {
        "pctile": pctile,
        "sigma": sigma,
        "m_eff": m_eff,
        "breadth_threshold": breadth_threshold,
        "threshold": max(pctile, breadth_threshold),
    }


def permutation_null(factor, fwd, is_idx, min_names, n_perm, seed=PLACEBO_SEED):
    """|t| of IS IC after shuffling which symbol each factor column belongs to.

    One permutation of the columns is applied to every date, so the factor keeps
    its own time-series structure (persistence, regime moves) and the returns
    keep theirs; only the link between a symbol's factor and that symbol's
    returns is broken. This is a true null for the candidate itself. Random
    expressions are not: on crypto they load on real volatility and size
    effects, which made the old placebo threshold demand t ~ 7.
    """
    f = factor.loc[is_idx]
    r = fwd.loc[is_idx]
    values = f.to_numpy(dtype=float)
    k = values.shape[1]
    rng = np.random.default_rng(seed)
    null_ts = []
    identity = np.arange(k)
    for _ in range(int(n_perm)):
        perm = rng.permutation(k)
        if k > 1:
            while np.array_equal(perm, identity):
                perm = rng.permutation(k)
        pf = pd.DataFrame(values[:, perm], index=f.index, columns=f.columns)
        s = mx.ic_stats(mx.ic_series(pf, r, min_names))
        if np.isfinite(s["t"]) and s["n"] >= 50:
            null_ts.append(abs(float(s["t"])))
    return null_ts


def placebo_null(fields, cfg, is_idx, fwd, cache_dir=None):
    """Legacy G5 null (g5_null: random_expression): |t| of IS IC for random
    expressions, drawn with a fixed seed and shared by every candidate."""
    g = cfg["gates"]
    min_names = int(cfg["min_names"])
    max_depth = int(g["g3_max_depth"])
    max_nodes = int(g["g3_max_nodes"])
    n_placebo = int(g["g5_n_placebo"])
    terminals = [t for t in ops.TERMINALS if t in fields]

    cache_path = None
    if cache_dir:
        key = json.dumps({
            "fingerprint": dataio.dataset_fingerprint(fields),
            "horizon": int(cfg["horizon"]),
            "lag": int(cfg["lag"]),
            "min_names": min_names,
            "is_fraction": float(cfg["is_fraction"]),
            "len_is_idx": len(is_idx),
            "g5_n_placebo": n_placebo,
            "g3_max_depth": max_depth,
            "g3_max_nodes": max_nodes,
            "terminals": sorted(terminals),
            "seed": PLACEBO_SEED,
        }, sort_keys=True, default=str)
        cache_path = os.path.join(cache_dir, f"null_{hashlib.sha256(key.encode()).hexdigest()[:16]}.json")
        if os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as f:
                return json.load(f)

    prng = random.Random(PLACEBO_SEED)
    null_ts = []
    trials = 0
    while len(null_ts) < n_placebo and trials < n_placebo * 4:
        trials += 1
        try:
            cand = ex.random_expr(prng, max_depth=max_depth, terminals=terminals)
            if ex.complexity(cand) > max_nodes:
                continue
            pf = ex.evaluate_factor(cand, fields)
            s = mx.ic_stats(mx.ic_series(pf.loc[is_idx], fwd.loc[is_idx], min_names))
            if np.isfinite(s["t"]) and s["n"] >= 50:
                null_ts.append(abs(s["t"]))
        except Exception:
            continue

    if cache_path:
        os.makedirs(cache_dir, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(null_ts, f)
    return null_ts


# ---------------------------------------------------------------- gates
# Each gate takes the shared context and returns (status, detail).

def _g1_data(c):
    live = c["factor"].loc[c["first"]:]
    denom = c["close"].loc[c["first"]:].notna().sum().sum()
    coverage = live.notna().sum().sum() / max(denom, 1)
    cs_std = float(live.std(axis=1).mean())
    ok = coverage >= c["g"]["g1_min_coverage"] and cs_std > 0
    return ok, {"coverage": coverage, "mean_cs_std": cs_std}


def _g2_lookahead(c):
    idx, n = c["idx"], len(c["idx"])
    nprng = np.random.default_rng(c["seed"])
    cuts = sorted(nprng.choice(np.arange(int(n * 0.5), n - 2), size=5, replace=False))
    for cut in cuts:
        cut_date = idx[int(cut)]
        trunc = {k: v.loc[:cut_date] for k, v in c["fields"].items()}
        try:
            a = ex.evaluate_factor(c["tree"], trunc).iloc[-1].values.astype(float)
        except Exception:
            return False, {"checked_cuts": len(cuts), "error_at": str(cut_date)}
        b = c["factor"].loc[cut_date].values.astype(float)
        if not np.allclose(a, b, equal_nan=True, rtol=1e-8, atol=1e-10):
            return False, {"checked_cuts": len(cuts), "leak_at": str(cut_date)}
    return True, {"checked_cuts": len(cuts)}


def _g3_complexity(c):
    nodes_n, dep = ex.complexity(c["raw_tree"]), ex.depth(c["raw_tree"])
    g = c["g"]
    return nodes_n <= g["g3_max_nodes"] and dep <= g["g3_max_depth"], {"nodes": nodes_n, "depth": dep}


def _g4_is_ic(c):
    st = c["st_is"]
    return abs(st["t"]) >= c["g"]["g4_min_abs_t"], {
        "n": st["n"], "mean": st["mean"], "t": st["t"], "icir": st["icir"], "direction": c["direction"]}


def _g5_placebo(c):
    g = c["g"]
    kind = str(g.get("g5_null", "random_expression"))
    if kind == "symbol_permutation":
        null_ts = permutation_null(c["factor"], c["fwd"], c["is_idx"], c["min_names"], int(g["g5_n_placebo"]))
    elif kind == "random_expression":
        null_ts = placebo_null(c["fields"], c["cfg"], c["is_idx"], c["fwd"], cache_dir=c["null_cache_dir"])
    else:
        raise ValueError(f"unknown g5_null: {kind}")
    cand = abs(c["st_is"]["t"])
    if len(null_ts) < 50:
        return False, {"null_n": len(null_ts), "note": "not enough valid placebo factors"}
    thr = g5_threshold(null_ts, g["g5_percentile"], g["g5_alpha"], g["g5_independence"], c["search_breadth"])
    return cand > thr["threshold"], {
        "null": kind, "null_n": len(null_ts), "null_pctile": thr["pctile"], "null_sigma": thr["sigma"],
        "m_eff": thr["m_eff"], "breadth_threshold": thr["breadth_threshold"],
        "threshold": thr["threshold"], "candidate_abs_t": cand}


def _g6_decay_tradability(c):
    g, is_idx = c["g"], c["is_idx"]
    hz = {}
    for h in g["g6_horizons"]:
        fh = mx.forward_returns(c["close"], int(h), c["lag"])
        hz[int(h)] = mx.ic_stats(mx.ic_series(c["factor"].loc[is_idx], fh.loc[is_idx], c["min_names"]))["mean"]
    base = c["base_sign"]
    agree = sum(1 for v in hz.values() if np.isfinite(v) and np.sign(v) == base and base != 0)
    fac_ac = mx.rank_autocorr(c["factor"], c["min_names"])
    ok = agree >= max(2, len(hz) - 1) and np.isfinite(fac_ac) and fac_ac >= g["g6_min_factor_autocorr"]
    return ok, {"factor_autocorr": fac_ac, "sign_agree": agree,
                "ic_by_horizon": {str(k): _num(v) for k, v in hz.items()}}


def _g7_neutralization(c):
    fields, factor, is_idx, min_names = c["fields"], c["factor"], c["is_idx"], c["min_names"]
    rets = fields["returns"]
    mkt = rets.mean(axis=1)
    cov = rets.mul(mkt, axis=0).rolling(60).mean() - rets.rolling(60).mean().mul(mkt.rolling(60).mean(), axis=0)
    var = (mkt ** 2).rolling(60).mean() - mkt.rolling(60).mean() ** 2
    beta = cov.div(var + 1e-12, axis=0)
    size = np.log(fields["dollar_volume"].rolling(20).mean() + 1.0)
    mom = rets.rolling(20).sum()
    resid = pd.DataFrame(np.nan, index=c["idx"], columns=factor.columns)
    for d in is_idx:
        y = factor.loc[d].values.astype(float)
        X = np.column_stack([np.ones(len(y)), beta.loc[d].values, size.loc[d].values, mom.loc[d].values])
        m = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if m.sum() < min_names + 4:
            continue
        coef, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
        r = np.full(len(y), np.nan)
        r[m] = y[m] - X[m] @ coef
        resid.loc[d] = r
    st_res = mx.ic_stats(mx.ic_series(resid.loc[is_idx], c["fwd"].loc[is_idx], min_names))
    m_is = c["m_is"]
    if np.isfinite(m_is) and m_is != 0 and np.isfinite(st_res["mean"]):
        retained = abs(st_res["mean"]) / abs(m_is)
    else:
        retained = 0.0
    ok = retained >= c["g"]["g7_min_retained"] and abs(st_res["t"]) >= c["g"]["g7_min_abs_t"]
    return ok, {"resid_ic_mean": st_res["mean"], "resid_t": st_res["t"], "retained_ratio": retained}


def _g8_after_cost(c):
    g, is_idx, cfg = c["g"], c["is_idx"], c["cfg"]
    ranks = (c["factor"] * c["direction"]).rank(axis=1, pct=True)
    pos = g8_buffer_positions(ranks, float(g["g8_entry_quantile"]), float(g["g8_exit_quantile"]))
    fwd1 = mx.forward_returns(c["close"], 1, c["lag"])
    gross = (pos * fwd1).sum(axis=1)
    turn = (pos - pos.shift(1)).abs().sum(axis=1)
    cost = float(cfg["cost_bps_per_side"]) / 1e4
    net = gross - turn * cost
    ppy = resolve_periods_per_year(cfg)
    raw_sharpe = mx.annualized_sharpe(net.loc[is_idx], ppy)
    detail = {}
    judged = net
    if g.get("g8_beta_hedge", False):
        judged, beta = beta_hedged(net, c["factor"], fwd1, c["lag"], int(g.get("g8_beta_window", 60)), cost)
        detail = {"raw_after_cost_sharpe": raw_sharpe, "mean_beta": float(beta.loc[is_idx].mean())}
    sharpe = mx.annualized_sharpe(judged.loc[is_idx], ppy)
    return sharpe >= g["g8_min_after_cost_sharpe"], {
        "after_cost_sharpe": sharpe,
        **detail,
        "gross_sharpe": mx.annualized_sharpe(gross.loc[is_idx], ppy),
        "mean_turnover": float(turn.loc[is_idx].mean()),
        "avg_long": float((pos.loc[is_idx] > 0).sum(axis=1).mean()),
        "avg_short": float((pos.loc[is_idx] < 0).sum(axis=1).mean()),
        "periods_per_year": ppy}


def beta_hedged(net, factor, fwd1, lag, window, cost):
    """Hedge a long-short return series with the equal-weight universe.

    A dollar-neutral long-short on a volatility-type factor is short beta, so
    in a rising market it loses money even when the factor predicts the cross
    section (G7 already neutralises beta for the IC; this makes G8 consistent).
    beta_t is estimated only from returns known at t (window bars, shifted by
    lag + 1 because the bar-t return is realised lag + 1 bars later), and
    rebalancing the hedge pays the same per-side cost.
    """
    mkt = fwd1.where(factor.notna()).mean(axis=1)
    cov = net.rolling(window, min_periods=max(20, window // 2)).cov(mkt)
    var = mkt.rolling(window, min_periods=max(20, window // 2)).var()
    beta = (cov / var.where(var > 0)).shift(int(lag) + 1).fillna(0.0)
    hedged = net - beta * mkt.fillna(0.0) - beta.diff().abs().fillna(0.0) * cost
    return hedged, beta


def _g9_robustness(c):
    g, is_idx, min_names = c["g"], c["is_idx"], c["min_names"]
    pert_ok, pert_detail = True, {}
    if ex.has_windows(c["tree"]):
        for k in g["g9_window_scales"]:
            try:
                pf = ex.evaluate_factor(ex.scale_windows(c["tree"], float(k)), c["fields"])
                s = mx.ic_stats(mx.ic_series(pf.loc[is_idx], c["fwd"].loc[is_idx], min_names))
                pert_detail[str(k)] = _num(s["t"])
                same_sign = np.isfinite(s["mean"]) and np.sign(s["mean"]) == c["base_sign"]
                if not (same_sign and abs(s["t"]) >= g["g9_min_pert_abs_t"]):
                    pert_ok = False
            except Exception:
                pert_ok = False
    mkt = c["fields"]["returns"].mean(axis=1)
    vol, trend = mkt.rolling(20).std(), mkt.rolling(60).mean()
    ic_adj = c["ic_is"] * c["direction"]
    vmed = vol.loc[is_idx].median()
    regs = {}
    for name, mask in {
        "hivol_up": (vol > vmed) & (trend > 0),
        "hivol_dn": (vol > vmed) & (trend <= 0),
        "lovol_up": (vol <= vmed) & (trend > 0),
        "lovol_dn": (vol <= vmed) & (trend <= 0),
    }.items():
        sel = ic_adj[mask.reindex(is_idx).fillna(False)].dropna()
        if len(sel) >= 30:
            regs[name] = float(sel.mean())
    agree_r = sum(1 for v in regs.values() if v > 0)
    need = min(int(g["g9_min_regime_agree"]), max(len(regs), 1))
    return pert_ok and agree_r >= need, {"window_t": pert_detail, "regime_ic": regs, "regimes_positive": agree_r}


def _g10_oos(c):
    oos_idx = c["oos_idx"]
    ic_oos = mx.ic_series(c["factor"].loc[oos_idx], c["fwd"].loc[oos_idx], c["min_names"]) * c["direction"]
    st = mx.ic_stats(ic_oos)
    mean_is_adj = abs(c["m_is"]) if np.isfinite(c["m_is"]) else 0.0
    retention = st["mean"] / mean_is_adj if mean_is_adj > 0 and np.isfinite(st["mean"]) else 0.0
    g = c["g"]
    ok = st["t"] >= g["g10_min_oos_t"] and retention >= g["g10_min_oos_retention"]
    return ok, {"oos_mean": st["mean"], "oos_t": st["t"], "retention": retention, "oos_n": st["n"]}


def _g11_bootstrap(c):
    ic_full = mx.ic_series(c["factor"], c["fwd"], c["min_names"]) * c["direction"]
    lo, hi = mx.block_bootstrap_ci(ic_full, int(c["g"]["g11_block"]), int(c["g"]["g11_n_boot"]), seed=c["seed"])
    return bool(np.isfinite(lo) and lo > 0), {"ci_lo": lo, "ci_hi": hi}


GATE_FUNCS = {
    "G1_data": _g1_data,
    "G2_lookahead": _g2_lookahead,
    "G3_complexity": _g3_complexity,
    "G4_is_ic": _g4_is_ic,
    "G5_placebo": _g5_placebo,
    "G6_decay_tradability": _g6_decay_tradability,
    "G7_neutralization": _g7_neutralization,
    "G8_after_cost": _g8_after_cost,
    "G9_robustness": _g9_robustness,
    "G10_oos": _g10_oos,
    "G11_bootstrap": _g11_bootstrap,
}


def run_gates(tree, fields, cfg, seed=0, origin="manual", search_breadth=1, null_cache_dir=None):
    """Run G1-G11 in cfg['gate_order'].

    Returns {"verdict", "tier", "direction", "results"}; each result has gate,
    status (PASS/FAIL/SKIP), passed, blocking and detail. verdict = no blocking
    FAIL (tier PASS); tier COMPONENT = only standalone gates failed.
    """
    try:
        canonical = ex.canonicalize(tree)
        factor = ex.evaluate_factor(canonical, fields)
    except Exception as e:
        return {"verdict": False, "tier": "REJECT", "direction": 1.0,
                "results": [_res("G0_eval", "FAIL", error=str(e))]}

    g = cfg["gates"]
    close = fields["close"]
    horizon, lag, min_names = int(cfg["horizon"]), int(cfg["lag"]), int(cfg["min_names"])
    idx = factor.index
    n = len(idx)
    is_end = int(n * float(cfg["is_fraction"]))
    embargo = int(cfg["embargo_bars"])
    is_idx = idx[:is_end]
    fwd = mx.forward_returns(close, horizon, lag)
    ic_is = mx.ic_series(factor.loc[is_idx], fwd.loc[is_idx], min_names)
    st_is = mx.ic_stats(ic_is)
    m_is = st_is["mean"]
    warm = factor.notna().sum(axis=1) >= min_names
    ctx = {
        "tree": canonical, "raw_tree": tree, "fields": fields, "cfg": cfg, "g": g, "seed": seed,
        "factor": factor, "close": close, "lag": lag, "min_names": min_names,
        "idx": idx, "is_idx": is_idx, "oos_idx": idx[is_end + embargo:], "fwd": fwd,
        "ic_is": ic_is, "st_is": st_is, "m_is": m_is,
        "direction": -1.0 if (np.isfinite(m_is) and m_is < 0) else 1.0,
        "base_sign": np.sign(m_is) if np.isfinite(m_is) else 0.0,
        "first": warm.idxmax() if warm.any() else None,
        "search_breadth": search_breadth, "null_cache_dir": null_cache_dir,
    }

    order = resolve_gate_order(cfg)
    non_blocking = set(cfg.get("non_blocking_gates", DEFAULT_NON_BLOCKING))
    short_circuit = bool(cfg.get("short_circuit", False))
    insufficient = int(warm.sum()) < 100

    results = []
    stop_reason = None
    for gate in order:
        blocking = gate not in non_blocking
        if stop_reason:
            results.append(_res(gate, "SKIP", blocking, reason=stop_reason))
            continue
        if gate == "G1_data" and insufficient:
            results.append(_res(gate, "FAIL", blocking, usable_rows=int(warm.sum())))
            stop_reason = "insufficient_data"
            continue
        if origin == "mined" and gate in MINED_SKIPPED:
            results.append(_res(gate, "SKIP", blocking, reason="mined"))
            continue
        ok, detail = GATE_FUNCS[gate](ctx)
        results.append(_res(gate, "PASS" if ok else "FAIL", blocking, **detail))
        if not ok and blocking and short_circuit:
            stop_reason = "short_circuit"

    return {**tier_of(results, cfg), "direction": float(ctx["direction"]), "results": results}


def tier_of(results, cfg):
    standalone = set(cfg.get("standalone_gates", DEFAULT_STANDALONE))
    failed = {r["gate"] for r in results if r["status"] == "FAIL" and r["blocking"]}
    if not failed:
        tier = "PASS"
    elif failed <= standalone and any(r["gate"] == "G1_data" and r["status"] == "PASS" for r in results):
        tier = "COMPONENT"
    else:
        tier = "REJECT"
    return {"verdict": tier == "PASS", "tier": tier}
