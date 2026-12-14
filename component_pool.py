#!/usr/bin/env python3
"""Build the deduplicated component pool for one experiment (config_hash).

Candidates whose latest verdict is PASS or COMPONENT are re-evaluated on the
in-sample part of the search data, oriented by their direction, and taken
greedily: strongest first (PASS before COMPONENT, then |IS IC t|); a candidate
joins the pool only if its average daily cross-sectional rank correlation with
every member already in it is below max_corr. Anything above is recorded as a
duplicate of the member it is closest to.

Only in-sample data is used for ordering and correlation, so the out-of-sample
part stays untouched for judging composites built from the pool.

Usage (same data arguments as miner.py):
  python component_pool.py --symbols-file symbols_l1.txt --no-refresh
  python component_pool.py --universe-file universes/top50_binance_30d.csv
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import yaml

import data as dataio
import expression as ex
import metrics as mx
import run_pipeline as rp

DEFAULT_MAX_CORR = 0.7
DEFAULT_MAX_SIZE = 50
MAX_CORR_DATES = 400


def load_candidates(registry_path, config_hash):
    """Latest attempt per signal whose tier is PASS or COMPONENT."""
    latest = {}
    if not os.path.exists(registry_path):
        return []
    with open(registry_path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("config_hash") != config_hash:
                continue
            latest[r.get("signal_key") or r.get("expr")] = r
    out = []
    for r in latest.values():
        tier = r.get("tier") or ("PASS" if r.get("verdict") else "REJECT")
        if tier in ("PASS", "COMPONENT"):
            out.append({**r, "tier": tier})
    return out


def centered_ranks(factor, min_names):
    """Per-date percentile ranks centred on zero; dates with too few names -> NaN."""
    ranks = factor.rank(axis=1, pct=True)
    ranks.loc[ranks.notna().sum(axis=1) < min_names] = np.nan
    return ranks.sub(ranks.mean(axis=1), axis=0).to_numpy(dtype=float)


def mean_rank_corr(a, b, min_names):
    """Average over dates of the cross-sectional Spearman correlation of a and b
    (both from centered_ranks), using only names present in both."""
    m = np.isfinite(a) & np.isfinite(b)
    x = np.where(m, a, 0.0)
    y = np.where(m, b, 0.0)
    cnt = m.sum(axis=1)
    safe = np.maximum(cnt, 1)
    x = np.where(m, x - x.sum(axis=1, keepdims=True) / safe[:, None], 0.0)
    y = np.where(m, y - y.sum(axis=1, keepdims=True) / safe[:, None], 0.0)
    den = np.sqrt((x * x).sum(axis=1) * (y * y).sum(axis=1))
    ok = (cnt >= min_names) & (den > 0)
    if not ok.any():
        return float("nan")
    return float(((x * y).sum(axis=1)[ok] / den[ok]).mean())


def build_pool(candidates, fields, cfg, max_corr=DEFAULT_MAX_CORR, max_size=DEFAULT_MAX_SIZE):
    min_names = int(cfg["min_names"])
    close = fields["close"]
    is_end = int(len(close.index) * float(cfg["is_fraction"]))
    is_idx = close.index[:is_end]
    step = max(1, int(np.ceil(len(is_idx) / MAX_CORR_DATES)))
    corr_idx = is_idx[::step]
    fwd = mx.forward_returns(close, int(cfg["horizon"]), int(cfg["lag"]))

    scored = []
    for c in candidates:
        try:
            factor = ex.evaluate_factor(ex.canonicalize(ex.parse(c["expr"])), fields)
        except Exception as e:  # an expression that no longer evaluates cannot be pooled
            print(f"[pool] skip {c['expr']}: {e}", flush=True)
            continue
        factor = factor * float(c.get("direction", 1.0))
        st = mx.ic_stats(mx.ic_series(factor.loc[is_idx], fwd.loc[is_idx], min_names))
        if not np.isfinite(st["t"]):
            continue
        scored.append({"cand": c, "is_t": float(st["t"]), "is_ic": float(st["mean"]),
                       "ranks": centered_ranks(factor.loc[corr_idx], min_names)})
    scored.sort(key=lambda s: (s["cand"]["tier"] != "PASS", -abs(s["is_t"])))

    members = []
    over_cap = 0
    for s in scored:
        best_corr, best_member = 0.0, None
        for m in members:
            rho = mean_rank_corr(s["ranks"], m["ranks"], min_names)
            if np.isfinite(rho) and abs(rho) > abs(best_corr):
                best_corr, best_member = rho, m
            if np.isfinite(rho) and abs(rho) >= max_corr:
                break
        if best_member is not None and abs(best_corr) >= max_corr:
            best_member["duplicates"].append({"expr": s["cand"]["expr"], "corr": round(best_corr, 3)})
            continue
        if len(members) >= max_size:
            over_cap += 1  # distinct but weaker than every member; raise max_size to keep it
            continue
        members.append({**s, "duplicates": [], "max_corr_to_pool": round(best_corr, 3)})

    return {
        "n_candidates": len(candidates),
        "n_evaluated": len(scored),
        "n_distinct_over_cap": over_cap,
        "members": [{
            "expr": m["cand"]["expr"],
            "signal_key": m["cand"].get("signal_key"),
            "tier": m["cand"]["tier"],
            "direction": m["cand"].get("direction", 1.0),
            "is_t": round(m["is_t"], 3),
            "is_ic": round(m["is_ic"], 5),
            "max_corr_to_pool": m["max_corr_to_pool"],
            "cluster_size": 1 + len(m["duplicates"]),
            "duplicates": m["duplicates"],
        } for m in members],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--symbols-file", default="")
    ap.add_argument("--universe-file", default="")
    ap.add_argument("--timeframe", default="1d", choices=["1d", "4h", "1h", "15m"])
    ap.add_argument("--data-dir", default="data_cache")
    ap.add_argument("--no-refresh", action="store_true")
    ap.add_argument("--runs-dir", default="runs")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["timeframe"] = args.timeframe
    dataio.configure_universe(cfg, args.universe_file)
    h = rp.config_hash(cfg)
    pool_cfg = cfg.get("component_pool") or {}
    max_corr = float(pool_cfg.get("max_corr", DEFAULT_MAX_CORR))
    max_size = int(pool_cfg.get("max_size", DEFAULT_MAX_SIZE))

    candidates = load_candidates(os.path.join(args.runs_dir, "registry.jsonl"), h)
    print(f"[pool] config hash={h} candidates={len(candidates)} (PASS + COMPONENT)", flush=True)
    if not candidates:
        return

    symbols = dataio.resolve_symbols(args.symbols_file, args.universe_file, [])
    fields = dataio.build_panel(symbols, args.timeframe, args.data_dir, refresh=not args.no_refresh,
                                extra_fields=cfg.get("extra_fields", []), universe_cfg=cfg.get("universe"),
                                universe_file=args.universe_file)
    fields, _ = dataio.trim_holdout(fields, cfg.get("holdout_fraction", 0))
    pool = build_pool(candidates, fields, cfg, max_corr=max_corr, max_size=max_size)
    pool.update({"config_hash": h, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "dataset": f"bybit:{args.timeframe}:{len(fields['close'].columns)}syms",
                 "max_corr": max_corr, "max_size": max_size})

    path = os.path.join(args.runs_dir, f"component_pool_{h}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(pool, f, indent=1)
    print(f"[pool] kept {len(pool['members'])} of {pool['n_evaluated']} candidates "
          f"(max |rank corr| {max_corr}; {pool['n_distinct_over_cap']} more distinct ones beyond "
          f"max_size {max_size}) -> {path}", flush=True)
    for m in pool["members"]:
        print(f"[pool] member {m['tier']:<9} t={m['is_t']:+.2f} cluster={m['cluster_size']:<4} {m['expr']}", flush=True)


if __name__ == "__main__":
    main()
