#!/usr/bin/env python3
"""Test ONE factor expression through gates G1-G12.

Passing every gate means: this single factor, before any correlation check
against your existing factor pool, is eligible. Nothing more.

Usage:
  python3 run_pipeline.py --expr "reverse(ts_delta(close, 5))" --synthetic --synthetic-effect 0.12
  python3 run_pipeline.py --expr "rank(ts_std_dev(returns, 20))" --symbols-file symbols_example.txt
  python3 run_pipeline.py --expr "..." --symbols BTCUSDT,ETHUSDT --timeframe 1d --no-refresh
"""
import argparse
import hashlib
import json
import os
import time

import yaml

import data as dataio
import expression as ex
import gates
import registry


def config_hash(cfg):
    """12-hex fingerprint of the frozen validation rules (see registry.config_fingerprint).

    Miner search parameters and the free-text note are deliberately excluded.
    """
    base = registry.config_fingerprint(cfg)
    universe_hash = cfg.get("universe_membership_hash")
    if universe_hash:
        return hashlib.sha256(f"{base}|universe:{universe_hash}".encode()).hexdigest()[:12]
    return base


def verify(tree, fields, cfg, seed=0, origin="manual", search_breadth=1,
           dataset="", runs_dir="runs"):
    """Run gates and manage cache/registry.

    Returns: registry record dict
    """
    os.makedirs(runs_dir, exist_ok=True)

    t0 = time.time()

    # Compute key
    try:
        sig_key = ex.signal_key(tree)
    except ex.ConstantExpression:
        sig_key = tree.to_str()
    except Exception:
        sig_key = tree.to_str()

    fp = dataio.dataset_fingerprint(fields)
    h = config_hash(cfg)
    key = hashlib.sha256(
        f"{sig_key}|{h}|{fp}|{origin}".encode()
    ).hexdigest()[:16]

    # Check verify cache
    cache_path = f"{runs_dir}/verify_cache.jsonl"
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                cached = json.loads(line)
                if cached.get("key") == key:
                    # Cache hit
                    print(f"[cache] hit key={key}")
                    record = cached["record"]
                    full_rep = cached.get("full")
                    _print_report_block(record, key, rep=full_rep)

                    # Print registry line even on cache hit
                    registry_path = f"{runs_dir}/registry.jsonl"
                    registry_count = 0
                    if os.path.exists(registry_path):
                        with open(registry_path, "r", encoding="utf-8") as f:
                            registry_count = sum(1 for _ in f)
                    print(f"registry: M = {registry_count} candidates tested so far ({registry_path})")

                    return record

    # Cache miss: run gates
    rep = gates.run_gates(tree, fields, cfg, seed=seed, origin=origin,
                         search_breadth=search_breadth,
                         null_cache_dir=f"{runs_dir}/null_cache")

    elapsed = time.time() - t0

    # Compute normal form for display
    try:
        norm_str = ex.normal_form(tree).to_str()
    except Exception:
        norm_str = tree.to_str()

    # Build record
    record = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "expr": norm_str if origin == "mined" else tree.to_str(),
        "signal_key": sig_key,
        "key": key,
        "dataset": dataset,
        "dataset_fingerprint": fp,
        "config_hash": h,
        "origin": origin,
        "search_breadth": search_breadth,
        "verdict": rep["verdict"],
        "tier": rep.get("tier", "PASS" if rep["verdict"] else "REJECT"),
        "direction": rep["direction"],
        "gates": {},
        "skipped": [],
        "non_blocking": [],
    }
    note = str(cfg.get("note") or "").strip()
    if note:
        record["config_note"] = note

    for r in rep["results"]:
        gate_name = r["gate"]
        if r["status"] == "SKIP":
            record["skipped"].append(gate_name)
        else:
            record["gates"][gate_name] = r["status"] == "PASS"
        if not r["blocking"]:
            record["non_blocking"].append(gate_name)

    # Print report block
    _print_report_block(record, key, rep=rep, elapsed=elapsed, direction=rep["direction"])

    # Append to registry
    registry_path = f"{runs_dir}/registry.jsonl"
    os.makedirs(runs_dir, exist_ok=True)
    with open(registry_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")

    # Append to verify cache (include full report)
    with open(cache_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "record": record, "full": rep}, default=str) + "\n")

    # Write full report
    rep_path = f"{runs_dir}/report_{time.strftime('%Y%m%d_%H%M%S')}_{key[:6]}.json"
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump({"record": record, "full": rep}, f, default=str, indent=1)

    # Print registry line
    registry_count = 0
    if os.path.exists(registry_path):
        with open(registry_path, "r", encoding="utf-8") as f:
            registry_count = sum(1 for _ in f)
    print(f"registry: M = {registry_count} candidates tested so far ({registry_path})")

    return record


def _print_report_block(record, key, rep=None, elapsed=0, direction=None):
    """Print the formatted report block."""
    print("=" * 76)
    print(f"expr    : {record['expr']}")
    if direction is None:
        direction = record.get("direction", 1.0)
    print(f"dataset : {record['dataset']}   elapsed: {elapsed:.1f}s   direction: {direction:+.0f}")
    print(f"config  : hash={record['config_hash']}")
    print("-" * 76)

    if rep is not None:
        # Have full report object
        for r in rep["results"]:
            gate = r["gate"]
            status = r["status"]
            info_marker = " (info)" if not r["blocking"] else ""
            detail_str = json.dumps(r["detail"], default=str)[:130]
            print(f"[{status}] {gate:<24}{info_marker:<8} {detail_str}")

    print("-" * 76)
    tier = record.get("tier") or ("PASS" if record["verdict"] else "REJECT")
    verdict_str = {
        "PASS": "PASS -- valid and tradable on its own",
        "COMPONENT": "COMPONENT -- valid signal; below the standalone after-cost bar, kept for composites",
    }.get(tier, "REJECT")
    print(f"VERDICT : {verdict_str}")


def already_verified(signal_keys, cfg, fields, runs_dir="runs"):
    """Return set of signal_keys that already have cache entries."""
    fp = dataio.dataset_fingerprint(fields)
    h = config_hash(cfg)

    verified = set()
    cache_path = f"{runs_dir}/verify_cache.jsonl"
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                cached = json.loads(line)
                record = cached.get("record", {})
                if (record.get("dataset_fingerprint") == fp and
                    record.get("config_hash") == h):
                    verified.add(record.get("signal_key"))

    return signal_keys & verified


def holdout_check(tree, full_fields, cfg, direction, runs_dir="runs"):
    """Check factor on holdout set.

    Returns: dict with mean, t, n, uses
    """
    os.makedirs(runs_dir, exist_ok=True)

    holdout_frac = cfg.get("holdout_fraction", 0)
    if holdout_frac <= 0:
        return {"mean": 0.0, "t": 0.0, "n": 0, "uses": 0}

    # Trim to holdout
    search_fields, holdout_start = dataio.trim_holdout(full_fields, holdout_frac)
    if holdout_start is None:
        return {"mean": 0.0, "t": 0.0, "n": 0, "uses": 0}

    # Get full factor on holdout + embargo
    embargo = int(cfg.get("embargo_bars", 0))
    close = full_fields["close"]
    idx = close.index
    holdout_idx_full = idx[idx.get_loc(holdout_start):]

    # Apply embargo: skip first embargo_bars
    holdout_idx = holdout_idx_full[embargo:]

    # Evaluate factor
    try:
        tree_canonical = ex.canonicalize(tree)
        factor = ex.evaluate_factor(tree_canonical, full_fields)
    except Exception:
        return {"mean": 0.0, "t": 0.0, "n": 0, "uses": 0}

    # Compute IC on holdout
    import metrics as mx
    fwd = mx.forward_returns(close, cfg["horizon"], cfg["lag"])
    ic = mx.ic_series(factor.loc[holdout_idx], fwd.loc[holdout_idx],
                      cfg.get("min_names", 10))
    ic_adj = ic * direction

    # Compute stats
    v = ic_adj.dropna()
    if len(v) < 20:
        return {"mean": 0.0, "t": 0.0, "n": len(v), "uses": 0}

    mean = float(v.mean())
    std = float(v.std())
    n = len(v)
    t = mean / (std / (n ** 0.5)) if std > 0 else 0.0

    # Count uses
    holdout_log = f"{runs_dir}/holdout_log.jsonl"
    h = config_hash(cfg)
    fp = dataio.dataset_fingerprint(full_fields)
    uses = 0
    if os.path.exists(holdout_log):
        with open(holdout_log, "r", encoding="utf-8") as f:
            for line in f:
                entry = json.loads(line)
                if (entry.get("config_hash") == h and
                    entry.get("dataset_fingerprint") == fp):
                    uses += 1
    uses += 1

    # Append to log
    try:
        sig_key = ex.signal_key(tree)
    except Exception:
        sig_key = tree.to_str()

    with open(holdout_log, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "expr": tree.to_str(),
            "signal_key": sig_key,
            "config_hash": h,
            "dataset_fingerprint": dataio.dataset_fingerprint(full_fields),
            "mean": mean,
            "t": t,
            "n": n,
        }) + "\n")

    # Print
    print(f"[HOLDOUT] mean={mean:.4f} t={t:.2f} n={n} "
          f"(holdout used {uses} times — every look weakens it)")

    return {"mean": mean, "t": t, "n": n, "uses": uses}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expr", required=True, help='e.g. "reverse(ts_delta(close, 5))"')
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--synthetic-effect", type=float, default=0.0)
    ap.add_argument("--symbols", default="", help="comma separated Bybit symbols")
    ap.add_argument("--symbols-file", default="", help="one symbol per line")
    ap.add_argument("--universe-file", default="")
    ap.add_argument("--timeframe", default="1d", choices=["1d", "4h", "1h", "15m"])
    ap.add_argument("--data-dir", default="data_cache")
    ap.add_argument("--no-refresh", action="store_true", help="local cache only, never hit network")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--origin", choices=["manual", "mined"], default="manual")
    ap.add_argument("--search-breadth", type=int, default=1)
    ap.add_argument("--final-holdout", action="store_true")
    ap.add_argument("--runs-dir", default="runs")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["timeframe"] = args.timeframe
    dataio.configure_universe(cfg, args.universe_file)

    # Validate gate order up front; a bad config must fail before any work.
    gates.resolve_gate_order(cfg)

    if args.synthetic:
        from synthetic import make_synthetic
        full_fields = make_synthetic(effect=args.synthetic_effect, seed=args.seed)
        dataset = f"synthetic(effect={args.synthetic_effect})"
    else:
        symbols = dataio.resolve_symbols(
            args.symbols_file, args.universe_file,
            [s.strip() for s in args.symbols.split(",") if s.strip()])
        if not symbols:
            raise SystemExit("provide --symbols / --symbols-file / --universe-file, or use --synthetic")

        universe_cfg = cfg.get("universe")
        extra_fields = cfg.get("extra_fields", [])
        full_fields = dataio.build_panel(
            symbols, args.timeframe, args.data_dir,
            refresh=not args.no_refresh,
            extra_fields=extra_fields,
            universe_cfg=universe_cfg, universe_file=args.universe_file
        )
        dataset = f"bybit:{args.timeframe}:{len(full_fields['close'].columns)}syms"

    # Trim to search fields
    search_fields, _ = dataio.trim_holdout(full_fields, cfg.get("holdout_fraction", 0))

    tree = ex.parse(args.expr)

    # Verify on search fields
    record = verify(tree, search_fields, cfg, seed=args.seed, origin=args.origin,
                   search_breadth=args.search_breadth, dataset=dataset,
                   runs_dir=args.runs_dir)

    # Holdout check if requested
    if args.final_holdout and record.get("verdict"):
        holdout_check(tree, full_fields, cfg, direction=record.get("direction", 1.0),
                     runs_dir=args.runs_dir)


if __name__ == "__main__":
    main()
