"""Minimal GP factor miner (no external GP dependency).

Anti-overfit design:
- fitness = |IS ICIR| - parsimony * nodes - turnover_penalty   (never raw returns, never full-sample)
- hard caps: depth <= max_depth, nodes <= max_nodes (invalid offspring rejected)
- small operator set, hoist mutation against bloat, early stop on stagnation

Usage:
  python miner.py                         # synthetic demo
  python miner.py --symbols-file symbols_l1.txt
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

import numpy as np
import yaml

import candidate_stream
import expression as ex
import gates
import metrics as mx
import ops
import run_pipeline as rp


class Miner:
    def __init__(self, cfg, fields, is_idx, seed=0):
        self.cfg = cfg
        self.m = cfg["miner"]
        self.fields = fields
        self.is_idx = is_idx
        self.fwd = mx.forward_returns(fields["close"], cfg["horizon"], cfg["lag"]).loc[is_idx]
        self.rng = random.Random(seed)
        self.evaluated = 0
        self.cache = {}
        self.gen = 0
        self.stream = candidate_stream.CandidateStream(seed=seed)

        # Get caps from gates config
        g = cfg["gates"]
        self.max_nodes = int(g.get("g3_max_nodes", self.m.get("max_nodes", 12)))
        self.max_depth = int(g.get("g3_max_depth", self.m.get("max_depth", 4)))

        # Get terminals available in fields
        self.terminals = [t for t in ops.TERMINALS if t in fields]

    def _valid(self, t):
        try:
            ex.validate(t)
        except Exception:
            return False
        return ex.complexity(t) <= self.max_nodes and ex.depth(t) <= self.max_depth

    def _random(self):
        while True:
            t = ex.random_expr(self.rng, self.max_depth, terminals=self.terminals)
            if self._valid(t):
                return t

    def fitness(self, t):
        """Compute fitness with parsimony and turnover penalty."""
        # Use signal_key as cache key
        try:
            key = ex.signal_key(t)
        except ex.ConstantExpression:
            return -1e9
        except Exception:
            return -1e9

        if key in self.cache:
            return self.cache[key]

        self.evaluated += 1

        shown = None
        try:
            # Canonicalize and evaluate
            t_canonical = ex.canonicalize(t)
            core_t = ex.core(t_canonical)

            f = ex.evaluate_factor(core_t, self.fields).loc[self.is_idx]
            shown = t_canonical.to_str()

            # Check for constant-like behavior
            row_stds = f.std(axis=1)
            if (row_stds <= 1e-12).sum() > len(row_stds) * 0.5:
                self.cache[key] = -1e9
                self.stream.try_candidate(self.gen, self.evaluated, -1e9, shown)
                return -1e9

            # Compute IC
            ic = mx.ic_series(f, self.fwd, self.cfg["min_names"])
            st = mx.ic_stats(ic)

            if np.isfinite(st["icir"]):
                # Base fitness: |ICIR| - parsimony * complexity
                fit = abs(st["icir"]) - self.m["parsimony"] * ex.complexity(t_canonical)

                # Turnover penalty
                ac = mx.rank_autocorr(f, self.cfg.get("min_names", 10))
                if not np.isfinite(ac):
                    ac = 0.0
                turnover_penalty = self.cfg["gates"].get("g8_search_turnover_penalty", 0.0)
                fit -= turnover_penalty * (1.0 - ac)
            else:
                fit = -1e9
        except ex.ConstantExpression:
            fit = -1e9
        except Exception:
            fit = -1e9

        self.cache[key] = fit
        self.stream.try_candidate(self.gen, self.evaluated, fit, shown or t.to_str())
        return fit

    def _tournament(self, pop, fits):
        best, bf = None, -1e18
        for _ in range(self.m["tournament"]):
            i = self.rng.randrange(len(pop))
            if fits[i] > bf:
                bf, best = fits[i], pop[i]
        return best

    def _crossover(self, a, b):
        a = a.copy()
        na = [x for x in ex.nodes(a) if x.kind != "window"]
        nb = [x for x in ex.nodes(b) if x.kind != "window"]
        ta = self.rng.choice(na)
        tb = self.rng.choice(nb).copy()
        ta.kind, ta.name, ta.children, ta.value = tb.kind, tb.name, tb.children, tb.value
        return a

    def _subtree_mut(self, a):
        return self._crossover(a, self._random())

    def _hoist_mut(self, a):
        a = a.copy()
        calls = [x for x in ex.nodes(a) if x.kind == "call"]
        if not calls:
            return a
        t = self.rng.choice(calls)
        sub = [x for x in ex.nodes(t) if x.kind != "window" and x is not t]
        if not sub:
            return a
        s = self.rng.choice(sub)
        t.kind, t.name, t.children, t.value = s.kind, s.name, s.children, s.value
        return a

    def _point_mut(self, a):
        a = a.copy()
        t = self.rng.choice(ex.nodes(a))
        if t.kind == "window":
            t.value = self.rng.choice(ops.WINDOWS)
        elif t.kind == "terminal":
            t.name = self.rng.choice(self.terminals)
        elif t.name in ops.BINARY:
            t.name = self.rng.choice(ops.BINARY)
        elif t.name in ops.UNARY:
            t.name = self.rng.choice(ops.UNARY)
        else:
            t.name = self.rng.choice(ops.TS)
        return a

    def run(self, top_k=20, verbose=True, exclude_keys=frozenset()):
        """Run GP search.

        Returns: list of {"expr": normal_form_str, "signal_key", "fitness"}
        """
        m = self.m
        pop = [self._random() for _ in range(m["population"])]
        best_hist = []

        for gen in range(m["generations"]):
            self.gen = gen
            fits = [self.fitness(t) for t in pop]
            order = np.argsort(fits)[::-1]
            best_hist.append(fits[order[0]])
            self.stream.generation(gen, self.evaluated, fits[order[0]], pop[order[0]].to_str())

            if verbose:
                print(f"[miner] gen {gen}: best={fits[order[0]]:.4f} "
                      f"expr={pop[order[0]].to_str()} evaluated={self.evaluated}",
                      flush=True)

            # Early stop
            if len(best_hist) >= 4 and best_hist[-1] <= best_hist[-4] + 1e-6:
                if verbose:
                    print("[miner] early stop: no improvement for 3 generations",
                          flush=True)
                break

            # Elitism + breeding
            new = [pop[i].copy() for i in order[:max(2, m["population"] // 100)]]
            while len(new) < m["population"]:
                r = self.rng.random()
                if r < m["p_crossover"]:
                    child = self._crossover(self._tournament(pop, fits), self._tournament(pop, fits))
                elif r < m["p_crossover"] + m["p_subtree"]:
                    child = self._subtree_mut(self._tournament(pop, fits))
                elif r < m["p_crossover"] + m["p_subtree"] + m["p_hoist"]:
                    child = self._hoist_mut(self._tournament(pop, fits))
                elif r < m["p_crossover"] + m["p_subtree"] + m["p_hoist"] + m["p_point"]:
                    child = self._point_mut(self._tournament(pop, fits))
                else:
                    child = self._random()

                if self._valid(child):
                    new.append(child)

            pop = new

        # Collect results
        fits = [self.fitness(t) for t in pop]
        seen = {}
        for t, f in sorted(zip(pop, fits), key=lambda x: -x[1]):
            try:
                key = ex.signal_key(t)
            except Exception:
                key = t.to_str()

            # Skip constants and already-verified
            if key not in seen and key not in exclude_keys:
                try:
                    norm = ex.normal_form(ex.canonicalize(t)).to_str()
                except Exception:
                    norm = t.to_str()
                seen[key] = {"expr": norm, "signal_key": key, "fitness": float(f)}

            if len(seen) >= top_k:
                break

        return list(seen.values())


def _read_symbols(path):
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f
                if line.strip() and not line.startswith("#")]


def _run_real(args):
    import data as dataio

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["timeframe"] = args.timeframe

    dataio.configure_universe(cfg, args.universe_file)
    symbols = dataio.resolve_symbols(args.symbols_file, args.universe_file)
    if not symbols:
        raise SystemExit(f"no symbols found in {args.symbols_file}")

    # Load data
    universe_cfg = cfg.get("universe")
    extra_fields = cfg.get("extra_fields", [])
    full_fields = dataio.build_panel(
        symbols, args.timeframe, args.data_dir, refresh=not args.no_refresh,
        extra_fields=extra_fields, universe_cfg=universe_cfg, universe_file=args.universe_file
    )

    # Trim to search fields
    search_fields, _ = dataio.trim_holdout(full_fields, cfg.get("holdout_fraction", 0))

    n = len(search_fields["close"])
    is_n = int(n * cfg["is_fraction"])
    if is_n < 2:
        raise SystemExit(f"not enough bars for IS split: {n}")
    is_idx = search_fields["close"].index[:is_n]

    # Print config hash
    h = rp.config_hash(cfg)
    fp = dataio.dataset_fingerprint(search_fields)
    print(f"[miner] config hash={h} fingerprint={fp} "
          f"terminals={sorted([t for t in ops.TERMINALS if t in search_fields])}",
          flush=True)
    print(f"[miner] dataset=bybit:{args.timeframe}:{len(search_fields['close'].columns)}syms "
          f"bars={n} IS={is_n} ({cfg['is_fraction']:.1%})", flush=True)

    # Mine
    miner_obj = Miner(cfg, search_fields, is_idx, seed=args.seed)
    top = miner_obj.run(top_k=args.top_k * 3, exclude_keys=frozenset())

    # Keep only unique by signal_key, drop already-verified
    already_verified = rp.already_verified(
        {r["signal_key"] for r in top},
        cfg, search_fields, runs_dir=args.runs_dir
    )
    top = [r for r in top if r["signal_key"] not in already_verified][:args.top_k]

    print(f"\n[miner] evaluated {miner_obj.evaluated} candidates; top-{len(top)} IS candidates:",
          flush=True)
    for i, row in enumerate(top, 1):
        print(f"  {i:>2}. {row['fitness']:.4f}  {row['expr']}", flush=True)

    os.makedirs(args.runs_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = os.path.join(args.runs_dir, f"miner_{stamp}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "config_hash": h,
            "dataset": f"bybit:{args.timeframe}:{len(search_fields['close'].columns)}syms",
            "bars": n,
            "is_bars": is_n,
            "is_fraction": cfg["is_fraction"],
            "symbols": list(search_fields["close"].columns),
            "evaluated": miner_obj.evaluated,
            "top": top,
        }, f, indent=1)
    print(f"[miner] top candidates saved: {out}", flush=True)

    if args.no_verify:
        return

    # Verify candidates in-process
    print("\n[miner] verifying top candidates through gates", flush=True)
    for i, row in enumerate(top, 1):
        expr_str = row["expr"]
        print(f"\n===== candidate {i}/{len(top)}: {expr_str} =====", flush=True)
        try:
            tree = ex.parse(expr_str)
            rp.verify(tree, search_fields, cfg, seed=args.seed, origin="mined",
                     search_breadth=miner_obj.evaluated,
                     dataset=f"bybit:{args.timeframe}:{len(search_fields['close'].columns)}syms",
                     runs_dir=args.runs_dir)
        except Exception as e:
            print(f"[miner] verification failed: {e}", flush=True)
            raise SystemExit(f"[miner] verification failed for {expr_str}")


def _run_synthetic_demo():
    # small demo on synthetic data
    from synthetic import make_synthetic

    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    cfg["miner"]["population"] = 200
    cfg["miner"]["generations"] = 5
    fields = make_synthetic(effect=0.12, seed=1)
    n = len(fields["close"])
    is_idx = fields["close"].index[:int(n * cfg["is_fraction"])]
    top = Miner(cfg, fields, is_idx, seed=0).run(top_k=10)
    print(f"\nevaluated candidates; top:")
    for t in top:
        print(f"  {t['fitness']:.4f}  {t['expr']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Mine GP factors on IS data")
    ap.add_argument("--symbols-file", default="",
                    help="real-data symbol list; omit for synthetic demo")
    ap.add_argument("--universe-file", default="")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--timeframe", default="1d", choices=["1d", "4h", "1h", "15m"])
    ap.add_argument("--data-dir", default="data_cache")
    ap.add_argument("--no-refresh", action="store_true",
                    help="local cache only, never hit network")
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-verify", action="store_true",
                    help="skip verification of top candidates")
    ap.add_argument("--runs-dir", default="runs")
    args = ap.parse_args()

    if args.symbols_file or args.universe_file:
        _run_real(args)
    else:
        _run_synthetic_demo()
