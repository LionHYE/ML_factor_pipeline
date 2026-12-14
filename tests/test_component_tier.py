"""G5 symbol-permutation null, beta-hedged G8, verdict tiers and the component pool."""
import copy
import json
import os

import numpy as np
import pandas as pd
import pytest
import yaml

import component_pool as cp
import expression as ex
import gates
import metrics as mx
from synthetic import make_synthetic

ROOT = os.path.dirname(os.path.dirname(__file__))
ROOT_CFG = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))
EFFECT_EXPR = "reverse(ts_sum(log_ret, 5))"


@pytest.fixture(scope="module")
def good():
    return make_synthetic(n_symbols=30, n_days=750, effect=0.12, seed=1)


@pytest.fixture(scope="module")
def noise():
    return make_synthetic(n_symbols=30, n_days=750, effect=0.0, seed=2)


def cfg(**gate_overrides):
    c = copy.deepcopy(ROOT_CFG)
    c["gates"].update(gate_overrides)
    return c


def split(fields, c):
    close = fields["close"]
    is_idx = close.index[:int(len(close.index) * float(c["is_fraction"]))]
    return is_idx, mx.forward_returns(close, 1, 1)


def test_config_uses_permutation_null_beta_hedge_and_tiers():
    assert ROOT_CFG["gates"]["g5_null"] == "symbol_permutation"
    assert ROOT_CFG["gates"]["g8_beta_hedge"] is True
    assert ROOT_CFG["standalone_gates"] == ["G8_after_cost"]


def test_permutation_null_is_a_true_null_on_noise(noise):
    c = cfg()
    is_idx, fwd = split(noise, c)
    factor = ex.evaluate_factor(ex.parse(EFFECT_EXPR), noise)
    null = np.array(gates.permutation_null(factor, fwd, is_idx, 10, 200))
    assert len(null) == 200
    # |t| of N(0, 1): median 0.674; a contaminated null (the old placebo on crypto) had 1.32
    assert 0.5 < np.median(null) < 0.9
    assert gates.permutation_null(factor, fwd, is_idx, 10, 50) == list(null[:50])  # deterministic


def test_permutation_null_keeps_the_real_effect_out_of_the_null(good):
    c = cfg()
    is_idx, fwd = split(good, c)
    factor = ex.evaluate_factor(ex.parse(EFFECT_EXPR), good)
    real = abs(mx.ic_stats(mx.ic_series(factor.loc[is_idx], fwd.loc[is_idx], 10))["t"])
    null = gates.permutation_null(factor, fwd, is_idx, 10, 100)
    assert real > 5 * np.percentile(null, 99)


def test_g5_permutation_passes_effect_and_rejects_noise(good, noise):
    rg = {r["gate"]: r for r in gates.run_gates(ex.parse(EFFECT_EXPR), good, cfg())["results"]}
    rn = {r["gate"]: r for r in gates.run_gates(ex.parse(EFFECT_EXPR), noise, cfg())["results"]}
    assert rg["G5_placebo"]["status"] == "PASS" and rg["G5_placebo"]["detail"]["null"] == "symbol_permutation"
    assert rn["G5_placebo"]["status"] == "FAIL"


def test_beta_hedge_removes_market_drag_without_lookahead():
    idx = pd.date_range("2024-01-01", periods=400, freq="D")
    rng = np.random.default_rng(0)
    mkt = pd.Series(rng.normal(0.002, 0.03, len(idx)), index=idx)
    alpha = pd.Series(rng.normal(0.0005, 0.005, len(idx)), index=idx)
    net = alpha - 0.5 * mkt  # a short-beta long-short: positive alpha, negative beta
    fwd1 = pd.DataFrame({"A": mkt, "B": mkt}, index=idx)
    factor = pd.DataFrame(1.0, index=idx, columns=["A", "B"])
    hedged, beta = gates.beta_hedged(net, factor, fwd1, lag=1, window=60, cost=0.0)
    assert abs(beta.iloc[100:].mean() + 0.5) < 0.05
    assert hedged.iloc[100:].std() < 0.5 * net.iloc[100:].std()
    assert mx.annualized_sharpe(hedged.iloc[100:]) > mx.annualized_sharpe(net.iloc[100:]) + 0.5
    # beta_t only uses returns realised by t: changing a future return leaves past betas alone
    bumped = net.copy(); bumped.iloc[300] += 1.0
    _, beta2 = gates.beta_hedged(bumped, factor, fwd1, lag=1, window=60, cost=0.0)
    assert beta2.iloc[:302].equals(beta.iloc[:302]) and not beta2.iloc[302:].equals(beta.iloc[302:])


def _res(gate, status, blocking=True):
    return {"gate": gate, "status": status, "blocking": blocking}


def test_tiers():
    c = cfg()
    ok = [_res("G1_data", "PASS"), _res("G5_placebo", "PASS"), _res("G8_after_cost", "PASS")]
    assert gates.tier_of(ok, c) == {"verdict": True, "tier": "PASS"}
    g8 = [_res("G1_data", "PASS"), _res("G5_placebo", "PASS"), _res("G8_after_cost", "FAIL")]
    assert gates.tier_of(g8, c) == {"verdict": False, "tier": "COMPONENT"}
    g5 = [_res("G1_data", "PASS"), _res("G5_placebo", "FAIL"), _res("G8_after_cost", "FAIL")]
    assert gates.tier_of(g5, c)["tier"] == "REJECT"
    info = [_res("G1_data", "PASS"), _res("G4_is_ic", "FAIL", blocking=False), _res("G8_after_cost", "FAIL")]
    assert gates.tier_of(info, c)["tier"] == "COMPONENT"


def test_strict_g8_makes_a_real_effect_a_component(good):
    rep = gates.run_gates(ex.parse(EFFECT_EXPR), good, cfg(g8_min_after_cost_sharpe=1e9))
    assert rep["tier"] == "COMPONENT" and rep["verdict"] is False
    assert gates.run_gates(ex.parse(EFFECT_EXPR), good, cfg())["tier"] == "PASS"


def test_pool_drops_near_duplicates_and_keeps_distinct_signals(good, tmp_path):
    c = cfg()
    reg = tmp_path / "registry.jsonl"
    rows = [
        {"expr": "reverse(ts_sum(log_ret, 5))", "signal_key": "a", "config_hash": "h", "tier": "COMPONENT", "direction": 1.0},
        {"expr": "reverse(ts_sum(log_ret, 6))", "signal_key": "b", "config_hash": "h", "tier": "COMPONENT", "direction": 1.0},
        {"expr": "ts_std_dev(log_ret, 20)", "signal_key": "c", "config_hash": "h", "tier": "COMPONENT", "direction": 1.0},
        {"expr": "ts_mean(log_ret, 60)", "signal_key": "d", "config_hash": "h", "tier": "REJECT", "verdict": False},
        {"expr": "ts_mean(log_ret, 30)", "signal_key": "e", "config_hash": "other", "tier": "PASS"},
    ]
    reg.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    cands = cp.load_candidates(str(reg), "h")
    assert sorted(x["signal_key"] for x in cands) == ["a", "b", "c"]
    pool = cp.build_pool(cands, good, c, max_corr=0.7)
    exprs = [m["expr"] for m in pool["members"]]
    assert len(exprs) == 2 and "ts_std_dev(log_ret, 20)" in exprs
    lead = next(m for m in pool["members"] if m["cluster_size"] == 2)
    assert lead["duplicates"][0]["corr"] >= 0.7
    # with a loose bar nothing is a duplicate
    assert len(cp.build_pool(cands, good, c, max_corr=0.999)["members"]) == 3


def test_mean_rank_corr_identity_and_sign():
    rng = np.random.default_rng(1)
    f = pd.DataFrame(rng.normal(size=(50, 12)))
    a = cp.centered_ranks(f, 10)
    assert cp.mean_rank_corr(a, a, 10) == pytest.approx(1.0)
    assert cp.mean_rank_corr(a, cp.centered_ranks(-f, 10), 10) == pytest.approx(-1.0)
