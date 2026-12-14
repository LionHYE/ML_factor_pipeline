"""Contract tests for gates / run_pipeline / miner."""
import copy
import json
import re
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest
import yaml

import expression as ex
import gates
import metrics as mx
import miner
import run_pipeline as rp
from synthetic import make_synthetic

ROOT_CFG = yaml.safe_load(open(__import__("os").path.join(
    __import__("os").path.dirname(__import__("os").path.dirname(__file__)), "config.yaml"), encoding="utf-8"))

# regexes copied from LionAlgo services/factor_mining_runner.py
_CANDIDATE_RE = re.compile(r"candidate\s+(\d+)/(\d+):\s+(.+)", re.IGNORECASE)
_EXPRESSION_RE = re.compile(r"^\s*expr\s*:\s*(.+?)\s*$", re.IGNORECASE)
_DATASET_RE = re.compile(r"^\s*dataset\s*:\s*(.*?)\s+elapsed:\s*[^\s]+\s+direction:\s*([+-]?[\d.]+)", re.IGNORECASE)
_GATE_RESULT_RE = re.compile(r"^\s*\[(PASS|FAIL|SKIP)\]\s+(G\d+)(?:_[^\s]+)?", re.IGNORECASE)
_VERDICT_RE = re.compile(r"VERDICT\s*:\s*(PASS|COMPONENT|REJECT)", re.IGNORECASE)
_REGISTRY_RE = re.compile(r"registry:\s*M\s*=\s*(\d+)", re.IGNORECASE)
_CONFIG_HASH_RE = re.compile(r"hash=([0-9a-f]{12})", re.IGNORECASE)
_EVAL_RE = re.compile(r"evaluated\s+(\d+)\s+candidates", re.IGNORECASE)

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


def by_gate(report):
    return {r["gate"]: r for r in report["results"]}


# ---------------------------------------------------------------- config.yaml
def test_config_has_new_keys():
    g = ROOT_CFG["gates"]
    for k in ("g5_alpha", "g5_independence", "g8_entry_quantile", "g8_exit_quantile", "g8_search_turnover_penalty"):
        assert k in g, k
    assert ROOT_CFG["periods_per_year"] == "auto"
    assert 0 < ROOT_CFG["holdout_fraction"] < 0.5
    assert ROOT_CFG["non_blocking_gates"] == ["G4_is_ic", "G11_bootstrap"]
    assert ROOT_CFG["short_circuit"] is False
    assert ROOT_CFG["gate_order"][0] == "G1_data" and len(ROOT_CFG["gate_order"]) == 11
    assert "max_nodes" not in ROOT_CFG["miner"] and "max_depth" not in ROOT_CFG["miner"]


@pytest.mark.parametrize("tf,expected", [("1d", 365), ("4h", 2190), ("1h", 8760), ("15m", 35040)])
def test_periods_per_year_auto(tf, expected):
    c = cfg()
    c["timeframe"] = tf
    assert gates.resolve_periods_per_year(c) == expected
    c["periods_per_year"] = 252
    assert gates.resolve_periods_per_year(c) == 252


# ---------------------------------------------------------------- G8 buffer
def test_g8_buffer_positions():
    idx = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")
    # 10 names, name A path: enters at .85, holds at .65, exits at .55
    ranks = pd.DataFrame(0.5, index=idx, columns=list("ABCDEFGHIJ"))
    ranks["A"] = [0.85, 0.65, 0.55, 0.65, 0.9]
    ranks["B"] = [0.1, 0.35, 0.45, 0.3, np.nan]
    pos = gates.g8_buffer_positions(ranks, entry_q=0.2, exit_q=0.4)
    assert list(pos["A"] > 0) == [True, True, False, False, True]
    assert list(pos["B"] < 0) == [True, True, False, False, False]
    assert pos["B"].iloc[4] == 0  # NaN rank -> flat
    for _, row in pos.iterrows():
        assert row[row > 0].sum() in (0, pytest.approx(1.0))
        assert row[row < 0].sum() in (0, pytest.approx(-1.0))


def test_g8_buffer_lowers_turnover(good):
    f = ex.evaluate_factor(ex.parse(EFFECT_EXPR), good)
    ranks = f.rank(axis=1, pct=True)
    tight = gates.g8_buffer_positions(ranks, 0.2, 0.2)
    loose = gates.g8_buffer_positions(ranks, 0.2, 0.4)
    t_tight = (tight - tight.shift(1)).abs().sum(axis=1).mean()
    t_loose = (loose - loose.shift(1)).abs().sum(axis=1).mean()
    assert t_loose < t_tight * 0.9


# ---------------------------------------------------------------- G5
def test_g5_threshold_math():
    null = list(np.abs(np.random.default_rng(0).normal(0, 1.5, 400)))
    one = gates.g5_threshold(null, percentile=99, alpha=0.05, independence=0.1, breadth=1)
    sigma = float(np.median(null)) / 0.6745
    assert one["sigma"] == pytest.approx(sigma, rel=1e-6)
    assert one["m_eff"] == 1
    assert one["breadth_threshold"] == pytest.approx(sigma * NormalDist().inv_cdf(1 - 0.05 / 2), rel=1e-6)
    assert one["threshold"] == pytest.approx(max(one["breadth_threshold"], float(np.percentile(null, 99))))
    big = gates.g5_threshold(null, 99, 0.05, 0.1, breadth=20000)
    assert big["m_eff"] == pytest.approx(2000)
    assert big["breadth_threshold"] == pytest.approx(sigma * NormalDist().inv_cdf(1 - 0.05 / 4000), rel=1e-6)
    assert big["threshold"] > one["threshold"]
    looser = gates.g5_threshold(null, 99, 0.05, 0.01, breadth=20000)
    assert looser["threshold"] < big["threshold"]


def test_placebo_null_is_cached_and_seed_independent(good, tmp_path, monkeypatch):
    c = cfg(g5_n_placebo=60)
    c["timeframe"] = "1d"
    idx = good["close"].index
    is_idx = idx[: int(len(idx) * c["is_fraction"])]
    fwd = mx.forward_returns(good["close"], 1, 1)
    a = gates.placebo_null(good, c, is_idx, fwd, cache_dir=str(tmp_path))
    assert len(a) >= 50 and len(list(tmp_path.iterdir())) == 1
    calls = {"n": 0}
    real = ex.evaluate_factor

    def counting(*args, **kw):
        calls["n"] += 1
        return real(*args, **kw)

    monkeypatch.setattr(ex, "evaluate_factor", counting)
    b = gates.placebo_null(good, c, is_idx, fwd, cache_dir=str(tmp_path))
    assert calls["n"] == 0 and b == a
    # different data -> different cache entry
    other = make_synthetic(n_symbols=30, n_days=750, effect=0.0, seed=9)
    gates.placebo_null(other, c, is_idx, mx.forward_returns(other["close"], 1, 1), cache_dir=str(tmp_path))
    assert len(list(tmp_path.iterdir())) == 2


# ---------------------------------------------------------------- run_gates structure
def test_result_schema_and_default_order(good, tmp_path):
    rep = gates.run_gates(ex.parse(EFFECT_EXPR), good, cfg(), seed=0, null_cache_dir=str(tmp_path))
    names = [r["gate"] for r in rep["results"]]
    assert names == ROOT_CFG["gate_order"]
    for r in rep["results"]:
        assert r["status"] in ("PASS", "FAIL", "SKIP")
        assert r["passed"] == (r["status"] == "PASS")
        assert isinstance(r["blocking"], bool)
    g = by_gate(rep)
    assert g["G4_is_ic"]["blocking"] is False and g["G11_bootstrap"]["blocking"] is False
    assert g["G8_after_cost"]["blocking"] is True


def test_sanity_effect_detected_and_noise_rejected(good, noise, tmp_path):
    rep = gates.run_gates(ex.parse(EFFECT_EXPR), good, cfg(), seed=0, null_cache_dir=str(tmp_path))
    g = by_gate(rep)
    for k in ("G1_data", "G2_lookahead", "G4_is_ic", "G5_placebo", "G10_oos", "G11_bootstrap"):
        assert g[k]["status"] == "PASS", (k, g[k]["detail"])
    assert rep["direction"] == 1.0  # reversal factor already carries the minus sign
    assert not gates.run_gates(ex.parse(EFFECT_EXPR), noise, cfg(), seed=0, null_cache_dir=str(tmp_path))["verdict"]


def test_mined_origin_skips_g2_g3(good, tmp_path):
    # a manual expression that violates G3 caps: complexity fails for manual, skipped for mined
    big = "add(add(ts_mean(returns, 5), ts_mean(body, 5)), add(ts_mean(log_ret, 5), ts_mean(hl_range, 5)))"
    c = cfg(g3_max_nodes=5)
    man = by_gate(gates.run_gates(ex.parse(big), good, c, null_cache_dir=str(tmp_path)))
    mined = by_gate(gates.run_gates(ex.parse(big), good, c, origin="mined", null_cache_dir=str(tmp_path)))
    assert man["G3_complexity"]["status"] == "FAIL"
    assert mined["G3_complexity"]["status"] == "SKIP" and mined["G2_lookahead"]["status"] == "SKIP"


def test_non_blocking_gate_does_not_decide_verdict(good, tmp_path):
    tree = ex.parse(EFFECT_EXPR)
    base = gates.run_gates(tree, good, cfg(), null_cache_dir=str(tmp_path))
    strict = gates.run_gates(tree, good, cfg(g4_min_abs_t=1e9), null_cache_dir=str(tmp_path))
    assert by_gate(strict)["G4_is_ic"]["status"] == "FAIL"
    assert strict["verdict"] == base["verdict"]
    c = cfg(g4_min_abs_t=1e9)
    c["non_blocking_gates"] = []
    assert gates.run_gates(tree, good, c, null_cache_dir=str(tmp_path))["verdict"] is False


def test_blocking_failure_rejects(good, tmp_path):
    rep = gates.run_gates(ex.parse(EFFECT_EXPR), good, cfg(g8_min_after_cost_sharpe=1e9), null_cache_dir=str(tmp_path))
    assert by_gate(rep)["G8_after_cost"]["status"] == "FAIL" and rep["verdict"] is False


def test_gate_order_and_short_circuit(good, tmp_path, monkeypatch):
    c = cfg(g1_min_coverage=1.5)  # impossible -> G1 fails
    c["short_circuit"] = True
    called = {"n": 0}
    monkeypatch.setattr(gates, "placebo_null", lambda *a, **k: called.__setitem__("n", called["n"] + 1) or [])
    rep = gates.run_gates(ex.parse(EFFECT_EXPR), good, c, null_cache_dir=str(tmp_path))
    st = [r["status"] for r in rep["results"]]
    assert st[0] == "FAIL" and set(st[1:]) == {"SKIP"}
    assert all(r["detail"].get("reason") == "short_circuit" for r in rep["results"][1:])
    assert called["n"] == 0 and rep["verdict"] is False

    order = list(ROOT_CFG["gate_order"])
    order.remove("G8_after_cost")
    order.insert(4, "G8_after_cost")  # G1 G2 G3 G4 G8 ...
    c2 = cfg(g8_min_after_cost_sharpe=1e9)
    c2["gate_order"] = order
    c2["short_circuit"] = True
    rep2 = gates.run_gates(ex.parse(EFFECT_EXPR), good, c2, null_cache_dir=str(tmp_path))
    names = [r["gate"] for r in rep2["results"]]
    assert names == order
    g = by_gate(rep2)
    assert g["G8_after_cost"]["status"] == "FAIL"
    assert all(g[k]["status"] == "SKIP" for k in order[5:])
    assert called["n"] == 0  # G5 comes after G8 now, so the null was never built


def test_constant_expression_rejected_as_eval_error(good):
    rep = gates.run_gates(ex.parse("sign(rank(returns))"), good, cfg())
    assert rep["verdict"] is False and rep["results"][0]["gate"] == "G0_eval"


def test_g8_detail_reports_turnover_and_uses_buffer(good, tmp_path):
    tree = ex.parse(EFFECT_EXPR)
    a = by_gate(gates.run_gates(tree, good, cfg(g8_exit_quantile=0.2), null_cache_dir=str(tmp_path)))["G8_after_cost"]["detail"]
    b = by_gate(gates.run_gates(tree, good, cfg(g8_exit_quantile=0.45), null_cache_dir=str(tmp_path)))["G8_after_cost"]["detail"]
    for k in ("after_cost_sharpe", "gross_sharpe", "mean_turnover"):
        assert k in a
    assert b["mean_turnover"] < a["mean_turnover"]


# ---------------------------------------------------------------- run_pipeline.verify
def test_config_hash():
    c = cfg()
    h = rp.config_hash(c)
    assert re.fullmatch(r"[0-9a-f]{12}", h)
    c2 = copy.deepcopy(c)
    c2["note"] = "different note"
    assert rp.config_hash(c2) == h
    c3 = cfg(g8_min_after_cost_sharpe=0.5)
    assert rp.config_hash(c3) != h


def test_config_hash_ignores_miner_params_but_tracks_new_rules():
    c = cfg()
    h = rp.config_hash(c)
    c2 = copy.deepcopy(c)
    c2["miner"]["population"] = 5
    assert rp.config_hash(c2) == h
    for key, value in (("holdout_fraction", 0.2), ("timeframe", "4h"), ("non_blocking_gates", []),
                       ("universe", {"min_history_bars": 1}), ("extra_fields", [])):
        c3 = copy.deepcopy(c)
        c3[key] = value
        assert rp.config_hash(c3) != h, key


@pytest.mark.parametrize("order,message", [
    (["G2_lookahead", "G1_data"] + ROOT_CFG["gate_order"][2:], "G1_data must run before"),
    (["G1_data", "G3_complexity", "G4_is_ic", "G2_lookahead"] + ROOT_CFG["gate_order"][4:], "G2_lookahead must run before G4_is_ic"),
    (["G1_data", "G2_lookahead", "G3_complexity", "G5_placebo", "G4_is_ic"] + ROOT_CFG["gate_order"][5:], "G4_is_ic must run before G5_placebo"),
    (ROOT_CFG["gate_order"][:-1], "exactly G1-G11"),
    (ROOT_CFG["gate_order"][:-1] + ["G1_data"], "exactly G1-G11"),
])
def test_invalid_gate_order_rejected(good, order, message):
    c = cfg()
    c["gate_order"] = order
    with pytest.raises(ValueError, match=message):
        gates.run_gates(ex.parse(EFFECT_EXPR), good, c)


def test_harvest_ignores_non_blocking_and_groups_by_hash(tmp_path, capsys, monkeypatch):
    import harvest
    reg = tmp_path / "registry.jsonl"
    rows = [
        {"time": "t1", "expr": "rank(a)", "signal_key": "a", "config_hash": "h1", "verdict": False,
         "gates": {"G4_is_ic": False, "G8_after_cost": False}, "non_blocking": ["G4_is_ic"], "skipped": []},
        {"time": "t2", "expr": "rank(b)", "signal_key": "b", "config_hash": "h1", "verdict": True,
         "gates": {"G4_is_ic": False}, "non_blocking": ["G4_is_ic"], "skipped": ["G2_lookahead"]},
        {"time": "t3", "expr": "rank(c)", "config_hash": "h2", "verdict": False, "gates": {"G5_placebo": False}},
    ]
    reg.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["harvest.py", "--registry", str(reg)])
    harvest.main()
    out = capsys.readouterr().out
    assert "config groups: 2" in out
    h1 = out.split("config_hash: h1", 1)[1].split("config_hash: h2", 1)[0]
    assert "G8_after_cost" in h1 and "G4_is_ic" not in h1
    assert "rank(b)" in h1


def _parse_block(text):
    out = {"gates": {}, "skipped": [], "info": []}
    for line in text.splitlines():
        if m := _EXPRESSION_RE.match(line):
            out["expr"] = m.group(1)
        if m := _DATASET_RE.match(line):
            out["direction"] = float(m.group(2))
        if m := _CONFIG_HASH_RE.search(line):
            out["hash"] = m.group(1)
        if m := _GATE_RESULT_RE.match(line):
            if m.group(1).upper() == "SKIP":
                out["skipped"].append(m.group(2))
            else:
                out["gates"][m.group(2)] = m.group(1).upper() == "PASS"
            if "(info)" in line:
                out["info"].append(m.group(2))
        if m := _VERDICT_RE.search(line):
            out["verdict"] = m.group(1).upper()
        if m := _REGISTRY_RE.search(line):
            out["M"] = int(m.group(1))
    return out


def test_verify_output_cache_and_registry_dedupe(good, tmp_path, capsys):
    c = cfg()
    c["timeframe"] = "1d"
    runs = str(tmp_path / "runs")
    rec1 = rp.verify(ex.parse(EFFECT_EXPR), good, c, seed=0, origin="mined", search_breadth=500,
                     dataset="synthetic", runs_dir=runs)
    out1 = _parse_block(capsys.readouterr().out)
    assert out1["expr"] == EFFECT_EXPR or out1["expr"] == ex.normal_form(ex.parse(EFFECT_EXPR)).to_str()
    assert out1["hash"] == rp.config_hash(c)
    assert set(out1["skipped"]) == {"G2", "G3"}
    assert set(out1["info"]) == {"G4", "G11"}
    assert out1["M"] == 1 and out1["verdict"] in ("PASS", "COMPONENT", "REJECT")
    assert rec1["config_hash"] == out1["hash"] and rec1["search_breadth"] == 500

    # equivalent expression -> cache hit, registry not appended
    rp.verify(ex.parse("rank(rank(reverse(ts_sum(log_ret, 5))))"), good, c, seed=0, origin="mined",
              search_breadth=500, dataset="synthetic", runs_dir=runs)
    text2 = capsys.readouterr().out
    assert "[cache] hit" in text2
    out2 = _parse_block(text2)
    assert out2["M"] == 1 and out2["gates"] == out1["gates"] and out2["verdict"] == out1["verdict"]
    lines = open(f"{runs}/registry.jsonl", encoding="utf-8").read().strip().splitlines()
    assert len(lines) == 1
    reg = json.loads(lines[0])
    for k in ("signal_key", "config_hash", "dataset_fingerprint", "origin", "search_breadth"):
        assert k in reg

    # different config -> new test
    rp.verify(ex.parse(EFFECT_EXPR), good, cfg(g8_min_after_cost_sharpe=0.5) | {"timeframe": "1d"}, seed=0,
              origin="mined", search_breadth=500, dataset="synthetic", runs_dir=runs)
    assert _parse_block(capsys.readouterr().out)["M"] == 2

    assert rp.already_verified({"ts_sum(log_ret, 5)", "returns"}, c, good, runs) == {"ts_sum(log_ret, 5)"}


def test_holdout_check_logs_each_use(good, tmp_path):
    c = cfg()
    c["timeframe"] = "1d"
    tree = ex.parse(EFFECT_EXPR)
    r1 = rp.holdout_check(tree, good, c, direction=1.0, runs_dir=str(tmp_path))
    for k in ("mean", "t", "n", "uses"):
        assert k in r1
    assert r1["n"] > 30 and r1["uses"] == 1
    r2 = rp.holdout_check(tree, good, c, direction=1.0, runs_dir=str(tmp_path))
    assert r2["uses"] == 2 and r2["mean"] == pytest.approx(r1["mean"])


# ---------------------------------------------------------------- miner
def _miner(fields, **gate_overrides):
    c = cfg(**gate_overrides)
    c["timeframe"] = "1d"
    idx = fields["close"].index
    return miner.Miner(c, fields, idx[: int(len(idx) * c["is_fraction"])], seed=0)


def test_miner_fitness_dedupes_equivalent_and_rejects_constants(good):
    m = _miner(good)
    a = m.fitness(ex.parse("ts_sum(log_ret, 5)"))
    b = m.fitness(ex.parse("rank(rank(reverse(ts_sum(log_ret, 5))))"))
    assert a == b and m.evaluated == 1
    assert m.fitness(ex.parse("sign(rank(returns))")) <= -1e8
    assert m.fitness(ex.parse("rank(log_dvol)")) > -1e8  # legit non-constant


def test_miner_turnover_penalty(good):
    t = ex.parse("returns")
    m0 = _miner(good, g8_search_turnover_penalty=0.0)
    m1 = _miner(good, g8_search_turnover_penalty=0.5)
    ac = mx.rank_autocorr(ex.evaluate_factor(t, good).loc[m0.is_idx], m0.cfg["min_names"])
    assert m0.fitness(t) - m1.fitness(t) == pytest.approx(0.5 * (1 - ac), abs=1e-9)


def test_miner_uses_gate_caps_and_excludes_known(good, capsys):
    m = _miner(good, g3_max_nodes=6, g3_max_depth=3)
    m.m["population"] = 60
    m.m["generations"] = 2
    top = m.run(top_k=5, exclude_keys={"returns"})
    assert top
    for row in top:
        t = ex.parse(row["expr"])
        assert row["expr"] == ex.normal_form(t).to_str()
        assert row["signal_key"] == ex.signal_key(t) and row["signal_key"] != "returns"
        assert ex.complexity(ex.parse(row["signal_key"])) <= 6
    assert len({r["signal_key"] for r in top}) == len(top)
    out = capsys.readouterr().out
    assert re.search(r"\[miner\] gen 0: best=[+-]?[\d.]+ expr=.+ evaluated=\d+", out)
