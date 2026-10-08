"""The live candidate stream: throttled, side-channel, and never allowed to hurt a run."""
import json
import os

import pytest

import candidate_stream as cs
import expression as ex
import miner


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def read(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def test_disabled_without_a_path_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv(cs.ENV_VAR, raising=False)
    stream = cs.CandidateStream()
    assert stream.enabled is False
    assert stream.try_candidate(0, 1, 0.5, "x") is False
    assert stream.generation(0, 1, 0.5, "x") is False
    assert list(tmp_path.iterdir()) == []


def test_path_comes_from_the_environment(tmp_path, monkeypatch):
    target = tmp_path / "s.jsonl"
    monkeypatch.setenv(cs.ENV_VAR, str(target))
    stream = cs.CandidateStream(seed=7)
    assert stream.try_candidate(2, 10, 0.25, "rank(close)") is True
    assert read(target) == [{"kind": "try", "seed": 7, "gen": 2, "n": 10, "fit": 0.25, "expr": "rank(close)"}]


def test_throttle_is_time_based(tmp_path):
    clock = FakeClock()
    stream = cs.CandidateStream(path=str(tmp_path / "s.jsonl"), per_second=2.0, clock=clock)
    written = [stream.try_candidate(0, i, 0.1, "e") for i in range(50)]
    assert written.count(True) == 1, "a burst inside one interval must produce a single line"
    clock.now += 0.6
    assert stream.try_candidate(0, 99, 0.1, "e") is True
    assert len(read(tmp_path / "s.jsonl")) == 2


def test_rejected_individuals_have_null_fitness_and_generations_bypass_the_throttle(tmp_path):
    clock = FakeClock()
    path = tmp_path / "s.jsonl"
    stream = cs.CandidateStream(path=str(path), per_second=1.0, clock=clock)
    stream.try_candidate(1, 5, -1e9, "const")
    stream.generation(1, 5, 0.3333333, "best")
    stream.generation(2, 9, 0.4, "better")
    events = read(path)
    assert events[0]["fit"] is None
    assert [e["kind"] for e in events] == ["try", "gen", "gen"]
    assert events[1]["fit"] == 0.3333


def test_file_restarts_when_it_grows_past_the_cap(tmp_path):
    path = tmp_path / "s.jsonl"
    stream = cs.CandidateStream(path=str(path), per_second=1000.0, clock=FakeClock(), max_bytes=300)
    for i in range(40):
        stream.generation(0, i, 0.1, "e" * 30)
    assert os.path.getsize(path) <= 300 + 200, "the file must not grow without bound"
    assert read(path)[-1]["n"] == 39, "after a restart the newest events are still there"


def test_an_unwritable_path_never_raises(tmp_path):
    stream = cs.CandidateStream(path=str(tmp_path / "missing_dir" / "s.jsonl"), clock=FakeClock())
    assert stream.try_candidate(0, 1, 0.1, "x") is False
    assert stream.generation(0, 1, 0.1, "x") is False


def _miner(fields, target):
    import yaml
    cfg = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml"), encoding="utf-8"))
    cfg["timeframe"] = "1d"
    idx = fields["close"].index
    m = miner.Miner(cfg, fields, idx[: int(len(idx) * cfg["is_fraction"])], seed=3)
    m.stream = cs.CandidateStream(path=str(target), per_second=1e6, seed=3)
    return m


@pytest.fixture(scope="module")
def fields():
    from synthetic import make_synthetic
    return make_synthetic(n_symbols=30, n_days=500, effect=0.12, seed=1)


def test_miner_streams_what_it_evaluates_and_not_cached_repeats(tmp_path, fields):
    target = tmp_path / "s.jsonl"
    m = _miner(fields, target)
    m.fitness(ex.parse("ts_sum(log_ret, 5)"))
    m.fitness(ex.parse("rank(rank(reverse(ts_sum(log_ret, 5))))"))  # same signal: cache hit
    m.fitness(ex.parse("sign(rank(returns))"))                       # constant: dropped before evaluation
    events = read(target)
    assert [e["kind"] for e in events] == ["try"], "one scored individual; cache hits and constants are not re-streamed"
    assert events[0]["fit"] is not None
    assert all(e["seed"] == 3 and e["gen"] == 0 for e in events)
    assert "rank(rank(" not in events[0]["expr"], "the shown expression is the canonical form that was scored"


def test_a_run_writes_generation_markers_and_leaves_the_main_log_unchanged(tmp_path, fields, capsys):
    target = tmp_path / "s.jsonl"
    m = _miner(fields, target)
    m.m = dict(m.m, population=30, generations=3)
    m.run(top_k=3)
    out = capsys.readouterr().out
    gens = [e for e in read(target) if e["kind"] == "gen"]
    assert [g["gen"] for g in gens][:2] == [0, 1]
    assert "[miner] gen 0: best=" in out and "try" not in out and "kind" not in out
