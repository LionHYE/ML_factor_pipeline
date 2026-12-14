import sys
from types import SimpleNamespace

import pandas as pd
import pytest

import data
import expression as ex
import run_pipeline as rp


@pytest.fixture
def universe_file(tmp_path):
    path = tmp_path / "universe.csv"
    path.write_text("date,symbol\n2024-01-01,BTCUSDT\n2024-01-02,1000PEPEUSDT\n", encoding="utf-8")
    return path


def raw_panel():
    # Local Jan 2 07:00 is still Jan 1 in UTC.
    idx = pd.DatetimeIndex(["2024-01-01 00:00", "2024-01-01 23:00", "2024-01-02 00:00", "2024-01-03 00:00"], tz="UTC").tz_convert("Asia/Taipei")
    close = pd.DataFrame([[10., 20.], [11., 22.], [12., 21.], [13., 23.]], index=idx, columns=["BTCUSDT", "1000PEPEUSDT"])
    return {key: close.copy() for key in ("open", "high", "low", "close", "volume")}


def test_daily_membership_masks_intraday_utc_and_preserves_base_eligibility(universe_file, monkeypatch):
    raw = raw_panel()
    raw["close"].iloc[0, 0] = float("nan")
    monkeypatch.setattr(data, "load_or_fetch", lambda symbol, *a, **kw: pd.DataFrame({k: v[symbol] for k, v in raw.items()}))
    fields = data.build_panel(list(raw["close"].columns), "1h", extra_fields=(), universe_file=universe_file)
    assert fields["eligible"].values.tolist() == [[False, False], [True, False], [False, True], [False, False]]
    factor = ex.evaluate_factor(ex.parse("close"), fields)
    assert factor.notna().values.tolist() == [[False, False], [True, False], [False, True], [False, False]]


def test_symbol_sources_are_unioned(universe_file, tmp_path):
    symbols = tmp_path / "symbols.txt"
    symbols.write_text("# comment\nETHUSDT\nBTCUSDT\n", encoding="utf-8")
    assert data.resolve_symbols(None, universe_file) == ["BTCUSDT", "1000PEPEUSDT"]
    assert data.resolve_symbols(symbols, universe_file) == ["ETHUSDT", "BTCUSDT", "1000PEPEUSDT"]


def test_content_changes_dataset_and_config_fingerprints_even_outside_panel(universe_file):
    cfg = {"timeframe": "1h"}
    fixed = data.derive_fields(raw_panel())
    first = data.apply_universe(data.derive_fields(raw_panel()), data.read_universe(universe_file))
    data.configure_universe(cfg, universe_file)
    first_hash = rp.config_hash(cfg)
    universe_file.write_text(universe_file.read_text() + "2025-01-01,BTCUSDT\n", encoding="utf-8")
    second = data.apply_universe(data.derive_fields(raw_panel()), data.read_universe(universe_file))
    data.configure_universe(cfg, universe_file)
    pd.testing.assert_frame_equal(first["eligible"], second["eligible"])
    assert len({data.dataset_fingerprint(fixed), data.dataset_fingerprint(first), data.dataset_fingerprint(second)}) == 3
    assert first_hash != rp.config_hash(cfg)
    trimmed, _ = data.trim_holdout(second, 0.25)
    assert trimmed["eligible"].attrs == second["eligible"].attrs


def test_unloadable_symbols_are_listed_and_two_required(monkeypatch, capsys):
    raw = raw_panel()
    def load(symbol, *a, **kw):
        if symbol == "MISSINGUSDT":
            raise RuntimeError("delisted")
        return pd.DataFrame({k: v.iloc[:, 0] for k, v in raw.items()})
    monkeypatch.setattr(data, "load_or_fetch", load)
    fields = data.build_panel(["BTCUSDT", "ETHUSDT", "MISSINGUSDT"], extra_fields=())
    assert list(fields["close"].columns) == ["BTCUSDT", "ETHUSDT"]
    assert "skipped symbols: MISSINGUSDT" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="fewer than 2 symbols loaded"):
        data.build_panel(["BTCUSDT", "MISSINGUSDT"], extra_fields=())


def test_batch_forwards_universe_without_symbols_file(universe_file, monkeypatch):
    import mine_batch
    calls = []
    monkeypatch.setattr(sys, "argv", ["mine_batch.py", "--universe-file", str(universe_file), "--runs", "1", "--n-jobs", "1"])
    monkeypatch.setattr(mine_batch.subprocess, "run", lambda command: calls.append(command) or SimpleNamespace(returncode=0))
    mine_batch.main()
    # one mining run, then the component pool on the same universe
    assert [c[2] for c in calls] == ["miner.py", "component_pool.py"]
    for call in calls:
        assert call[call.index("--universe-file") + 1] == str(universe_file)
        assert "--symbols-file" not in call


@pytest.mark.parametrize("entry", ["miner", "run_pipeline"])
def test_real_entrypoints_load_universe_only(universe_file, monkeypatch, tmp_path, entry):
    import miner
    captured = {}
    def build(symbols, *args, **kwargs):
        captured.update(symbols=symbols, **kwargs)
        return data.apply_universe(data.derive_fields(raw_panel()), data.read_universe(kwargs["universe_file"]))
    monkeypatch.setattr(data, "build_panel", build)
    if entry == "run_pipeline":
        monkeypatch.setattr(sys, "argv", ["run_pipeline.py", "--expr", "close", "--universe-file", str(universe_file)])
        monkeypatch.setattr(rp, "verify", lambda *a, **kw: {"verdict": False})
        rp.main()
    else:
        monkeypatch.setattr(miner, "Miner", lambda *a, **kw: SimpleNamespace(run=lambda **kw: [], evaluated=0))
        miner._run_real(SimpleNamespace(config="config.yaml", timeframe="1h", symbols_file="", universe_file=str(universe_file), data_dir="unused", no_refresh=True, seed=1, top_k=1, runs_dir=str(tmp_path), no_verify=True))
    assert captured["symbols"] == ["BTCUSDT", "1000PEPEUSDT"]
    assert captured["universe_file"] == str(universe_file)
