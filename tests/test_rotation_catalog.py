import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.rotation import catalog, cli
from forecast_log import stock_signals as ss


def test_active_matches_source_and_cannot_select_research(tmp_path, monkeypatch):
    current = json.loads(catalog.RUNTIME.read_text())
    assert current == catalog.runtime_config(current["policy"]["rot_policy_version"])
    assert set(current["groups"]) == set(ss.STOCK_REGISTRY)
    target = tmp_path / "rotation.json"
    monkeypatch.setattr(cli, "RUNTIME", target)
    cli.main(["activate", "half_trim_v1"])
    with pytest.raises(SystemExit):
        cli.main(["activate", "C3_soft_blk_trim50"])
    assert json.loads(target.read_text()) == catalog.runtime_config("half_trim_v1")
    cli.main(["activate", "A_baseline"])
    cli.main(["check"])
    assert not json.loads(target.read_text())["policy"]["rot_enabled"]


def test_weak_entry_and_hold_are_different_actions():
    entries = catalog.catalog()
    c3, c5, app = [entries[k][1] for k in ("C3_soft_blk_trim50", "C5_soft_half_t30_and", "half_trim_v1")]
    assert [v.entry_size(3, 0.2, 0) for v in (c3, c5, app)] == [0, 0.5, 0.5]
    assert [v.entry_size(3, 0.4, 0) for v in (c3, c5, app)] == [1, 1, 0.5]
    assert [v.trim_fraction for v in (c3, c5, app)] == [0.5, 0, 0.5]
    assert app.entry_size(2, 0.2, -0.2) == 1
    assert not app.weak_hold(3, 0.5)


def test_disabled_produces_neutral_series(monkeypatch):
    monkeypatch.setitem(ss.ADAPTIVE_EXIT_POLICY, "rot_enabled", False)
    series = {}
    out = ss.compute_sector_rotation("wangsu", {}, cutoff_iso="2026-12-24",
                                     align_dates=["2026-12-24"], series_out=series)
    assert series == {"rot_entry_block": [0], "rot_hold_weak": [0]}
    assert out["action_note_cn"] == "板块轮动已关闭"


def test_archives_match_original():
    raw = catalog.BASE.parents[1] / "artifacts/ml_champion/sector_rotation_verify.json"
    history = json.loads(raw.read_text())
    for name in catalog.catalog():
        folder = catalog.BASE / "strategies" / name
        assert (folder / "RESULT.md").is_file()
        if name in history["2020-2026"]:
            assert json.loads((folder / "result.json").read_text()) == {
                w: row[name] for w, row in history.items()
            }
