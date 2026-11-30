"""Unit tests for the monthly scene-sampling rule of summarize_farm_history (no network)."""

from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np

from agent.schemas import HistoryResult, ToolError
from tools import tools


def _item(item_id, y, m, d, cloud):
    return SimpleNamespace(id=item_id, datetime=datetime(y, m, d, 8, 0, tzinfo=timezone.utc),
                           properties={"eo:cloud_cover": cloud})


def test_one_scene_per_month_lowest_cloud_first():
    items = [_item("a", 2022, 1, 3, 20.0), _item("b", 2022, 1, 13, 5.0),
             _item("c", 2022, 2, 2, 30.0), _item("d", 2022, 2, 12, 1.0)]
    sel, skipped, reads = tools.select_monthly_scenes(items, lambda it: 0.95)
    assert [it.id for it, _ in sel] == ["b", "d"]
    assert skipped == [] and reads == 2


def test_falls_through_to_next_candidate_below_threshold():
    items = [_item("a", 2022, 1, 3, 1.0), _item("b", 2022, 1, 13, 2.0)]
    vf = {"a": 0.5, "b": 0.9}
    sel, skipped, reads = tools.select_monthly_scenes(items, lambda it: vf[it.id])
    assert [it.id for it, _ in sel] == ["b"] and reads == 2 and skipped == []


def test_month_without_clear_scene_is_skipped():
    items = [_item("a", 2022, 1, 3, 1.0), _item("b", 2022, 2, 3, 1.0)]
    sel, skipped, _ = tools.select_monthly_scenes(
        items, lambda it: 0.79 if it.id == "a" else 0.8)
    assert [it.id for it, _ in sel] == ["b"]
    assert skipped == ["2022-01"]


def test_read_failure_counts_as_candidate_not_crash():
    items = [_item("a", 2022, 1, 3, 1.0), _item("b", 2022, 1, 4, 2.0)]
    sel, _, _ = tools.select_monthly_scenes(
        items, lambda it: None if it.id == "a" else 0.85)
    assert [it.id for it, _ in sel] == ["b"]


def test_cost_is_bounded_by_candidates_per_month():
    items = [_item(f"s{i}", 2022, 1, 1 + i, float(i)) for i in range(20)]
    sel, skipped, reads = tools.select_monthly_scenes(items, lambda it: 0.1, max_candidates=3)
    assert sel == [] and skipped == ["2022-01"] and reads == 3


def test_missing_cloud_property_sorts_last_and_ties_by_date():
    no_cc = SimpleNamespace(id="x", datetime=datetime(2022, 3, 1, tzinfo=timezone.utc), properties={})
    items = [no_cc, _item("early", 2022, 3, 5, 10.0), _item("late", 2022, 3, 20, 10.0)]
    sel, _, _ = tools.select_monthly_scenes(items, lambda it: 1.0)
    assert sel[0][0].id == "early"


def test_output_sorted_by_date_and_years_separate():
    items = [_item("b", 2023, 1, 3, 1.0), _item("a", 2022, 1, 3, 1.0)]
    sel, _, _ = tools.select_monthly_scenes(items, lambda it: 1.0)
    assert [it.id for it, _ in sel] == ["a", "b"]


def test_summarize_reads_bands_only_for_selected_scenes(monkeypatch):
    items = [_item("a", 2022, 1, 3, 1.0), _item("b", 2022, 1, 4, 2.0),
             _item("c", 2022, 2, 3, 1.0)]
    monkeypatch.setattr(tools.stac_data, "search_items", lambda *a, **k: items)
    monkeypatch.setattr(tools.stac_data, "read_scl_window",
                        lambda it, *a, **k: np.full((10, 10), 4 if it.id != "a" else 9))
    loaded = []

    def fake_load(it, lon, lat, w):
        loaded.append(it.id)
        red = np.full((20, 20), 1000.0)
        nir = np.full((20, 20), 3000.0 if it.id == "b" else 4000.0)
        return red, nir, np.ones((20, 20), bool), None, None, False

    monkeypatch.setattr(tools, "_load_bands", fake_load)
    res = tools.summarize_farm_history(38.25, 30.0, "2022-01-01", "2022-02-28")
    assert isinstance(res, HistoryResult)
    assert loaded == ["b", "c"]
    assert [p.item_id for p in res.series] == ["b", "c"]
    assert "one scene per calendar month" in res.notes


def test_summarize_all_months_skipped_is_all_cloudy(monkeypatch):
    monkeypatch.setattr(tools.stac_data, "search_items",
                        lambda *a, **k: [_item("a", 2022, 1, 3, 1.0)])
    monkeypatch.setattr(tools.stac_data, "read_scl_window",
                        lambda it, *a, **k: np.full((10, 10), 9))
    res = tools.summarize_farm_history(38.25, 30.0, "2022-01-01", "2022-01-31")
    assert isinstance(res, ToolError) and res.code == "ALL_CLOUDY"
