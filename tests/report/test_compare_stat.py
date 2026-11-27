"""The stat comparison: af's stat.json against a shipped round's legacy stat, synthetic only."""

from __future__ import annotations

import datetime as dt
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path
from typing import Any

import pytest

from af.geo.records import Month
from af.report.compare import stat
from af.report.compare.reference_stat import convert
from af.report.compare.reference_stat import main as reference_main
from af.report.compare.run import (
    Limits,
    compare_report,
    compare_stat,
    markdown,
    stat_checks,
    stat_status,
)
from af.stat.counts import StatCounts
from af.stat.output import stat_document
from af.util.config import ConfigError, parse_config

FIRST, LAST = Month(2030, 3), Month(2030, 5)

# (subtype, lab, period, region) -> antigens; periods "YYYY-MM", or "YYYY-99" for year only
Items = dict[tuple[str, str, str, str], int]


def _af_doc(items: Items, first: Month = FIRST, last: Month = LAST) -> dict[str, Any]:
    """af's own document (af.stat.output), with af's roll-ups: lab, period and region "all"."""
    antigens: Counter[tuple[str, str, str, str]] = Counter()
    for (subtype, lab, period, region), n in items.items():
        year = period[:4]
        for s, lb, p, r in product((subtype, "all"), (lab, "all"), (period, year, "all"),
                                   (region, "all")):  # fmt: skip
            antigens[(s, lb, p, r)] += n
    return stat_document(StatCounts(antigens=antigens), first, last)


def _legacy(items: Items, sera: int = 0) -> dict[str, Any]:
    """A legacy hidb5-stat document: nested, periods YYYYMM / YYYY99, upper-case regions."""
    doc: dict[str, Any] = {"antigens": {}, "sera": {}, "sera_unique": {}, "date": "2030-06-01"}
    for (subtype, lab, period, region), n in items.items():
        compact = period.replace("-", "")
        for s, lb, p, r in product((subtype, "all"), (lab, "all"), (compact, period[:4], "all"),
                                   (region, "all")):  # fmt: skip
            cell = doc["antigens"].setdefault(s, {}).setdefault(lb, {}).setdefault(p, {})
            cell[r] = cell.get(r, 0) + n
    if sera:
        doc["sera"] = {"all": {"all": {"all": {"all": sera}}}}
    return doc


def _ref_doc(items: Items, sera: int = 0) -> dict[str, Any]:
    return convert(_legacy(items, sera), FIRST, LAST, "shipped.json.xz", "0" * 64)


def _limits(**stat_limits: Any) -> Limits:
    adoption = {"status": "final", "adopted_by": "a reviewer", "adopted": dt.date(2030, 6, 1)}
    return parse_config({"adoption": adoption, "stat": stat_limits}, Limits, base_dir=Path())


GATED = {"lab_month_frac_diff_max": 0.01, "month_frac_diff_max": 0.01, "total_rel_diff_max": 0.01}

ITEMS: Items = {
    ("A(H1N1)", "LAB-A", "2030-03", "NORTH"): 4,
    ("A(H1N1)", "LAB-B", "2030-04", "SOUTH"): 2,
    ("B/VICTORIA", "LAB-A", "2030-05", "NORTH"): 3,
}


def _by_check(rows: list[dict[str, Any]], slot: str) -> dict[str, dict[str, Any]]:
    row = next(r for r in rows if r["slot"] == slot)
    return {c["check"]: c for c in row["stat_checks"]}


def test_names_and_periods_are_parsed_not_sorted() -> None:
    assert stat.norm("B/VICTORIA") == stat.norm("BVICTORIA") == "BVICTORIA"
    assert stat.norm("Lab-a") == stat.norm("LAB A") == "LABA"
    assert stat.parse_period("2030-04") == stat.parse_period("203004")
    assert stat.parse_period("203099").is_year_only
    assert not stat.parse_period("2030").is_month
    with pytest.raises(stat.StatCompareError):
        stat.parse_period("2030-13")


def test_reference_keeps_legacy_names_and_refuses_a_month_outside_the_window() -> None:
    ref = _ref_doc(ITEMS)
    assert ref["format"] == stat.REFERENCE_FORMAT
    assert {"subtype": "B/VICTORIA", "lab": "LAB-A", "period": "203005"}.items() <= next(
        c for c in ref["cells"] if c["period"] == "203005" and c["region"] == "NORTH"
        and c["subtype"] == "B/VICTORIA" and c["lab"] == "LAB-A"
    ).items()  # fmt: skip
    with pytest.raises(stat.StatCompareError, match="outside the window"):
        convert(_legacy({("A(H1N1)", "LAB-A", "2030-06", "NORTH"): 1}), FIRST, LAST, "s", "0")
    with pytest.raises(stat.StatCompareError, match="not a legacy stat file"):
        convert({"antigens": {}}, FIRST, LAST, "s", "0")


def test_reference_tool_writes_once(tmp_path: Path) -> None:
    shipped = tmp_path / "stat.json"
    shipped.write_text(json.dumps(_legacy(ITEMS)))
    out = tmp_path / "ref.json"
    args = [str(shipped), str(out), "--first", "2030-03", "--last", "2030-05"]
    assert reference_main(args) == 0
    assert json.loads(out.read_text())["window"] == {"first": "2030-03", "last": "2030-05"}
    assert reference_main(args) == 1  # never overwrites a reference


def test_identical_counts_pass_and_regions_and_sera_read_unmeasured() -> None:
    rows = compare_stat(_af_doc(ITEMS), _ref_doc(ITEMS, sera=5), _limits(**GATED))
    assert {r["slot"] for r in rows} == {"stat/A(H1N1)", "stat/BVICTORIA", "stat/ALL"}
    assert all(r["status"] == "ok" for r in rows)
    checks = _by_check(rows, "stat/ALL")
    assert checks["antigens by lab and month, frac diff"]["value"] == 0.0
    for name in ("antigens by region, frac diff", "sera"):
        assert checks[name]["ok"] is None and checks[name]["unmeasured"]  # never a pass, never 0
    detail = next(r for r in rows if r["slot"] == "stat/ALL")["detail"]
    assert detail["sera"]["ref"] == {"sera": 5}  # shown beside, not compared


def test_lab_attribution_differs_while_the_months_agree() -> None:
    moved = dict(ITEMS)
    moved[("A(H1N1)", "LAB-B", "2030-03", "NORTH")] = moved.pop(
        ("A(H1N1)", "LAB-A", "2030-03", "NORTH")
    )
    checks = _by_check(
        compare_stat(_af_doc(moved), _ref_doc(ITEMS), _limits(**GATED)), "stat/A(H1N1)"
    )
    assert checks["antigens by month, frac diff"]["ok"] is True
    assert checks["antigens by lab and month, frac diff"]["ok"] is False
    assert checks["antigens window total, rel diff"]["value"] == 0.0


def test_year_only_antigens_are_shown_and_kept_out_of_the_totals() -> None:
    ref_items = {**ITEMS, ("A(H1N1)", "LAB-A", "2030-99", "NORTH"): 7}
    rows = compare_stat(_af_doc(ITEMS), _ref_doc(ref_items), _limits(**GATED))
    row = next(r for r in rows if r["slot"] == "stat/A(H1N1)")
    assert row["status"] == "ok"  # the legacy year and "all" cells hold the 7; the months do not
    assert row["detail"]["year_only_ref"] == 7
    assert row["detail"]["total"] == {"ref": 6, "new": 6, "rel_diff": 0.0}
    text = markdown({"report": "r", "built": "b"}, rows, "l", "loose", _limits().adoption)
    assert "7 reference antigens dated by year only (YYYY99): UNMEASURED" in text


def test_regions_are_measured_only_through_a_whole_declared_map() -> None:
    af_items = {(s, lab, p, {"NORTH": "Upper", "SOUTH": "Lower"}[r]): n
                for (s, lab, p, r), n in ITEMS.items()}  # fmt: skip
    af_doc, ref_doc = _af_doc(af_items), _ref_doc(ITEMS)

    def region_check(regions: dict[str, list[str]]) -> dict[str, Any]:
        limits = _limits(**GATED, region_frac_diff_max=0.01, regions=regions)
        return _by_check(compare_stat(af_doc, ref_doc, limits), "stat/ALL")[
            "antigens by region, frac diff"
        ]

    assert region_check({"Upper": ["NORTH"], "Lower": ["SOUTH"]})["ok"] is True
    partial = region_check({"Upper": ["NORTH"]})  # leaves SOUTH out: must not pass by omission
    assert partial["ok"] is None and "not in the region map" in partial["unmeasured"]
    twice = region_check({"Upper": ["NORTH", "SOUTH"], "Lower": ["SOUTH"]})
    assert twice["ok"] is None and "both" in twice["unmeasured"]
    merged = region_check({"Upper": ["NORTH", "SOUTH"], "Lower": []})
    assert merged["ok"] is False  # af splits what the map merges: a real difference


def test_a_different_window_fails() -> None:
    rows = compare_stat(_af_doc(ITEMS, last=Month(2030, 6)), _ref_doc(ITEMS), _limits(**GATED))
    assert all(r["status"] == "FAIL" for r in rows)
    assert all(_by_check(rows, r["slot"])["same window"]["ok"] is False for r in rows)


def test_a_subtype_on_one_side_is_a_difference_not_a_skip() -> None:
    extra = {**ITEMS, ("A(H3N2)", "LAB-A", "2030-04", "NORTH"): 1}
    rows = compare_stat(_af_doc(extra), _ref_doc(ITEMS), _limits(**GATED))
    checks = _by_check(rows, "stat/A(H3N2)")
    assert checks["antigens by lab and month, frac diff"]["value"] == 1.0
    assert checks["antigens window total, rel diff"]["unmeasured"]  # nothing to divide by


def test_status_is_never_ok_when_nothing_was_gated() -> None:
    rows = compare_stat(_af_doc(ITEMS), _ref_doc(ITEMS), _limits())
    assert {r["status"] for r in rows} == {"not gated"}
    empty = stat.compare(stat.Side(window=(FIRST, LAST)), stat.Side(window=(FIRST, LAST)))
    assert empty == {}  # no subtype at all: no row, rather than a row that passes
    res = stat.compare(stat.read_side(_ref_doc(ITEMS)), stat.read_side(_af_doc(ITEMS)))["ALL"]
    res["by_lab_month"]["frac_diff"] = res["by_month"]["frac_diff"] = math.nan
    res["total"]["rel_diff"] = math.nan
    assert stat_status(stat_checks(res, _limits(**GATED).stat)) == "unmeasured"


def test_runner_adds_stat_rows_and_takes_expectations_on_them(tmp_path: Path) -> None:
    moved = dict(ITEMS)
    moved[("A(H1N1)", "LAB-B", "2030-03", "NORTH")] = moved.pop(
        ("A(H1N1)", "LAB-A", "2030-03", "NORTH")
    )
    expected = [
        {"slot": slot, "check": "antigens by lab and month, frac diff",
         "reason": "lab of the earliest table", "approved_by": "a reviewer",
         "decided": dt.date(2030, 6, 1)}
        for slot in ("stat/A(H1N1)", "stat/ALL")  # a lab move shows in the all-subtype row too
    ]  # fmt: skip
    adoption = {"status": "final", "adopted_by": "a reviewer", "adopted": dt.date(2030, 6, 1)}
    limits = parse_config({"adoption": adoption, "stat": GATED, "expected": expected}, Limits,
                          base_dir=tmp_path)  # fmt: skip
    record = {"report": "r", "built": "b", "figures": []}
    rows, failed = compare_report(record, tmp_path, limits, "loose",
                                  stat=(_af_doc(moved), _ref_doc(ITEMS)))  # fmt: skip
    assert failed == 0
    assert (
        next(r for r in rows if r["slot"] == "stat/A(H1N1)")["status"]
        == "ok (expected differences)"
    )
    text = markdown(record, rows, "l", "loose", limits.adoption)
    assert "| stat/A(H1N1) | ok (expected differences) | 6 / 6 |" in text
    assert "UNMEASURED" in text
    with pytest.raises(ValueError, match="slots not in this report"):
        compare_report(record, tmp_path, limits, "loose")  # no stat given: the entry is orphaned


def test_stat_limits_parse_and_reject_a_wrong_type() -> None:
    limits = _limits(regions={"Upper": ["NORTH"]}, month_frac_diff_max=0.02)
    assert limits.stat.regions == {"Upper": ["NORTH"]} and limits.stat.month_frac_diff_max == 0.02
    with pytest.raises(ConfigError):
        _limits(regions={"Upper": "NORTH"})
