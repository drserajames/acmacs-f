"""The cross-round view (af.report.compare.aggregate), on synthetic comparisons."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from af.report.compare import aggregate, provenance, run
from af.report.compare.aggregate import (
    ABSENT,
    EXCUSED,
    AggregateError,
    Count,
    cell_state,
)
from af.report.compare.run import MAP_CHECKS, STAT_CHECKS, TREE_CHECKS

NAN = float("nan")


def _check(name: str, value: float, ok: Any, limit: float | None = 1.0) -> dict[str, Any]:
    return {"check": name, "value": value, "limit": limit, "ok": ok}


def _map_row(slot: str, status: str, **oks: Any) -> dict[str, Any]:
    """A map row with every map check passing, except those named in ``oks`` (name with spaces
    as underscores -> (value, ok))."""
    checks = []
    for name in MAP_CHECKS:
        value, ok = oks.get(name.replace(" ", "_"), (0.5, True))
        checks.append(_check(name, value, ok))
    return {"slot": slot, "status": status, "checks": checks}


def _round(tmp_path: Path, label: str, rows: list[dict[str, Any]], round_: str = "R") -> Path:
    """A round dir as run.main leaves it: COMPARISON.json + a provenance sidecar made by
    aggregate.provenance from synthetic record, reference and limits files. The limits sit in
    round ``round_``'s own tree, as read_round requires of the label it is read under."""
    base = tmp_path / label
    out, ref = base / "comparison", base / "reference" / "i7"
    out.mkdir(parents=True)
    ref.mkdir(parents=True)
    (ref / "map.x.i7.json").write_text("{}")
    (ref.parent / "SHA256SUMS").write_text("0 i7/map.x.i7.json\n")
    record = {
        "report": f"report-{label}",
        "built": "2026-01-01T00:00:00+00:00",
        "af": {"commit": "a" * 40, "dirty": False, "release": {"commit": "a" * 40}},
    }
    record_path = base / "report.build.json"
    record_path.write_text(json.dumps(record))
    limits = base / "rounds" / round_ / "limits.toml"
    limits.parent.mkdir(parents=True)
    limits.write_text('[adoption]\nstatus = "provisional"\n')
    (out / aggregate.COMPARISON_FILE).write_text(json.dumps(rows))
    prov = provenance.provenance(
        out / aggregate.COMPARISON_FILE, record_path, record, ref, limits, "provisional",
        "identity", {"version": "0", "commit": "b" * 40, "dirty": False, "release": None},
    )  # fmt: skip
    provenance.write_provenance(out, prov)
    return out


def _run_check_lists() -> dict[str, tuple[str, ...]]:
    """Every module-level ``*_CHECKS`` tuple of names in run.py, found, not listed: a seat that
    adds a check list or a check fails this test on its own branch, not at the merge."""
    return {
        name: value
        for name, value in vars(run).items()
        if name.endswith("_CHECKS")
        and isinstance(value, tuple)
        and all(isinstance(v, str) for v in value)
    }


def test_every_run_check_has_a_unit_and_a_tier() -> None:
    lists = _run_check_lists()
    assert {"MAP_CHECKS", "TREE_CHECKS", "GEO_CHECKS", "STAT_CHECKS"} <= set(lists)
    missing = sorted({c for checks in lists.values() for c in checks} - set(aggregate.CHECK_META))
    assert not missing, f"give these a unit and tier in aggregate.CHECK_META: {missing}"
    for unit, tier in aggregate.CHECK_META.values():
        assert unit and tier in ("T1", "T2", "T3")


def test_every_figure_kind_in_run_is_known_for_slots_without_checks() -> None:
    kinds = {n.removesuffix("_CHECKS").lower() for n in _run_check_lists()} - {"displacement"}
    assert kinds <= set(aggregate.KIND_CHECKS), kinds - set(aggregate.KIND_CHECKS)


@pytest.mark.parametrize(
    ("value", "ok", "state"),
    [
        (0.1, True, "pass"),
        (2.0, "expected", "expected"),
        (2.0, False, "failing"),
        (NAN, False, "failing"),  # a gated check that could not be made fails (tree topology)
        (0.1, "stale", "failing"),  # a known difference that changed is a failure
        (0.1, None, "UNMEASURED"),  # no limit
        (NAN, True, "UNMEASURED"),  # no value is never a pass, whatever ok says
        (None, True, "UNMEASURED"),
    ],
)
def test_cell_state(value: Any, ok: Any, state: str) -> None:
    assert cell_state(_check("p95 displacement", value, ok)) == state


def test_unknown_ok_value_is_refused() -> None:
    with pytest.raises(AggregateError, match="unknown ok"):
        cell_state(_check("p95 displacement", 0.1, "maybe"))


def test_counts_refuse_to_add_across_units() -> None:
    assert Count(2, "figures") + Count(3, "figures") == Count(5, "figures")
    with pytest.raises(AggregateError, match="refusing to add"):
        Count(2, "figures") + Count(3, "check results")


def test_two_rounds_side_by_side_with_a_slot_in_one_only(tmp_path: Path) -> None:
    feb = _round(tmp_path, "feb", [_map_row("map/alpha/all", "ok")], "FEB")
    sep = _round(tmp_path, "sep", [
        _map_row("map/alpha/all", "FAIL", p95_displacement=(0.9, False)),
        _map_row("map/beta/all", "ok (expected differences)", sera_jaccard=(0.5, "expected")),
    ], "SEP")  # fmt: skip
    view = aggregate.aggregate([aggregate.read_round("FEB", feb), aggregate.read_round("SEP", sep)])
    cells = {(c["slot"], c["check"]): c for c in view["cells"]}
    p95 = cells[("map/alpha/all", "p95 displacement")]
    assert p95["unit"] == aggregate.ANTIGENIC and p95["tier"] == "T2"
    assert p95["rounds"]["FEB"]["state"] == "pass"
    assert p95["rounds"]["SEP"]["state"] == "failing"
    sera = cells[("map/beta/all", "sera jaccard")]
    assert sera["rounds"]["FEB"] == {"state": ABSENT}
    assert sera["rounds"]["SEP"]["state"] == "expected" and sera["rounds"]["SEP"]["tier"] == "T3"
    assert view["slots_not_in_every_round"] == {"FEB": [], "SEP": ["map/beta/all"]}
    sep_totals = view["rounds"][1]
    assert sep_totals["figures"]["FAIL"] == {"n": 1, "unit": "figure comparisons"}
    assert sep_totals["checks"]["failing"] == {"n": 1, "unit": "check results"}
    assert sep_totals["checks"]["expected"] == {"n": 1, "unit": "check results"}
    # every round's column names what its numbers came from
    prov = sep_totals["runs"][0]["provenance"]
    assert prov["build"]["report"] == "report-sep"
    assert prov["reference"]["sha256sums_sha256"]
    assert prov["limits"]["adoption_status"] == "provisional"
    md = aggregate.markdown(view)
    assert "| map/beta/all | - | sera jaccard |" in md and "absent" in md


def test_a_slot_without_checks_is_unmeasured_on_every_check_of_its_kind(tmp_path: Path) -> None:
    out = _round(tmp_path, "r", [{"slot": "tree/gamma", "status": "no reference"}])
    view = aggregate.aggregate([aggregate.read_round("R", out)])
    states = {c["check"]: c["rounds"]["R"] for c in view["cells"]}
    assert set(states) == set(TREE_CHECKS)
    assert all(s["state"] == "UNMEASURED" and s["note"] == "no reference" for s in states.values())
    assert view["rounds"][0]["checks"]["pass"]["n"] == 0


def test_a_stale_excuse_fails_its_figure_in_the_view(tmp_path: Path) -> None:
    row = _map_row("map/delta/all", "FAIL")
    row["excused"] = [{"points": 4, "one_sided": 1, "stale": 3, "note": "STALE: 3 of 4"}]
    view = aggregate.aggregate([aggregate.read_round("R", _round(tmp_path, "r", [row]))])
    cell = next(c for c in view["cells"] if c["check"] == EXCUSED)["rounds"]["R"]
    assert cell["state"] == "failing" and cell["value"] == 3 and cell["tier"] == "T3"


def test_a_fail_with_nothing_failing_is_refused(tmp_path: Path) -> None:
    out = _round(tmp_path, "r", [_map_row("map/delta/all", "FAIL")])
    with pytest.raises(AggregateError, match="no check or excuse explains it"):
        aggregate.aggregate([aggregate.read_round("R", out)])


def test_a_record_written_before_a_check_was_renamed_still_aggregates(tmp_path: Path) -> None:
    """A check's name is stored in every COMPARISON.json. "max displacement (not gated)" became
    "max displacement" when a round could gate it (Q398 a), and records from before that are read
    under the new name -- in ONE row with the new records, not a second half-empty one."""
    old = _map_row("map/alpha/all", "ok")
    for check in old["checks"]:
        if check["check"] == "max displacement":
            check["check"] = "max displacement (not gated)"
            check["limit"] = None  # as it was written: reported, nothing gated
    before = _round(tmp_path, "before", [old], round_="BEFORE")
    after = _round(tmp_path, "after", [_map_row("map/alpha/all", "ok")], round_="AFTER")
    view = aggregate.aggregate(
        [aggregate.read_round("BEFORE", before), aggregate.read_round("AFTER", after)]
    )
    cells = {(c["slot"], c["check"]): c for c in view["cells"]}
    assert ("map/alpha/all", "max displacement (not gated)") not in cells  # not a second row
    cell = cells[("map/alpha/all", "max displacement")]
    assert cell["unit"] == aggregate.ANTIGENIC and cell["tier"] == "T2"
    # both rounds in the one row, and each keeps its own gating state
    assert cell["rounds"]["BEFORE"]["limit"] is None
    assert cell["rounds"]["AFTER"]["limit"] == 1.0
    assert aggregate.check_name("max displacement (not gated)") == "max displacement"
    assert aggregate.check_name("sera jaccard") == "sera jaccard"  # anything else is itself


def test_an_unknown_check_or_slot_kind_is_refused(tmp_path: Path) -> None:
    row = _map_row("map/alpha/all", "ok")
    row["checks"].append(_check("new measure", 0.1, True))
    with pytest.raises(AggregateError, match="unknown check 'new measure'"):
        aggregate.aggregate([aggregate.read_round("R", _round(tmp_path, "a", [row]))])
    other = {"slot": "chart/epsilon", "status": "placeholder"}
    with pytest.raises(AggregateError, match="unknown kind"):
        aggregate.aggregate([aggregate.read_round("R", _round(tmp_path, "b", [other]))])


def test_a_missing_or_stale_sidecar_is_refused(tmp_path: Path) -> None:
    out = _round(tmp_path, "r", [_map_row("map/alpha/all", "ok")])
    (out / aggregate.COMPARISON_FILE).write_text(json.dumps([]))  # rerun without a new sidecar
    with pytest.raises(AggregateError, match="stale or swapped sidecar"):
        aggregate.read_round("R", out)
    (out / provenance.PROVENANCE_FILE).unlink()
    with pytest.raises(AggregateError, match="missing"):
        aggregate.read_round("R", out)


def _round_with_ref(
    tmp_path: Path, name: str, rows: list[dict[str, Any]], ref_text: str, round_: str = "R"
) -> Path:
    """As _round, but with reference content of our choosing, so two runs can share or differ."""
    out = _round(tmp_path, name, rows, round_)
    prov_path = out / provenance.PROVENANCE_FILE
    prov = json.loads(prov_path.read_text())
    ref = Path(prov["reference"]["path"])
    (ref / "map.x.i7.json").write_text(ref_text)
    prov["reference"]["tree_sha256"] = provenance.sha256_tree(ref)
    prov_path.write_text(json.dumps(prov))
    return out


def test_one_round_against_two_references_gives_two_rows_per_slot(tmp_path: Path) -> None:
    """Feb 2026: one round, two colourings, two reference dirs with the same slot names."""
    main = _round_with_ref(tmp_path, "a", [_map_row("map/alpha/all", "ok")], "colouring 1", "FEB")
    v1 = _round_with_ref(tmp_path, "b", [_map_row("map/alpha/all", "FAIL", clade_ARI=(0.5, False))],
                         "colouring 2", "FEB")  # fmt: skip
    tc = _round(tmp_path, "c", [_map_row("map/alpha/all", "ok")], "TC1")
    runs = [aggregate.read_round("FEB", main), aggregate.read_round("FEB", v1, "clades-v1"),
            aggregate.read_round("TC1", tc)]  # fmt: skip
    view = aggregate.aggregate(runs)
    assert [r["label"] for r in view["rounds"]] == ["FEB", "TC1"]  # two rounds, not three
    ari = {c["variant"]: c for c in view["cells"] if c["check"] == "clade ARI"}
    assert ari[""]["rounds"]["FEB"]["state"] == "pass"
    assert ari["clades-v1"]["rounds"]["FEB"]["state"] == "failing"
    assert ari["clades-v1"]["rounds"]["TC1"] == {"state": ABSENT}  # TC1 has no such run
    feb = view["rounds"][0]
    assert [r["variant"] for r in feb["runs"]] == ["", "clades-v1"]
    assert feb["figures"] == {"ok": {"n": 1, "unit": "figure comparisons"},
                              "FAIL": {"n": 1, "unit": "figure comparisons"}}  # fmt: skip
    assert view["slots_not_in_every_round"]["FEB"] == ["map/alpha/all [clades-v1]"]


def test_two_runs_of_a_round_against_one_reference_are_refused(tmp_path: Path) -> None:
    a = _round_with_ref(tmp_path, "a", [_map_row("map/alpha/all", "ok")], "same")
    b = _round_with_ref(tmp_path, "b", [_map_row("map/alpha/all", "ok")], "same")
    with pytest.raises(AggregateError, match="two runs against one reference.*never be merged"):
        aggregate.aggregate([aggregate.read_round("R", a), aggregate.read_round("R", b, "v")])


def test_a_repeated_round_and_variant_is_refused(tmp_path: Path) -> None:
    rnd = aggregate.read_round("R", _round(tmp_path, "r", [_map_row("map/alpha/all", "ok")]))
    with pytest.raises(AggregateError, match="variant repeated"):
        aggregate.aggregate([rnd, rnd])


def test_a_slot_twice_in_one_comparison_names_the_never_merge_rule(tmp_path: Path) -> None:
    row = _map_row("map/alpha/all", "ok")
    out = _round(tmp_path, "r", [row, row])
    with pytest.raises(AggregateError, match="twice in COMPARISON.json.*never be merged"):
        aggregate.aggregate([aggregate.read_round("R", out)])


def test_parse_round_takes_an_optional_variant() -> None:
    assert aggregate.parse_round("FEB=/x") == ("FEB", "", Path("/x"))
    assert aggregate.parse_round("FEB:clades-v1=/x") == ("FEB", "clades-v1", Path("/x"))


def test_main_writes_both_files_and_returns_2_on_refusal(tmp_path: Path) -> None:
    out = _round(tmp_path, "r", [_map_row("map/alpha/all", "ok")])
    dest = tmp_path / "view"
    assert aggregate.main(["--round", f"R={out}", "--out", str(dest)]) == 0
    assert json.loads((dest / "CROSS-ROUND.json").read_text())["rounds"][0]["label"] == "R"
    assert (dest / "CROSS-ROUND.md").read_text().startswith("# Cross-round comparison")
    assert aggregate.main(["--round", f"R={out}", "--round", f"R={out}", "--out", str(dest)]) == 2
    assert aggregate.main(["--round", f"R={out}", "--round", f"R:v={out}", "--out", str(dest)]) == 2


def test_stat_rows_and_any_kind_checks_list_are_read(tmp_path: Path) -> None:
    stat = {"slot": "stat/zeta", "status": "ok",
            "stat_checks": [_check(n, 0.01, True) for n in STAT_CHECKS]}  # fmt: skip
    view = aggregate.aggregate([aggregate.read_round("R", _round(tmp_path, "a", [stat]))])
    assert {c["check"] for c in view["cells"]} == set(STAT_CHECKS)
    later = {"slot": "table/eta", "status": "ok", "table_checks": [_check("cells blue", 1.0, True)]}
    with pytest.raises(AggregateError, match="unknown check 'cells blue'"):
        aggregate.aggregate([aggregate.read_round("R", _round(tmp_path, "b", [later]))])


def test_an_untested_topology_gate_stays_a_failure(tmp_path: Path) -> None:
    checks = [_check(n, 0.9, True) for n in TREE_CHECKS]
    gate = next(c for c in checks if c["check"] == "large split transfer min")
    gate.update(value=NAN, ok=False, not_tested="trees not found")
    row = {"slot": "tree/theta", "status": "FAIL", "tree_checks": checks}
    view = aggregate.aggregate([aggregate.read_round("R", _round(tmp_path, "r", [row]))])
    cell = next(c for c in view["cells"] if c["check"] == "large split transfer min")["rounds"]["R"]
    assert (
        cell["state"] == "failing" and cell["value"] is None and cell["note"] == "trees not found"
    )


def test_a_run_against_another_rounds_limits_is_refused(tmp_path: Path) -> None:
    """FIDELITY-PLAN 6.1 item 7: approving one round's rows must not change what another accepts,
    so a run compared against FEB's limits file cannot be read as TC1's verdict."""
    out = _round(tmp_path, "r", [_map_row("map/alpha/all", "ok")], "FEB")
    assert aggregate.read_round("FEB", out).label == "FEB"
    with pytest.raises(AggregateError, match="not in this round's own tree.*'TC1'"):
        aggregate.read_round("TC1", out)
    # the label must be a directory of the path, not merely a substring of it or the file name
    prov_path = out / provenance.PROVENANCE_FILE
    prov = json.loads(prov_path.read_text())
    for path in ("/x/FEB-old/limits.toml", "/x/y/FEB", ""):
        prov["limits"]["path"] = path
        prov_path.write_text(json.dumps(prov))
        with pytest.raises(AggregateError, match="own tree"):
            aggregate.read_round("FEB", out)


def test_provenance_records_resolved_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A relative limits path would not say whose round it is: the sidecar resolves it."""
    out = _round(tmp_path, "r", [_map_row("map/alpha/all", "ok")], "FEB")
    prov = json.loads((out / provenance.PROVENANCE_FILE).read_text())
    monkeypatch.chdir(tmp_path / "r")
    again = provenance.provenance(
        out / aggregate.COMPARISON_FILE, Path("report.build.json"),
        {"report": "x"}, Path("reference/i7"), Path("rounds/FEB/limits.toml"), "provisional",
        "identity", {},
    )  # fmt: skip
    assert (
        again["limits"]["path"]
        == prov["limits"]["path"]
        == str((tmp_path / "r" / "rounds" / "FEB" / "limits.toml").resolve())
    )
    assert Path(again["reference"]["path"]).is_absolute()
    assert Path(again["build"]["record"]).is_absolute()
