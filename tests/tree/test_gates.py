"""af.tree.gates: the populate gate, the trunk check and the copy check, on invented trees."""

import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from af.store import Store
from af.tree import gates

from ..store.test_store import publish

PIN = "0123456789abcdef0123456789abcdef01234567"
LIMITS = "subtype\tmax_topmost_conflict_leaves\treason\tevidence\nA(H3N2)\t100\tinvented\tnone\n"


def review(*in_label: int) -> dict[str, Any]:
    topmost = [
        {"node": f"n{i}", "label": "P.1", "other": "P.2", "leaves": n + 5, "leaves_in_label": n}
        for i, n in enumerate(in_label)
    ]
    return {"topmost": topmost, "counts": {"topmost": len(topmost), "recovered_nodes": 0}}


def meta(**change: Any) -> dict[str, Any]:
    counts = {
        "clock_direction": {"slope_ml_per_year": 0.002, "correlation": 0.9},
        "placement": {"correlation": 0.9, "limit": {"minimum": 0.85}},
        "leaves_without_clade": 1,
        "clade_review": review(3, 40),
    }
    counts.update(change.pop("counts", {}))
    return {
        "subtype": "h3",
        "purpose": "weekly",
        "leaves": 8,
        "internal_nodes": 7,
        "embargoed_leaves": 0,
        "excluded_before_build": 2,
        "clade_set_version": f"nomenclature@{PIN}",
        "asr": {"version": "asr/1"},
        "counts": counts,
    } | change


@pytest.fixture
def area(tmp_path: Path) -> dict[str, Path]:
    i6 = tmp_path / "i6"
    i6.mkdir()
    export = tmp_path / "export.json"
    export.write_text(json.dumps({"sequences": {"dataset": "h3", "version": "v1"}, "leaves": 10}))
    limits = tmp_path / "conflicts.tsv"
    limits.write_text(LIMITS)
    return {"i6": i6, "export": export, "limits": limits}


def populate(area: dict[str, Path], **change: Any) -> gates.Report:
    (area["i6"] / "tree.json").write_text(json.dumps(meta(**change)))
    return gates.gate_populate(area["i6"], area["export"], area["limits"], PIN, placement=0.85)


def test_a_good_populate_passes(area) -> None:
    report = populate(area)
    assert report.passed and report.verdict == "GATE PASS"
    assert "  PASS     leaves + dropped pre-build = 8 + 2  (want = the export's 10)" in report.lines


@pytest.mark.parametrize(
    ("change", "failed"),
    [
        ({"leaves": 7}, "leaves + dropped pre-build = 7 + 2"),
        ({"clade_set_version": "nomenclature@ffff"}, "clade pin"),
        ({"counts": {"clock_direction": {"slope_ml_per_year": -0.001}}}, "clock slope/yr"),
        ({"counts": {"placement": {"correlation": 0.8}}}, "placement correlation = 0.8"),
        ({"counts": {"placement": {}}}, "placement correlation: not recorded"),
        ({"counts": {"clade_review": review(3, 100)}}, "sibling conflicts: refused"),
        ({"counts": {"clade_review": None}}, "review written by the current engine"),
        ({"subtype": "h99"}, "sibling conflicts: unknown subtype 'h99'"),
    ],
)
def test_each_populate_check_can_stop_a_publish(area, change, failed) -> None:
    report = populate(area, **change)
    assert not report.passed and report.verdict.startswith("GATE FAIL")
    assert any(f.startswith(failed) for f in report.failed), report.failed


def test_the_conflict_limit_is_on_leaves_in_label(area) -> None:
    """A recovered node: many leaves under it, few still in its label, so under the limit."""
    big = review(3)
    big["topmost"][0]["leaves"] = 3000
    assert populate(area, counts={"clade_review": big}).passed


Row = tuple[str, str | None, bool, str, str]


def nodes(path: Path, rows: list[Row]) -> None:
    """(id, parent, is_leaf, clade, aa); n_leaves counted from the rows."""
    under: dict[str, int] = {}
    parents = {r[0]: r[1] for r in rows}
    for node, _, leaf, _, _ in rows:
        if leaf:
            up = parents[node]
            while up is not None:
                under[up] = under.get(up, 0) + 1
                up = parents[up]
    table = pa.table(
        {
            "node_id": [r[0] for r in rows],
            "parent_id": [r[1] for r in rows],
            "is_leaf": [r[2] for r in rows],
            "n_leaves": [1 if r[2] else under.get(r[0], 0) for r in rows],
            "clade": [r[3] for r in rows],
            "aa": [r[4] for r in rows],
            "aa_subs": ["" for _ in rows],
        }
    )
    path.mkdir(exist_ok=True)
    pq.write_table(table, path / "nodes.parquet")


def nested_tree(
    child_parent: str = "p", odd: int = 0
) -> list[tuple[str, str | None, bool, str, str]]:
    """root(P) -> p(P) -> c(P.1) -> 4 P.1 leaves, ``odd`` of them without the state K at 2."""
    rows = [("root", None, False, "P", "AA"), ("p", "root", False, "P", "AA")]
    rows.append(("c", child_parent, False, "P.1", "AK"))
    rows += [(f"l{i}", "c", True, "P.1", "AA" if i < odd else "AK") for i in range(4)]
    rows.append(("lp", "p", True, "P", "AA"))
    return rows


def test_the_trunk_check_passes_a_nested_clade_that_carries_its_state(tmp_path) -> None:
    nodes(tmp_path / "t", nested_tree(odd=1))
    report = gates.trunk_check(tmp_path / "t", "P", "P.1", [(2, "K")], limit=1)
    assert report.passed and report.verdict == "TRUNK PASS"


def test_the_trunk_check_refuses_a_block_that_contradicts_the_state(tmp_path) -> None:
    nodes(tmp_path / "t", nested_tree(odd=3))
    report = gates.trunk_check(tmp_path / "t", "P", "P.1", [(2, "K")], limit=1)
    assert not report.passed and "3 P.1 leaves contradict" in report.failed[0]


def test_the_trunk_check_refuses_a_founder_on_a_sister_branch(tmp_path) -> None:
    rows = [("root", None, False, "Q", "AA"), ("p", "root", False, "P", "AA")]
    rows += [("c", "root", False, "P.1", "AK"), ("l0", "c", True, "P.1", "AK")]
    rows += [("lp", "p", True, "P", "AA")]
    nodes(tmp_path / "t", rows)
    report = gates.trunk_check(tmp_path / "t", "P", "P.1", [(2, "K")], limit=0)
    assert report.failed == ["P.1 founder is not under a P node"]


def test_the_trunk_check_refuses_a_missing_founder_and_bad_states(tmp_path) -> None:
    nodes(tmp_path / "t", nested_tree())
    assert not gates.trunk_check(tmp_path / "t", "P", "P.9", [(2, "K")], limit=0).passed
    with pytest.raises(ValueError, match="not <position>"):
        gates.parse_states(["K2"])
    with pytest.raises(ValueError, match="no states"):
        gates.parse_states([])


def copied(tmp_path: Path, **change: Any) -> Path:
    store = Store.create(tmp_path / "store")
    files = {"tree.json": json.dumps(meta(**change)), "tree.nwk": "(a,b);"}
    publish(store, "trees", "h3/weekly", files)
    return store.root


def test_the_copy_check_clears_a_good_copy_and_names_what_fails(tmp_path, area) -> None:
    root = copied(tmp_path)
    report = gates.check_copy(root, "h3/weekly", area["limits"], placement=0.85, unlabelled=5)
    assert report.passed and "CLEARED" in report.verdict
    bad = gates.check_copy(root, "h3/weekly", area["limits"], placement=0.95, unlabelled=0)
    assert [f.split(" =")[0] for f in bad.failed] == [
        "placement correlation",
        "leaves without a clade",
    ]
    assert "NOT CLEARED: 2 check(s)" in bad.verdict


def test_the_command_line_exits_1_on_a_failure(area, capsys) -> None:
    (area["i6"] / "tree.json").write_text(json.dumps(meta()))
    argv = ["populate", str(area["i6"]), str(area["export"]), str(area["limits"]), PIN]
    assert gates.main([*argv, "--placement", "0.85"]) == 0
    assert capsys.readouterr().out.endswith("GATE PASS\n")
    assert gates.main([*argv, "--placement", "0.95"]) == 1
    with pytest.raises(SystemExit):
        gates.main(["trunk", str(area["i6"]), "P", "P.1", "K2", "--limit", "1"])


CUT = {"cut_after_build": {"list_sha256": "c" * 64, "leaves_before": 13, "kept": 8, "removed": 5}}


def test_a_cut_build_closes_its_leaf_total_with_the_cut(area) -> None:
    """A build cut to a keep list holds fewer leaves than the export; the gate counts the cut."""
    area["export"].write_text(
        json.dumps({"sequences": {"dataset": "h3", "version": "v1"}, "leaves": 15})
    )
    report = populate(area, build=CUT)
    assert report.passed, report.failed
    assert (
        "  PASS     leaves + dropped pre-build + cut after build = 8 + 2 + 5  "
        "(want = the export's 15)"
    ) in report.lines
    # Without the cut recorded the same tree reads 5 short: what the gate did before.
    assert not populate(area).passed


def test_the_copy_check_prints_the_cut(tmp_path, area) -> None:
    root = copied(tmp_path, build=CUT)
    report = gates.check_copy(root, "h3/weekly", area["limits"], placement=0.85, unlabelled=5)
    assert report.passed
    assert any("cut after build to a keep list: 5 removed, 8 kept" in line for line in report.lines)
