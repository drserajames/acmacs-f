"""Titre-table comparison (af.report.compare.tables) on invented charts.

Each chart is a few rows, so every count can be checked by hand; rows are given as
``{antigen name: [titre per serum]}`` in serum order.
"""

import json
from pathlib import Path
from typing import Any, cast

import pytest

from af.chart.ace import content_hash, write_chart
from af.chart.merge import antigen_key
from af.chart.model import Antigen, Chart, Serum, Titres
from af.chart.titre import Titre
from af.map.build import BuildError, chain_input_chart
from af.report.compare.aggregate import CHECK_META, Round, round_cells
from af.report.compare.run import table_row
from af.report.compare.tables import (
    TABLE_CHECKS,
    cell_class,
    compare,
    compare_layers,
    match_rows,
    table_checks,
    table_lines,
)
from af.store import Store

TOWN = "A(H3N2)/EXAMPLETOWN"


def ag(n: int, passage: str = "MDCK1", annotations: tuple[str, ...] = ()) -> Antigen:
    return Antigen(f"{TOWN}/{n}/2020", passage, annotations=annotations)


def sr(n: int, serum_id: str = "F1") -> Serum:
    return Serum(f"{TOWN}/{n}/2020", serum_id)


def chart(antigens: list[Antigen], sera: list[Serum], rows: list[list[str]]) -> Chart:
    table = [[Titre.parse(t) for t in row] for row in rows]
    return Chart(info={}, antigens=antigens, sera=sera, titres=Titres(table))


def test_identical_charts_compare_equal():
    c = chart([ag(1), ag(2)], [sr(1), sr(2)], [["40", "<10"], ["*", ">1280"]])
    res = compare(c, c)
    assert res["antigens"]["matched"] == 2 and res["sera"]["matched"] == 2
    cells = res["cells"]
    # 3 present cells; the * is absent on both sides and is not a cell either side has
    assert cells["compared"] == 3 and cells["equal"] == 3 and cells["differ"] == 0


def test_cell_classes():
    t = Titre.parse
    assert cell_class(t("40"), t("40")) == "equal"
    assert cell_class(t("40"), t("80")) == "numeric"
    assert cell_class(t("~40"), t("~80")) == "numeric"
    assert cell_class(t("40"), t("<10")) == "threshold"
    assert cell_class(t("<10"), t("<20")) == "threshold"
    assert cell_class(t(">1280"), t("1280")) == "threshold"
    assert cell_class(t("40"), t("*")) == "ref_only"
    assert cell_class(t("*"), t("40")) == "new_only"
    assert cell_class(t("*"), t("*")) is None


def test_rows_matched_by_key_not_by_index():
    """The same rows in another order compare equal: matching never uses the index."""
    ref = chart([ag(1), ag(2)], [sr(1)], [["40"], ["80"]])
    new = chart([ag(2), ag(1)], [sr(1)], [["80"], ["40"]])
    assert compare(ref, new)["cells"]["equal"] == 2


def test_differences_counted_by_class_with_log2_steps():
    ref = chart([ag(1), ag(2), ag(3)], [sr(1), sr(2)], [["40", "80"], ["<10", "*"], ["160", "20"]])
    new = chart([ag(1), ag(2), ag(3)], [sr(1), sr(2)], [["40", "320"], ["10", "40"], ["*", "40"]])
    c = compare(ref, new)["cells"]
    classes = (c["equal"], c["numeric"], c["threshold"], c["ref_only"], c["new_only"])
    assert classes == (1, 2, 1, 1, 1)
    assert c["differ"] == 5 and c["compared"] == 6
    assert c["numeric_log2_steps"] == {"1": 1, "2": 1}  # 80->320 is 2 steps, 20->40 is 1
    assert {"ref": "80", "new": "320"}.items() <= c["listed"]["numeric"][0].items()


def test_annotation_spelling_kept_as_shipped():
    """Two annotation strings are two rows, bug for bug: nothing is normalised."""
    ref = chart([ag(1, annotations=("MUT1",))], [sr(1)], [["40"]])
    new = chart([ag(1, annotations=("MUT1)",))], [sr(1)], [["40"]])
    res = compare(ref, new)
    a = res["antigens"]
    assert (a["matched"], a["ref_only"], a["new_only"]) == (0, 1, 1)
    assert res["cells"]["compared"] == 0
    assert res["cells"]["unmatched_rows"] == {"ref": 1, "new": 1}


def test_duplicates_pair_by_rank_and_surplus_is_unmatched():
    """A key held twice on one side and once on the other: the first copies pair, the second
    is unmatched, and the key is listed with both counts."""
    ref = chart([ag(1), ag(1)], [sr(1)], [["40"], ["80"]])
    new = chart([ag(1)], [sr(1)], [["40"]])
    m = match_rows(ref.antigens, new.antigens, antigen_key)
    assert m["pairs"] == [(0, 0)] and m["ref_only"] == [1] and m["new_only"] == []
    assert [(d["ref"], d["new"]) for d in m["duplicated"]] == [(2, 1)]
    res = compare(ref, new)
    assert res["cells"]["equal"] == 1 and res["cells"]["unmatched_rows"]["ref"] == 1


def test_distinct_copy_is_its_own_row_and_counted():
    ref = chart([ag(1), ag(1, annotations=("DISTINCT",))], [sr(1)], [["40"], ["80"]])
    res = compare(ref, ref)
    assert res["antigens"]["matched"] == 2 and res["antigens"]["duplicated_keys"] == []
    assert res["antigens"]["distinct"] == {"ref": 1, "new": 1}


def test_sera_keyed_on_serum_id():
    ref = chart([ag(1)], [sr(1, "F1"), sr(1, "F2")], [["40", "80"]])
    new = chart([ag(1)], [sr(1, "F2")], [["80"]])
    res = compare(ref, new)
    assert res["sera"]["matched"] == 1 and res["sera"]["ref_only"] == 1
    assert res["cells"]["equal"] == 1


def test_checks_reported_not_gated_without_limits():
    ref = chart([ag(1)], [sr(1)], [["40"]])
    new = chart([ag(1)], [sr(1)], [["80"]])
    checks = {c["check"]: c for c in table_checks(compare(ref, new), {})}
    assert checks["cells differ"]["value"] == 1.0 and checks["cells differ"]["ok"] is None
    gated = {c["check"]: c for c in table_checks(compare(ref, new), {"cells differ": 0.0})}
    assert gated["cells differ"]["ok"] is False


def test_fallback_tiers_pair_lab_conventions_and_count_them():
    """af keeps the lab's spelling and passage text and prefixes serum ids with the lab, where
    the shipped chart rewrote them: the exact key misses, the lab id / serum id tiers pair them."""
    ref_ag = Antigen(f"{TOWN}-C/1/2020", "A1/MDCK1", lab_ids=("LAB#1",))
    new_ag = Antigen(f"{TOWN} C/1/2020", "AX41/MDCK1", lab_ids=("LAB#1",))
    ref = chart([ref_ag], [Serum(f"{TOWN}/1/2020", "CELL NO.1")], [["40"]])
    ref.info["l"] = "LAB"
    new_sr = Serum(f"{TOWN}/1/2020", "LAB CELL NO.1", annotations=("LAB",))
    new = chart([new_ag], [new_sr], [["40"]])
    res = compare(ref, new)
    assert res["antigens"]["matched_by"] == {"lab_id": 1}
    assert res["antigens"]["fallback_passage_differs"] == 1
    assert res["sera"]["matched_by"] == {"serum_id": 1}
    assert res["cells"]["equal"] == 1


def test_fallback_never_pairs_an_ambiguous_key():
    """Two af rows share the shipped row's date key: nothing pairs, all three are counted."""
    ref = chart([Antigen(f"{TOWN}/1/2020", "P1", date="2020-01-01")], [sr(1)], [["40"]])
    new = chart(
        [
            Antigen(f"{TOWN}/1/2020", "Q1", date="2020-01-01"),
            Antigen(f"{TOWN}/1/2020", "Q2", date="2020-01-01"),
        ],
        [sr(1)],
        [["40"], ["80"]],
    )
    a = compare(ref, new)["antigens"]
    assert a["matched"] == 0 and a["ambiguous"]["date"] == 3


def test_fallback_keeps_annotation_faults_apart():
    """A stray bracket in an annotation still separates rows in the fallback tiers."""
    ref = chart([ag(1, annotations=("MUT1)",))], [sr(1)], [["40"]])
    new = chart([ag(1, annotations=("MUT1",))], [sr(1)], [["40"]])
    ref.antigens[0].lab_ids = new.antigens[0].lab_ids = ("LAB#1",)
    assert compare(ref, new)["antigens"]["matched"] == 0


def test_numeric_max_abs_log2():
    ref = chart([ag(1)], [sr(1)], [["113"]])
    new = chart([ag(1)], [sr(1)], [["109"]])
    c = compare(ref, new)["cells"]
    assert c["numeric_log2_steps"] == {"0": 1}
    assert 0.05 < c["numeric_max_abs_log2"] < 0.06  # log2(113/109) = 0.052


def test_cells_split_by_tier_and_passage_differs():
    """A fallback pair with another passage has its cells reported apart, so agreeing cells show
    the passage difference is labelling and disagreeing ones flag a possibly wrong pair."""
    ref = chart(
        [ag(1), Antigen(f"{TOWN}/2/2020", "E1", date="2020-01-02")], [sr(1)], [["40"], ["80"]]
    )
    new = chart(
        [ag(1), Antigen(f"{TOWN}/2/2020", "MDCK1", date="2020-01-02")], [sr(1)], [["40"], ["160"]]
    )
    c = compare(ref, new)["cells"]
    assert c["by_tier"]["antigen exact, serum exact"]["equal"] == 1
    assert c["by_tier"]["antigen date, serum exact"]["numeric"] == 1
    assert c["fallback_passage_differs"]["antigen"] == {
        "compared": 1, "equal": 0, "numeric": 1, "threshold": 0, "ref_only": 0, "new_only": 0
    }  # fmt: skip
    assert c["fallback_passage_differs"]["serum"]["compared"] == 0


def test_ambiguous_rows_go_on_to_the_next_tier():
    """Two rows share a lab id with one shipped row: ambiguous there, then paired by date."""
    ref = chart([Antigen(f"{TOWN}/1/2020", "P1", date="2020-01-01", lab_ids=("L#1",))], [sr(1)],
                [["40"]])  # fmt: skip
    new = chart(
        [
            Antigen(f"{TOWN}/1/2020", "Q1", date="2020-01-01", lab_ids=("L#1",)),
            Antigen(f"{TOWN}/1/2020", "Q2", date="2020-01-05", lab_ids=("L#1",)),
        ],
        [sr(1)],
        [["40"], ["80"]],
    )
    a = compare(ref, new)["antigens"]
    assert a["matched_by"] == {"date": 1}
    out = a["ambiguous_outcome"]["lab_id"]
    assert (out["ref"], out["new"]) == (1, 2)
    assert (out["ref_paired_by_later_tier"], out["new_paired_by_later_tier"]) == (1, 1)
    assert (out["ref_unmatched"], out["new_unmatched"]) == (0, 1)


def layered(antigens: list[Antigen], sera: list[Serum], layers: list[dict]) -> Chart:
    """A merged chart from sparse layers {(antigen, serum): titre}; its table holds each
    position's first reading (enough here: only the layers are compared)."""
    table = [[Titre.parse("*") for _ in sera] for _ in antigens]
    lays = [{k: Titre.parse(v) for k, v in lay.items()} for lay in layers]
    for lay in reversed(lays):
        for (i, j), t in lay.items():
            table[i][j] = t
    return Chart(info={}, antigens=antigens, sera=sera, titres=Titres(table, lays))


def test_layers_paired_by_id_and_differences_traced():
    """The new chart has a reading the reference lacks in one layer: the layer is named and the
    merged cell it moves is traced to differing readings, not to the merge method."""
    a, s = [ag(1), ag(2)], [sr(1)]
    ref = layered(a, s, [{(0, 0): "40"}, {(1, 0): "80"}])
    new = layered(a[::-1], s, [{(0, 0): "80"}, {(1, 0): "40", (0, 0): "160"}])  # rows swapped
    new.titres.table[0][0] = Titre.parse("113")  # merged 80 and 160
    res = compare_layers(ref, new, ["d1", "d2"], ["d2", "d1"])
    assert res["paired_layers"] == 2
    assert res["total"] == {"equal": 2, "new_only": 1}
    assert res["differing_layers"] == {"d1": {"equal": 1, "new_only": 1}}
    assert res["merged_cells_traced"] == {"numeric: readings differ": 1}


def test_layers_same_readings_merged_differently():
    a, s = [ag(1)], [sr(1)]
    ref = layered(a, s, [{(0, 0): "40"}, {(0, 0): "80"}])
    new = layered(a, s, [{(0, 0): "40"}, {(0, 0): "80"}])
    ref.titres.table[0][0], new.titres.table[0][0] = Titre.parse("57"), Titre.parse("56")
    res = compare_layers(ref, new, ["d1", "d2"], ["d1", "d2"])
    assert res["differing_layers"] == {}
    assert res["merged_cells_traced"] == {"numeric: same readings": 1}


def test_layer_on_one_side_only_is_traced():
    a, s = [ag(1)], [sr(1)]
    ref = layered(a, s, [{(0, 0): "40"}])
    new = layered(a, s, [{(0, 0): "40"}, {(0, 0): "160"}])
    new.titres.table[0][0] = Titre.parse("80")
    res = compare_layers(ref, new, ["d1"], ["d1", "d2"])
    assert res["new_only_layers"] == ["d2"]
    assert res["one_side_layer_readings"] == {"ref": 0, "ref_copies": 0, "new": 1, "new_copies": 0}
    assert res["merged_cells_traced"] == {"numeric: readings differ": 1}


def test_merged_lab_field_with_two_spellings():
    """A merged chart's lab field may read 'LAB+Lab': either spelling is the lab token."""
    ref = chart([ag(1)], [Serum(f"{TOWN}/1/2020", "F1/20")], [["40"]])
    ref.info["l"] = "LAB+Lab"
    new = chart([ag(1)], [Serum(f"{TOWN}/1/2020", "LAB F1/20", annotations=("LAB",))], [["40"]])
    assert compare(ref, new)["sera"]["matched_by"] == {"serum_id": 1}


def test_layer_copies_collapse_and_versions_pair_by_agreement():
    """A chart that took in an earlier merge holds one table's layer three times, and two
    versions of another table, the older first; copies are counted, not compared as extra
    readings, and the current version pairs with the other side's table, whatever its rank."""
    a, s = [ag(1), ag(2)], [sr(1)]
    old, current = {(1, 0): "80"}, {(1, 0): "40"}
    ref = layered(a, s, [{(0, 0): "40"}] * 3 + [old, current])
    new = layered(a, s, [{(0, 0): "40"}, current])
    ref.titres.table[1][0] = Titre.parse("57")  # merged 80 and 40
    res = compare_layers(ref, new, ["d1", "d1", "d1", "d2", "d2"], ["d1", "d2"])
    assert res["layers_held"] == {"ref": 5, "new": 2}
    assert res["distinct_layers"] == {"ref": 3, "new": 2}
    assert res["layers"]["d1"] == {"equal": 1, "copies_ref": 3, "copies_new": 1}
    assert res["layers"]["d2#1"] == {"equal": 1}
    assert res["ref_only_layers"] == ["d2#0"]
    assert res["merged_cells_traced"] == {"numeric: readings differ": 1}


def test_merged_difference_from_copies_alone():
    a, s = [ag(1)], [sr(1)]
    ref = layered(a, s, [{(0, 0): "40"}, {(0, 0): "40"}, {(0, 0): "80"}])
    new = layered(a, s, [{(0, 0): "40"}, {(0, 0): "80"}])
    ref.titres.table[0][0], new.titres.table[0][0] = Titre.parse("50"), Titre.parse("57")
    res = compare_layers(ref, new, ["d1", "d1", "d2"], ["d1", "d2"])
    assert res["merged_cells_traced"] == {"numeric: copies differ": 1}


def test_unpaired_subset_version_counts_as_copies():
    """An earlier version of a table that is a subset of the paired one: its readings are
    copies, and a merged difference they cause is a weighting one."""
    a, s = [ag(1), ag(2)], [sr(1)]
    full, subset = {(0, 0): "40", (1, 0): "80"}, {(0, 0): "40"}
    ref = layered(a, s, [full, subset])
    new = layered(a, s, [full])
    ref.titres.table[0][0] = Titre.parse("40")
    res = compare_layers(ref, new, ["d1", "d1"], ["d1"])
    assert res["ref_only_layers"] == ["d1#1"]
    assert res["one_side_layer_readings"]["ref_copies"] == 1
    assert res["merged_cells_traced"] == {}


# ----------------------------------------------------------------------
# the comparison report's table rows (af.report.compare.run, aggregate, draft)


class _Store:
    """The calls a chain chart lookup makes, over one chain step in a temporary directory."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def resolve(self, ref: Any) -> Path:
        return self.root


def _chain_store(tmp_path: Path, c: Chart) -> tuple[Store, dict[str, Any]]:
    step = tmp_path / "chain" / "steps" / "0000"
    step.mkdir(parents=True)
    write_chart(c, step / "chosen.ace")
    steps = [{"table_id": "t1", "directory": "steps/0000", "chosen_file": "chosen.ace"}]
    (tmp_path / "chain" / "chain.json").write_text(json.dumps({"steps": steps}))
    chain_input = {
        "kind": "chains", "dataset": "lab/x/main", "version": "0" * 16,
        "manifest_sha256": "0" * 64, "sha256": content_hash(step / "chosen.ace"),
    }  # fmt: skip
    return cast(Store, _Store(tmp_path / "chain")), chain_input


def _figures(tmp_path: Path, ref_chart: Chart, new_chart: Chart) -> tuple[dict, dict, Store]:
    store, chain_input = _chain_store(tmp_path, new_chart)
    write_chart(ref_chart, tmp_path / "shipped.ace")
    new_i7 = {"provenance": {"inputs": {"chain": chain_input}}}
    ref_i7 = {"provenance": {"chart": str(tmp_path / "shipped.ace")}}
    return new_i7, ref_i7, store


def test_chain_input_chart_checks_the_recorded_hash(tmp_path: Path) -> None:
    c = chart([ag(1)], [sr(1)], [["40"]])
    store, chain_input = _chain_store(tmp_path, c)
    got, _ = chain_input_chart(store, chain_input)
    assert got.antigens[0].name == c.antigens[0].name
    with pytest.raises(BuildError, match="content hash"):
        chain_input_chart(store, {**chain_input, "sha256": "f" * 64})


def test_table_row_for_a_map_figure(tmp_path: Path) -> None:
    ref = chart([ag(1), ag(2)], [sr(1)], [["40"], ["80"]])
    new = chart([ag(1), ag(2)], [sr(1)], [["40"], ["160"]])
    new_i7, ref_i7, store = _figures(tmp_path, ref, new)
    row = table_row("map/x", new_i7, ref_i7, store, [], tmp_path / "refs")
    assert row["slot"] == "table/x" and row["status"] == "ok"
    charts = row["detail"]["charts"]
    assert charts["reference_dir"] == str(tmp_path / "refs")
    assert charts["reference"] == str(tmp_path / "shipped.ace")
    assert charts["af"]["chain"] == "chains/lab/x/main@" + "0" * 16
    checks = {c["check"]: c for c in row["table_checks"]}
    assert set(checks) == set(TABLE_CHECKS)
    assert checks["cells numeric"]["value"] == 1.0 and checks["cells numeric"]["ok"] is None
    assert "not_compared" in row["detail"]["layers_compared"]  # undated layers
    assert table_lines([row])[2].startswith("| table/x | ok | 2 / 2 / 2 | 1 / 1 / 1 |")


def test_table_row_not_compared_for_a_stand_in(tmp_path: Path) -> None:
    row = table_row("map/x", {"provenance": {"inputs": {"chart": {}}}}, {}, None, [], Path("r"))
    assert row == {"slot": "table/x", "reference_dir": "r", "status": "not compared: af drew a "
                   "stand-in chart, not a chain: no table of its own"}  # fmt: skip


def test_table_rows_aggregate_with_a_unit_and_tier(tmp_path: Path) -> None:
    ref = chart([ag(1)], [sr(1)], [["40"]])
    new_i7, ref_i7, store = _figures(tmp_path, ref, ref)
    rows = [
        table_row("map/x", new_i7, ref_i7, store, [], tmp_path),
        {"slot": "table/y", "status": "not compared: no store given (--store)"},
    ]
    cells = round_cells(Round("r", tmp_path, {}, rows))
    assert {name for slot, name in cells if slot == "table/x"} == set(TABLE_CHECKS)
    assert all(cells[("table/y", name)]["state"] == "UNMEASURED" for name in TABLE_CHECKS)
    assert {CHECK_META[name] for name in TABLE_CHECKS} == {
        ("antigens", "T2"),
        ("sera", "T2"),
        ("cells", "T2"),
    }
