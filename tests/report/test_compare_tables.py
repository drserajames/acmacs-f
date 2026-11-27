"""Titre-table comparison (af.report.compare.tables) on invented charts.

Each chart is a few rows, so every count can be checked by hand; rows are given as
``{antigen name: [titre per serum]}`` in serum order.
"""

from af.chart.merge import antigen_key
from af.chart.model import Antigen, Chart, Serum, Titres
from af.chart.titre import Titre
from af.report.compare.tables import cell_class, compare, match_rows, table_checks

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
