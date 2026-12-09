"""Antigen rows of one table that a chart takes for one antigen (af.tables.collisions)."""

from __future__ import annotations

from af.chain.tables import table_chart_report
from af.tables import collisions, warnings
from af.tables.model import Antigen, Serum, Table


def antigen(row: int, passage: str = "MDCK1", harvest: str | None = None, **kw) -> Antigen:
    return Antigen(
        name=kw.pop("name", "A(H3N2)/EXAMPLETOWN/7/2030"),
        raw_name="",
        passage=passage,
        passage_date=harvest,
        source={"row": row, **kw.pop("source", {})},
        **kw,
    )


def table(*antigens: Antigen) -> Table:
    return Table(
        table_id="h3-hi-turkey-labx-20300102",
        group="h3-hi-turkey-labx",
        lab="LABX",
        subtype="A(H3N2)",
        lineage="",
        assay="HI",
        rbc="turkey",
        date="2030-01-02",
        date_suffix=1,
        source_key="x",
        antigens=list(antigens),
        sera=[Serum(name="A(H3N2)/EXAMPLETOWN/1/2029", raw_name="", serum_id="LABX 1")],
        titres=[[["40"]] for _ in antigens],
    )


def test_two_rows_with_one_identity_are_named_with_their_lab_ids():
    t = table(antigen(10, lab_ids=["LABX#1"]), antigen(14))
    (w,) = collisions.warnings(t)
    assert w.startswith("antigen row 10 and row 14 share one chart identity: ")
    assert w.endswith("MDCK1; lab id on row 10")
    assert warnings.classify(w) == ("review", "two antigen rows share one chart identity")


def test_the_lab_id_relation_is_reported_not_used():
    """A lab id is not part of the identity: different ids still collide, and say so."""
    t = table(antigen(10, lab_ids=["LABX#1"]), antigen(14, lab_ids=["LABX#2"]))
    (w,) = collisions.warnings(t)
    assert w.endswith("lab id on both (different)")
    (w,) = collisions.warnings(table(antigen(10), antigen(14)))
    assert w.endswith("lab id on neither")


def test_different_harvests_of_one_passage_are_not_a_collision():
    """The chart's passage carries the harvest date, so these are two antigens already."""
    t = table(antigen(10, harvest="2030-01-01"), antigen(14, harvest="2030-02-01"))
    assert collisions.warnings(t) == []


def test_a_row_the_reader_marked_as_a_repeat_is_not_warned_twice():
    t = table(
        antigen(10, source={"repeated_rows": [14]}),
        antigen(14, source={"repeats_row": 10}),
        antigen(20),
    )
    (w,) = collisions.warnings(t)  # row 20 is no one's marked repeat
    assert "row 10 and row 20" in w


def test_three_rows_pair_each_later_one_with_the_first():
    t = table(antigen(10), antigen(14), antigen(20))
    assert [w.split(" share")[0] for w in collisions.warnings(t)] == [
        "antigen row 10 and row 14",
        "antigen row 10 and row 20",
    ]


def test_rows_without_a_row_number_are_named_by_position():
    t = table(antigen(0), antigen(0))
    for a in t.antigens:
        a.source.pop("row")
    (w,) = collisions.warnings(t)
    assert w.startswith("antigen #0 and #1 share")


def test_the_warning_finds_exactly_the_repeats_the_chart_handles():
    """One identity, two copies of the fact would drift: the check must agree with the
    chain's own repeat handling on the same table, whichever it is: by default each repeat is
    a DISTINCT point (AD/ae, Q554), opted in it is pooled (Q551)."""
    t = table(
        antigen(10),
        antigen(11, harvest="2030-01-01"),
        antigen(12),
        antigen(13, annotations=["CONC"]),
        antigen(14, reassortant="NYMC-1"),
        antigen(15, name="A(H3N2)/EXAMPLETOWN/8/2030"),
        antigen(16, harvest="2030-01-01"),
    )
    made = table_chart_report(t)
    assert len(collisions.warnings(t)) == len(made.distinct_marked) == 2 and made.merged == []
    pooled = table_chart_report(t, "pool")
    assert len(collisions.warnings(t)) == len(pooled.merged) == 2
    assert pooled.distinct_marked == []


def test_add_appends_to_each_table_and_counts():
    a, b = table(antigen(10), antigen(14)), table(antigen(10))
    assert collisions.add([a, b]) == 1
    assert len(a.warnings) == 1 and b.warnings == []
