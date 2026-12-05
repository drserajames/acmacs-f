"""af.map.chart_join: joining the points of a chart af did not build to af's preparations
(Sarah, Q417). Invented strains, labs and tables only."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from af.chart.model import Antigen, Chart, Titres
from af.map.chart_join import (
    DATE,
    EXACT,
    LOOKUP,
    NORMALISED,
    ChartJoin,
    ChartJoinError,
    ChartNameRules,
    ChartNames,
    chart_lab,
    chart_year,
    split_annotations,
)
from af.serology.joins import PreparationKey
from af.tables.rules import Rules
from tests.tables.synthetic_rules import write_rules

SUB = "A(H3N2)"
LABS = ("LABN", "LABX")
HEADER = (
    "kind\tlab\tsubtype\tad_name\taf_name\tad_reassortant\taf_reassortant\tad_annotations"
    "\taf_annotations\tad_passage_as_written\taf_key_passage\ttier"
)


def strain(n: int, place: str = "EXAMPLETOWN") -> str:
    return "/".join(("A(H3N2)", place, str(n), "2030"))


def ae(n: int, place: str = "OTHERPLACE", year: str = "2030") -> str:
    """A point's name as ae wrote it (built here, so no strain-shaped literal is committed)."""
    return "/".join(("A", place, str(n), year))


def af_key(n: int, passage: str, annotations: tuple[str, ...] = ()) -> PreparationKey:
    return (SUB, strain(n), "", annotations, passage)


# af's preparations: what the serology store holds
AF = [
    af_key(1, "MDCK2"),
    af_key(2, "MDCK2"),
    af_key(3, "MDCK2"),  # held without a harvest date
    af_key(4, "MDCK2 (2030-02-01)"),  # held with another harvest date than the chart's
    af_key(5, "E3", ("ISOLATE 2",)),
    af_key(6, "E3"),
    af_key(6, "E4"),
]


def row(point: tuple[str, str, str], af: tuple[str, str, str], lab: str = "LABN") -> str:
    """A table row: the point as ae wrote it (name, annotations, passage) -> af's."""
    (name, annotations, passage), (af_name, af_annotations, af_passage) = point, af
    return (
        f"name\t{lab}\t{SUB}\t{name}\t{af_name}\t\t\t{annotations}\t{af_annotations}"
        f"\t{passage}\t{af_passage}\tinvented"
    )


LOOKUP_ROW = row((ae(5), "ISOLATE 2", "E3"), (strain(5), "ISOLATE 2", "E3"))


def write_names(tmp_path: Path, *rows: str) -> tuple[Path, str]:
    path = tmp_path / "chart-names.tsv"
    path.write_text("\n".join((HEADER, *rows)) + "\n")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def make_join(tmp_path: Path, *rows: str, af: list[PreparationKey] = AF) -> ChartJoin:
    path, sha = write_names(tmp_path, *rows)
    tables = Rules(write_rules(tmp_path / "rules"))
    return ChartJoin(ChartNameRules(ChartNames.read(path, sha), tables), LABS, af)


def chart(*antigens: Antigen, lab: str = "labn", dates: tuple[str, ...] = ("20300301",)) -> Chart:
    info = {"V": SUB, "l": lab, "S": [{"D": d} for d in dates]}
    return Chart(info, list(antigens), [], Titres([[] for _ in antigens]))


POINTS = (
    Antigen(strain(1), passage="MDCK2"),  # exact
    Antigen(ae(2, "exampletown").lower(), passage="C2"),  # af's ae reader spells it af's way
    Antigen(ae(3, "EXAMPLETOWN"), passage="MDCK2 (2030-01-05)"),  # af holds it undated
    Antigen(ae(4, "EXAMPLETOWN"), passage="MDCK2 (2030-01-05)"),  # af's date differs
    Antigen(ae(5), passage="E3", annotations=("ISOLATE 2",)),  # only the table
    Antigen(ae(9, "EXAMPLETOWN"), passage="E3"),  # af holds nothing like it
)


def test_each_point_is_joined_by_the_first_stage_that_answers(tmp_path: Path) -> None:
    join = make_join(tmp_path, LOOKUP_ROW)
    got = join.resolve(chart(*POINTS))
    assert got.stages == (EXACT, NORMALISED, DATE, "", LOOKUP, "")
    assert got.keys == (AF[0], AF[1], AF[2], None, AF[4], None)
    c = got.counts
    assert (c["lab"], c["year"]) == ("LABN", 2030)
    # units: chart antigens, summing to the chart's
    assert c["antigens"] == {EXACT: 1, NORMALISED: 1, DATE: 1, LOOKUP: 1, "no af row": 2}
    assert c["detail"] == {
        "date: refused, af dates differ": 1,  # two dates that differ never join
        "normalised: name changed": 1,
        "normalised: passage changed": 1,
    }
    assert c["table"]["rows"] == 1 and len(c["table"]["sha256"]) == 64
    assert join.unused() == []


def test_an_unresolved_point_keeps_its_own_key(tmp_path: Path) -> None:
    got = make_join(tmp_path, LOOKUP_ROW).resolve(chart(*POINTS))
    unresolved = chart(*POINTS)
    assert got.key_or_point(unresolved, 5) == (SUB, ae(9, "EXAMPLETOWN"), "", (), "E3")
    assert got.key_or_point(unresolved, 1) == AF[1]


def test_distinct_is_not_part_of_the_point(tmp_path: Path) -> None:
    point = Antigen(ae(5), passage="E3", annotations=("ISOLATE 2", "DISTINCT"))
    assert make_join(tmp_path, LOOKUP_ROW).resolve(chart(point)).keys == (AF[4],)


def test_an_unused_row_is_reported(tmp_path: Path) -> None:
    join = make_join(tmp_path, LOOKUP_ROW)
    join.resolve(chart(POINTS[0]))
    assert join.unused() == [2]


def test_a_row_and_a_rule_that_disagree_are_fatal(tmp_path: Path) -> None:
    # the rule joins this point to preparation 2; the row says 1
    disagree = row((ae(2, "exampletown").lower(), "", "C2"), (strain(1), "", "MDCK2"))
    join = make_join(tmp_path, disagree)
    with pytest.raises(ChartJoinError, match="line 2: the row and the normalised rule"):
        join.resolve(chart(POINTS[1]))


def test_a_row_that_agrees_with_a_rule_is_counted(tmp_path: Path) -> None:
    agree = row((ae(2, "exampletown").lower(), "", "C2"), (strain(2), "", "MDCK2"))
    got = make_join(tmp_path, agree).resolve(chart(POINTS[1]))
    assert got.stages == (NORMALISED,)
    assert got.counts["detail"]["lookup row agrees with a rule"] == 1


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (row((ae(7), "", "E3"), (strain(7), "", "E3")), "stale"),
        (
            row((ae(5), "ISOLATE 2", "E3"), (strain(5), "ISOLATE 2", "E3"), "LABQ"),
            "lab 'LABQ'",
        ),
        # 00, 5 Dec 2026: af holds the strain with the point's own passage (E3), so a row naming
        # another passage (E4) pairs the isolate, not the preparation
        (row((ae(6), "", "E3"), (strain(6), "", "E4")), "own passage 'E3'"),
    ],
)
def test_bad_rows_refuse_the_table_before_any_chart(tmp_path: Path, bad: str, message: str) -> None:
    with pytest.raises(ChartJoinError, match=message):
        make_join(tmp_path, LOOKUP_ROW, bad)


def test_another_passage_is_allowed_when_af_lacks_the_points_own(tmp_path: Path) -> None:
    other = row((ae(1), "", "E3"), (strain(1), "", "MDCK2"))
    got = make_join(tmp_path, other).resolve(chart(Antigen(ae(1), passage="E3")))
    assert got.stages == (LOOKUP,)


def test_the_table_is_read_only_at_its_named_hash(tmp_path: Path) -> None:
    path, sha = write_names(tmp_path, LOOKUP_ROW)
    assert len(ChartNames.read(path, sha).rows) == 1
    with pytest.raises(ChartJoinError, match="refusing a table other than the one named"):
        ChartNames.read(path, "0" * 64)
    with pytest.raises(ChartJoinError, match="no such file"):
        ChartNames.read(tmp_path / "absent.tsv", sha)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ((LOOKUP_ROW, LOOKUP_ROW), r"1 point\(s\) named twice: line 3 repeats line 2"),
        ((), "no rows"),
    ],
)
def test_a_table_naming_a_point_twice_or_nothing_is_refused(
    tmp_path: Path, rows: tuple[str, ...], message: str
) -> None:
    path, sha = write_names(tmp_path, *rows)
    with pytest.raises(ChartJoinError, match=message):
        ChartNames.read(path, sha)


def test_a_table_without_a_key_column_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "chart-names.tsv"
    path.write_text(HEADER.replace("\tad_passage_as_written", "") + "\n")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ChartJoinError, match="no column ad_passage_as_written"):
        ChartNames.read(path, sha)


def test_annotations_split_on_the_separator_only() -> None:
    assert split_annotations("ISOLATE 2; NEW") == ("ISOLATE 2", "NEW")
    assert split_annotations("") == ()


def test_the_charts_lab_is_one_of_afs_codes() -> None:
    assert chart_lab(chart(lab="LABN+labn"), LABS) == "LABN"
    for lab in ("LABN+LABX", "", "LABQ"):
        with pytest.raises(ChartJoinError, match="not one of af's lab codes"):
            chart_lab(chart(lab=lab), LABS)


def test_the_year_is_the_latest_tables() -> None:
    assert chart_year(chart(dates=("20290105", "20300212.2", "20281111"))) == 2030
    assert chart_year(chart(dates=())) is None


# --- applied by StoreColours: the colours, the sequences and the reasons ---


def store_with_join(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    """test_chart_sequences' colours (PLACE 1 sequenced, PLACE 3 held without a sequence), with a
    join whose table names PLACE 1 under another spelling, and a chart of three points: that
    spelling, PLACE 3 as written, and a point af holds nothing for."""
    from tests.map.test_chart_sequences import setup

    colours, held = setup(tmp_path, monkeypatch)
    sub = "A(H3N2)"
    place = [a.name for a in held.antigens]  # PLACE 1, 2, 3, 4
    other = "/".join(("A", "ELSEWHERE", "1", "2021"))
    nowhere = "/".join(("A", "NOWHERE", "1", "2021"))
    path, sha = write_names(
        tmp_path,
        f"name\tLABN\t{sub}\t{other}\t{place[0]}\t\t\t\t\tE3\tE3\tinvented",
    )
    af = [(sub, n, "", (), "E3") for n in place]
    colours._join = ChartJoin(
        ChartNameRules(ChartNames.read(path, sha), Rules(write_rules(tmp_path / "rules"))),
        LABS,
        af,
    )
    points = [Antigen(other, passage="E3"), Antigen(place[2], passage="E3"),
              Antigen(nowhere, passage="E3")]  # fmt: skip
    chart = Chart({"V": sub, "l": "LABN"}, points, [], Titres([[] for _ in points]))
    return colours, chart


def test_a_looked_up_point_takes_its_preparations_sequence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from af.map.colouring import NO_AF_ROW, NO_SEQUENCE

    colours, chart = store_with_join(tmp_path, monkeypatch)
    got = colours.for_sequences(chart)
    found, unsequenced, missing = got.antigens
    assert (found.epi_isl, found.reason) == ("EPI_1", "")
    # a preparation af holds without a sequence is not a point af has no row for
    assert (unsequenced.reason, missing.reason) == (NO_SEQUENCE, NO_AF_ROW)
    assert got.counts()["antigens"] == {"sequence": 1, NO_SEQUENCE: 1, NO_AF_ROW: 1}
    assert got.provenance["chart_join"]["antigens"] == {
        EXACT: 1, NORMALISED: 0, DATE: 0, LOOKUP: 1, "no af row": 1,
    }  # fmt: skip


def test_a_looked_up_point_is_coloured_by_its_preparations_clade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from af.clades.colours import ColourEntry
    from af.clades.colours import ColourScheme as CladeColourScheme
    from af.map.colouring import NO_AF_ROW

    colours, chart = store_with_join(tmp_path, monkeypatch)
    clade_set, _ = colours._sets["h3"]
    own = CladeColourScheme(
        clade_set.subtype, "caller", (ColourEntry(1, "P.1", "Clade P.1", "#0000aa", False),)
    )
    got = colours.for_chart(chart, own)
    assert got.labels == (frozenset({"P.1"}), frozenset(), frozenset())
    assert got.sequenced == (True, False, False)
    assert [s.why for s in got.sequences] == ["", "no sequence", NO_AF_ROW]
    assert got.provenance["chart_join"]["antigens"][LOOKUP] == 1
    assert colours.chart_datasets(chart, "h3") == frozenset({"h3"})


def test_without_a_table_points_are_looked_up_as_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from af.map.colouring import NO_SEQUENCE

    colours, chart = store_with_join(tmp_path, monkeypatch)
    colours._join = None
    got = colours.for_sequences(chart)
    assert [p.reason for p in got.antigens] == [NO_SEQUENCE] * 3
    assert "chart_join" not in got.provenance
