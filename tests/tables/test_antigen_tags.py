"""Hand-added antigen annotations (af.tables.antigen_tags).

The point of the rule is that a tagged row and an untagged row of ONE name stop being one
antigen, so the central test goes all the way through the chart: it is not enough that the
string lands in ``annotations``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from af.chain.tables import table_chart_report
from af.tables import antigen_tags
from af.tables.model import Antigen, Serum, Table
from af.tables.rules import RuleTable

HEADER = (
    "lab\tsubtype\tkind\tpattern\tpassage\trows\tdate_from\tdate_to\tannotation"
    "\tevidence\tadded_by\tadded_on\n"
)
ROW = (
    "LABX\tA(H3N2)\texact\tA(H3N2)/EXAMPLETOWN/7/2030\t\treference\t2030-01-02\t\tQ1Q\t"
    "the lab said the old preparation reads low\ttest\t2030-01-01\n"
)


def rules(tmp_path: Path, *rows: str) -> RuleTable:
    path = tmp_path / "antigen_annotations.tsv"
    path.write_text(HEADER + "".join(rows), encoding="utf-8")
    return RuleTable(
        path,
        scope=("lab", "subtype"),
        required=("kind", "pattern", "passage", "rows", "date_from", "date_to", "annotation"),
    )


def antigen(name: str = "A(H3N2)/EXAMPLETOWN/7/2030", *, reference=False, passage="E4") -> Antigen:
    return Antigen(name=name, raw_name="", passage=passage, reference=reference)


def table(*antigens: Antigen, date: str = "2030-01-02") -> Table:
    return Table(
        table_id=f"h3-hi-turkey-labx-{date.replace('-', '')}",
        group="h3-hi-turkey-labx",
        lab="LABX",
        subtype="A(H3N2)",
        lineage="",
        assay="HI",
        rbc="turkey",
        date=date,
        date_suffix=1,
        source_key="x",
        antigens=list(antigens),
        sera=[Serum(name="A(H3N2)/EXAMPLETOWN/1/2029", raw_name="", serum_id="LABX 1")],
        titres=[[["40"]] for _ in antigens],
    )


def test_the_tag_keeps_two_rows_of_one_name_apart_in_the_chart(tmp_path):
    """The whole point: without the rule the two rows are one sample repeated; with it they are
    two different antigens.

    Counted as repeat EVENTS rather than as points, because the vocabulary of a repeat has
    moved under this test twice (pooled into one point, then kept apart as DISTINCT) while its
    claim did not: one repeat without the tag, none with it. Not asserted on
    ``{a.designation()}``, which includes annotations, so a DISTINCT-marked repeat already
    counts as two before the tag is applied and the test would pass either way (03-tables)."""
    before = table_chart_report(table(antigen(reference=True), antigen()))
    assert len(before.distinct_marked) == 1  # one repeat of one identity
    assert [bool(a.annotations) for a in before.chart.antigens] == [False, True]  # the 2nd marked

    after = table(antigen(reference=True), antigen())
    counts, lines = antigen_tags.apply([after], rules(tmp_path, ROW))
    made = table_chart_report(after)
    assert sum(counts.values()) == 1
    assert made.distinct_marked == []  # no repeat at all: the two identities differ
    assert [a.annotations for a in made.chart.antigens] == [("Q1Q",), ()]
    assert "1 antigen rows" in lines[0] and "the lab said" in lines[0]


def test_only_the_reference_row_is_tagged(tmp_path):
    t = table(antigen(reference=True), antigen())
    antigen_tags.apply([t], rules(tmp_path, ROW))
    assert [a.annotations for a in t.antigens] == [["Q1Q"], []]


def test_rows_any_tags_every_matching_row(tmp_path):
    row = ROW.replace("\treference\t", "\tany\t")
    t = table(antigen(reference=True), antigen())
    antigen_tags.apply([t], rules(tmp_path, row))
    assert [a.annotations for a in t.antigens] == [["Q1Q"], ["Q1Q"]]


def test_the_window_is_closed_at_both_ends(tmp_path):
    row = ROW.replace("\t2030-01-02\t\t", "\t2030-01-02\t2030-01-31\t")
    early, inside, late = (
        table(antigen(reference=True), date="2030-01-01"),
        table(antigen(reference=True), date="2030-01-15"),
        table(antigen(reference=True), date="2030-02-01"),
    )
    antigen_tags.apply([early, inside, late], rules(tmp_path, row))
    assert [t.antigens[0].annotations for t in (early, inside, late)] == [[], ["Q1Q"], []]


def test_an_open_window_has_no_end(tmp_path):
    far = table(antigen(reference=True), date="2099-12-31")
    antigen_tags.apply([far], rules(tmp_path, ROW))
    assert far.antigens[0].annotations == ["Q1Q"]


def test_the_passage_column_narrows_the_rule(tmp_path):
    row = ROW.replace("\t\treference\t", "\tE4\treference\t")
    t = table(antigen(reference=True, passage="E4"), antigen(reference=True, passage="E5"))
    antigen_tags.apply([t], rules(tmp_path, row))
    assert [a.annotations for a in t.antigens] == [["Q1Q"], []]


def test_another_lab_is_out_of_scope(tmp_path):
    t = table(antigen(reference=True))
    t.lab = "LABY"
    counts, _ = antigen_tags.apply([t], rules(tmp_path, ROW))
    assert counts == {} and t.antigens[0].annotations == []


def test_a_rule_that_matches_nothing_is_reported_unmatched(tmp_path):
    table_rules = rules(tmp_path, ROW)
    antigen_tags.apply(
        [table(antigen(name="A(H3N2)/EXAMPLETOWN/9/2030", reference=True))], table_rules
    )
    assert [r.where for r in table_rules.unmatched()] == ["antigen_annotations.tsv:2"]


def test_the_tag_is_added_once_however_many_rules_could_add_it(tmp_path):
    t = table(antigen(reference=True))
    antigen_tags.apply([t], rules(tmp_path, ROW, ROW))
    assert t.antigens[0].annotations == ["Q1Q"]


@pytest.mark.parametrize(
    ("bad", "says"),
    [
        (ROW.replace("\treference\t", "\tsometimes\t"), "is not one of"),
        (ROW.replace("\t2030-01-02\t\t", "\t2030-02-01\t2030-01-01\t"), "is before date_from"),
    ],
)
def test_a_row_that_cannot_mean_what_it_says_is_refused(tmp_path, bad, says):
    assert any(says in p for p in antigen_tags.check(rules(tmp_path, bad)))


def test_a_corpus_too_early_for_the_window_is_not_applicable_not_an_error(tmp_path):
    """00-v47, 9 Dec 2026: a rule whose window starts after the corpus's last table of its
    lab and subtype cannot apply here, so it is reported and counted, not an unmatched-rule
    error. Otherwise every older cut (a validation round, a historical rebuild) would refuse
    to publish because of a tag written for recent tables."""
    table_rules = rules(tmp_path, ROW)
    early = table(antigen(reference=True), date="2029-12-31")  # before date_from 2030-01-02
    counts, lines = antigen_tags.apply([early], table_rules)
    assert sum(counts.values()) == 0
    assert table_rules.rules[0].not_applicable is True
    assert table_rules.unmatched() == []  # design rule 1 does not fire
    assert "not applicable to this corpus" in lines[-1]


def test_a_rule_inside_the_corpus_that_matches_nothing_still_errors(tmp_path):
    """The other half of the ruling: in window, matched nothing, so rule 1 still applies."""
    table_rules = rules(tmp_path, ROW)
    inside = table(antigen(name="A(H3N2)/EXAMPLETOWN/9/2030", reference=True), date="2030-01-05")
    antigen_tags.apply([inside], table_rules)
    assert table_rules.rules[0].not_applicable is False
    assert [r.where for r in table_rules.unmatched()] == ["antigen_annotations.tsv:2"]


def test_a_scope_matching_no_table_still_errors(tmp_path):
    """A lab or subtype that names nothing is a mistyped rule, not an early cut: rule 1 keeps it."""
    table_rules = rules(tmp_path, ROW)
    other = table(antigen(reference=True), date="2029-12-31")
    other.lab = "LABY"
    antigen_tags.apply([other], table_rules)
    assert table_rules.rules[0].not_applicable is False
    assert [r.where for r in table_rules.unmatched()] == ["antigen_annotations.tsv:2"]


def test_a_corpus_entirely_after_a_closed_window_is_not_applicable(tmp_path):
    """The mirror of the too-early case (00-v47, 9 Dec 2026): once a window has been CLOSED,
    a later cut cannot reach it either. Only a closed window counts - an open one (empty
    date_to) always reaches forward, so it can never be too early."""
    closed = ROW.replace("\t2030-01-02\t\t", "\t2030-01-02\t2030-01-31\t")
    table_rules = rules(tmp_path, closed)
    later = table(antigen(reference=True), date="2030-06-01")
    counts, lines = antigen_tags.apply([later], table_rules)
    assert sum(counts.values()) == 0
    assert table_rules.rules[0].not_applicable is True
    assert table_rules.unmatched() == []
    assert "not applicable to this corpus" in lines[-1]


def test_an_open_window_is_never_too_early(tmp_path):
    """An open window reaches every later table, so a later corpus that still matches nothing
    is a genuine design-rule-1 failure and must keep erroring."""
    table_rules = rules(tmp_path, ROW)  # date_to empty
    later = table(antigen(name="A(H3N2)/EXAMPLETOWN/9/2030", reference=True), date="2030-06-01")
    antigen_tags.apply([later], table_rules)
    assert table_rules.rules[0].not_applicable is False
    assert [r.where for r in table_rules.unmatched()] == ["antigen_annotations.tsv:2"]
