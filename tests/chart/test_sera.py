"""af.chart.sera: which sera are not ferret, by which test, and what we cannot tell."""

import pytest

from af.chart.model import Chart, Serum, Titres, empty_table
from af.chart.sera import (
    REFUSE,
    REPORT,
    Marker,
    SeraPolicyError,
    classify,
    non_ferret,
    read_markers,
)

MARKERS = [
    Marker("name", "TESTPOOL", "pooled", "synthetic", "test"),
    Marker("serum_id", "Humans", "human", "synthetic", "test"),
]


@pytest.mark.parametrize(
    ("serum", "why"),
    [
        (Serum("TEST-1", serum_id="F1", species="FERRET"), None),
        (Serum("TEST-2", serum_id="F2"), None),  # empty species, no marker: ferret by default
        (Serum("TEST-3", serum_id="M1", species="MOUSE"), "species MOUSE"),
        (Serum("2020 TESTPOOL", serum_id="P1"), "marker name~/TESTPOOL/ (pooled)"),
        (Serum("TEST-4", serum_id="20HumanS01"), "marker serum_id~/Humans/ (human)"),
        # a recorded species wins: a ferret serum whose name happens to match is still ferret
        (Serum("TESTPOOL-FERRET", serum_id="F3", species="FERRET"), None),
    ],
)
def test_classify(serum, why):
    assert classify(serum, MARKERS) == why


def test_report_counts_the_blind_spot():
    sera = [
        Serum("TEST-1", serum_id="F1", species="FERRET"),
        Serum("TEST-2", serum_id="F2"),
        Serum("TEST-3", serum_id="F3"),
        Serum("TEST-4", serum_id="M1", species="MOUSE"),
    ]
    chart = Chart({}, [], sera, Titres(empty_table(0, 4)))
    r = non_ferret(chart, MARKERS)
    assert [d for _, d, _ in r.non_ferret] == ["TEST-4 M1"]
    assert (r.ferret_recorded, r.ferret_by_default) == (1, 2)


def test_markers_file_is_required_and_checked(tmp_path):
    with pytest.raises(SeraPolicyError, match="missing"):
        read_markers(tmp_path / "none.tsv")
    path = tmp_path / "m.tsv"
    path.write_text("field\tpattern\tkind\treason\tevidence\nname\tPOOL\tpooled\t\tx\n")
    with pytest.raises(SeraPolicyError, match="empty reason"):
        read_markers(path)
    path.write_text("field\tpattern\tkind\treason\tevidence\npassage\tPOOL\tpooled\tr\tx\n")
    with pytest.raises(SeraPolicyError, match="field must be"):
        read_markers(path)
    path.write_text("# comment\nfield\tpattern\tkind\treason\tevidence\nname\tPOOL\tpooled\tr\tx\n")
    assert [m.pattern for m in read_markers(path)] == ["POOL"]


def test_the_verification_statement_is_honest_about_the_blind_spot():
    unrecorded = Chart({}, [], [Serum("TEST-1", serum_id="F1")], Titres(empty_table(0, 1)))
    text = non_ferret(unrecorded, MARKERS).verification()
    assert text.startswith("UNVERIFIED: 1 of 1") and "assumption, not a verified fact" in text
    recorded = Chart(
        {}, [], [Serum("TEST-1", serum_id="F1", species="FERRET")], Titres(empty_table(0, 1))
    )
    assert non_ferret(recorded, MARKERS).verification().startswith("VERIFIED: all 1")


def _chart_with_a_mouse():
    sera = [
        Serum("TEST-1", serum_id="F1", species="FERRET"),
        Serum("TEST-2", serum_id="M1", species="MOUSE"),
    ]
    return Chart({}, [], sera, Titres(empty_table(0, 2)))


def test_refuse_names_every_serum_and_says_where_to_fix_it():
    """Q463: on af's own data a non-ferret serum means the table-read exclusion did not happen,
    so the message has to send the reader upstream rather than to the map."""
    r = non_ferret(_chart_with_a_mouse(), MARKERS)
    with pytest.raises(SeraPolicyError) as exc:
        r.enforce(REFUSE, "map 'test-map'")
    message = str(exc.value)
    assert "map 'test-map'" in message
    assert "TEST-2 M1 (caught by species MOUSE)" in message
    assert "1 of 2 sera are not ferret" in message
    assert "fix the chain's inputs" in message
    assert REPORT in message  # and how to build it anyway


def test_report_builds_and_refuse_is_silent_with_nothing_to_catch():
    """report never raises, and refuse raises only on a chart that actually has one: a clean
    chart must build under either policy."""
    dirty = non_ferret(_chart_with_a_mouse(), MARKERS)
    dirty.enforce(REPORT, "map 'pinned-map'")  # the pinned route keeps AD's own sera
    clean = non_ferret(
        Chart(
            {}, [], [Serum("TEST-1", serum_id="F1", species="FERRET")], Titres(empty_table(0, 1))
        ),
        MARKERS,
    )
    clean.enforce(REFUSE, "map 'test-map'")
    clean.enforce(REPORT, "map 'test-map'")


def test_an_unknown_policy_refuses_rather_than_building():
    """A map asked to apply a rule nobody recognises must not quietly draw the serum the rule
    would have caught (design rule 4) -- and that holds even when there is nothing to catch."""
    for report in (
        non_ferret(_chart_with_a_mouse(), MARKERS),
        non_ferret(
            Chart(
                {},
                [],
                [Serum("TEST-1", serum_id="F1", species="FERRET")],
                Titres(empty_table(0, 1)),
            ),
            MARKERS,
        ),
    ):
        with pytest.raises(SeraPolicyError, match="expected one of"):
            report.enforce("exclude", "map 'test-map'")
