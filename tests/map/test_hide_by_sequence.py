"""Hiding by SEQUENCE (Sarah, Q488, 7 December 2026: "af should hide by sequence"): an amino-acid
predicate on a hide rule, through the same join the colours come from, counted and reported.

The whole difficulty is the point af has no sequence for: a predicate alone draws viruses a
transcribed list hides, so ``no_sequence`` is a config choice per map and every path through it is
tested here. Invented names and invented sequences only.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pytest

from af.chart.model import Antigen, Chart, Projection, Titres, empty_table
from af.map.build import BuildError, apply_hides
from af.map.colouring import AA_NUMBERING, ChartSequences, PointSequence
from af.map.config import HideConfig, MapConfig
from af.map.roundconfig import ConfigError, load_maps_config

from .test_roundconfig import GOOD, write

DAY = dt.date(2026, 12, 7)
# position:          1234567890
WITH_159Y = "MKAILVVLLY" + "Y".rjust(149, "A")  # 159 Y
WITHOUT = "MKAILVVLLY" + "F".rjust(149, "A")  # 159 F
NAMES = ("A(H9N9)/EXAMPLETOWN/1/2026", "A(H9N9)/EXAMPLETOWN/2/2026", "A(H9N9)/EXAMPLETOWN/3/2026")


def _chart() -> Chart:
    antigens = [Antigen(n, passage="MDCK1") for n in NAMES]
    n = len(antigens)
    return Chart(info={}, antigens=antigens, sera=[], titres=Titres(empty_table(n, 0), []),
                 projections=[Projection(np.zeros((n, 2)))])  # fmt: skip


def _sequences(*aa: str | None | tuple[str, ...]) -> ChartSequences:
    """One PointSequence per antigen: a sequence, a tuple of tie candidates, or no sequence."""
    points = tuple(
        PointSequence(None, None, None, "tie", "tie", a) if isinstance(a, tuple)
        else PointSequence("EPI_X", None, a, "") if a is not None
        else PointSequence(None, None, None, "no sequence")
        for a in aa
    )  # fmt: skip
    return ChartSequences(AA_NUMBERING, points, (), {"antigens": {}, "sera": {}})


def _cfg(*hides: HideConfig) -> MapConfig:
    return MapConfig("example-lab", "clades", layout_stand_in=Path("x.ace"), hides=hides)


def test_predicate_hides_the_sequenced_points_that_carry_it() -> None:
    rule = HideConfig("159Y", "r", DAY, substitutions=("159Y",), no_sequence="keep")
    out = apply_hides(_chart(), _cfg(rule), _sequences(WITH_159Y, WITHOUT, WITH_159Y))
    assert out.hidden == {0: "159Y", 2: "159Y"}
    one = out.reports[0]
    assert one["tested"] == 3
    assert one["hidden_by_sequence"] == 2
    assert one["no_sequence_points"] == 0
    assert one["numbering"] == AA_NUMBERING
    assert one["substitutions"] == ["159Y"]


def test_several_substitutions_are_one_group_not_a_union() -> None:
    """``["159Y", "10Y"]`` is 159Y AND 10Y: one rule describes one group."""
    both, only_159 = WITH_159Y, "MKAILVVLLF" + "Y".rjust(149, "A")
    rule = HideConfig("two", "r", DAY, substitutions=("159Y", "10Y"), no_sequence="keep")
    out = apply_hides(_chart(), _cfg(rule), _sequences(both, only_159, WITHOUT))
    assert out.hidden == {0: "two"}
    assert out.reports[0]["hidden_by_sequence"] == 1


def test_no_sequence_keep_draws_them_and_counts_them() -> None:
    rule = HideConfig("159Y", "r", DAY, substitutions=("159Y",), no_sequence="keep")
    out = apply_hides(_chart(), _cfg(rule), _sequences(WITH_159Y, None, None))
    assert out.hidden == {0: "159Y"}
    assert out.reports[0]["tested"] == 1
    assert out.reports[0]["no_sequence_points"] == 2


def test_no_sequence_error_refuses_the_build_and_says_how_many() -> None:
    rule = HideConfig("159Y", "r", DAY, substitutions=("159Y",), no_sequence="error")
    with pytest.raises(BuildError, match="2 antigen"):
        apply_hides(_chart(), _cfg(rule), _sequences(WITH_159Y, None, None))


def test_no_sequence_designations_uses_the_list_for_those_points_only() -> None:
    """The list is the authority where af has no sequence; where it has one, the list is counted
    as confirming the predicate, not applied again."""
    rule = HideConfig(
        "159Y", "r", DAY, designations=(f"{NAMES[0]} MDCK1", f"{NAMES[1]} MDCK1"),
        substitutions=("159Y",), no_sequence="designations",
    )  # fmt: skip
    out = apply_hides(_chart(), _cfg(rule), _sequences(WITH_159Y, None, WITHOUT))
    assert out.hidden == {0: "159Y", 1: "159Y"}  # 0 by sequence, 1 from the list
    one = out.reports[0]
    assert one["hidden_by_sequence"] == 1
    assert one["hidden_from_list"] == 1
    assert one["list_confirmed"] == 1  # NAMES[0], hidden both ways
    assert one["list_contradicted"] == 0


def test_a_list_that_contradicts_the_sequences_is_an_error() -> None:
    """A listed virus af HAS a sequence for, which the predicate does not hide: the two sources
    disagree, and a person must say which is right."""
    rule = HideConfig(
        "159Y", "r", DAY, designations=(f"{NAMES[1]} MDCK1",),
        substitutions=("159Y",), no_sequence="designations",
    )  # fmt: skip
    with pytest.raises(BuildError, match="disagree"):
        apply_hides(_chart(), _cfg(rule), _sequences(WITH_159Y, WITHOUT, WITHOUT))


def test_a_sequence_hide_without_the_join_is_refused() -> None:
    rule = HideConfig("159Y", "r", DAY, substitutions=("159Y",), no_sequence="keep")
    with pytest.raises(BuildError, match="store colouring"):
        apply_hides(_chart(), _cfg(rule), None)


def test_a_sequence_too_short_is_counted_apart_not_read_as_a_miss() -> None:
    rule = HideConfig("159Y", "r", DAY, substitutions=("159Y",), no_sequence="keep")
    out = apply_hides(_chart(), _cfg(rule), _sequences(WITH_159Y, "MKAILVVLLY", WITHOUT))
    assert out.hidden == {0: "159Y"}
    assert out.reports[0]["sequence_too_short"] == 1
    assert out.reports[0]["tested"] == 2


def test_a_join_of_the_wrong_length_is_refused() -> None:
    rule = HideConfig("159Y", "r", DAY, substitutions=("159Y",), no_sequence="keep")
    with pytest.raises(BuildError, match="the chart 3"):
        apply_hides(_chart(), _cfg(rule), _sequences(WITH_159Y))


# ----------------------------------------------------------------- the config

HIDE = """
  [[maps.hides]]
  name = "by sequence"
  reason = "Sarah, Q488"
  decided = 2026-12-07
"""


def _load(tmp_path: Path, rule: str):
    """GOOD with one more hide rule on its only map."""
    return load_maps_config(write(tmp_path, GOOD + HIDE + rule))


def test_config_reads_substitutions_and_the_no_sequence_choice(tmp_path: Path) -> None:
    config, _ = _load(tmp_path, '  substitutions = ["159Y", "135T"]\n  no_sequence = "keep"\n')
    rule = config.maps[0].hides[-1]
    assert rule.substitutions == ("159Y", "135T")
    assert rule.no_sequence == "keep"
    assert rule.load_substitutions() == ((135, "T"), (159, "Y"))


def test_config_refuses_a_substitution_it_cannot_read(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="159Y"):
        _load(tmp_path, '  substitutions = ["Y159"]\n  no_sequence = "keep"\n')


def test_config_refuses_an_unknown_no_sequence_choice(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="no_sequence"):
        _load(tmp_path, '  substitutions = ["159Y"]\n  no_sequence = "ignore"\n')


def test_config_refuses_no_sequence_without_substitutions(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="no substitutions"):
        _load(tmp_path, '  designations = ["ONE"]\n  no_sequence = "error"\n')


def test_config_refuses_a_list_beside_a_predicate_unless_it_says_so(tmp_path: Path) -> None:
    """Silent inheritance (Q222 a): a list beside a predicate must say which points it speaks
    for."""
    with pytest.raises(ConfigError, match="no_sequence"):
        _load(
            tmp_path,
            '  substitutions = ["159Y"]\n  designations = ["ONE"]\n  no_sequence = "keep"\n',
        )
    config, _ = _load(
        tmp_path,
        '  substitutions = ["159Y"]\n  designations = ["ONE"]\n  no_sequence = "designations"\n',
    )
    assert config.maps[0].hides[-1].no_sequence == "designations"


def test_config_refuses_the_designations_fallback_with_no_list(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="has none"):
        _load(tmp_path, '  substitutions = ["159Y"]\n  no_sequence = "designations"\n')


def test_a_tie_whose_candidates_agree_is_judged_without_choosing_a_record() -> None:
    """02's join answers a tie from its candidates where they agree, so the point is hidden on
    evidence rather than skipped (143 of 143 December ties agree at their position)."""
    rule = HideConfig("159Y", "r", DAY, substitutions=("159Y",), no_sequence="keep")
    out = apply_hides(_chart(), _cfg(rule), _sequences((WITH_159Y, WITH_159Y), WITHOUT, None))
    report = out.reports[0]
    assert sorted(out.hidden) == [0]
    assert report["tested"] == 2
    assert report["hidden_by_sequence"] == 1
    assert report["judged_on_agreeing_candidates"] == 1
    assert report["sequence_disputed"] == 0
    assert report["no_sequence_points"] == 1


def test_a_tie_whose_candidates_disagree_is_counted_apart_and_left_drawn() -> None:
    """Nothing in the join decides such a point, and nothing here guesses: it is neither hidden
    nor counted as tested, and it is reported, so a person can see there is a question."""
    rule = HideConfig("159Y", "r", DAY, substitutions=("159Y",), no_sequence="keep")
    out = apply_hides(_chart(), _cfg(rule), _sequences((WITH_159Y, WITHOUT), WITH_159Y, WITHOUT))
    report = out.reports[0]
    assert sorted(out.hidden) == [1]
    assert report["tested"] == 2
    assert report["sequence_disputed"] == 1
    assert report["judged_on_agreeing_candidates"] == 0
    assert report["no_sequence_points"] == 0


def test_a_point_both_disputed_and_short_is_counted_once_as_disputed() -> None:
    """One point, one count, and the disagreement is the count a person has to settle."""
    rule = HideConfig("159Y 300A", "r", DAY, substitutions=("159Y", "300A"), no_sequence="keep")
    # The candidates disagree at 159 and neither protein reaches 300; the two plain points
    # answer both positions, so the counts cannot be read off the lengths alone.
    long_f = WITHOUT + "A" * (300 - len(WITHOUT))
    out = apply_hides(_chart(), _cfg(rule), _sequences((WITH_159Y, WITHOUT), long_f, long_f))
    report = out.reports[0]
    assert out.hidden == {}
    assert report["sequence_disputed"] == 1
    assert report["sequence_too_short"] == 0
    assert report["tested"] == 2


def test_a_tie_is_not_a_no_sequence_point_for_the_error_choice() -> None:
    """no_sequence = "error" counts the points af knows nothing about. A tie its candidates
    answer is not one of them, so the build is not refused on its account."""
    rule = HideConfig("159Y", "r", DAY, substitutions=("159Y",), no_sequence="error")
    out = apply_hides(_chart(), _cfg(rule), _sequences((WITH_159Y, WITH_159Y), WITHOUT, WITHOUT))
    assert out.reports[0]["no_sequence_points"] == 0
    assert sorted(out.hidden) == [0]


def test_config_refuses_a_predicate_that_does_not_say_what_to_do_with_no_sequence(
    tmp_path: Path,
) -> None:
    """Design rule 4: the choice decides which viruses the page shows, so a hide by sequence
    states it. "keep" is a legitimate answer; it has to be written down."""
    with pytest.raises(ConfigError, match="must say no_sequence"):
        _load(tmp_path, '  substitutions = ["159Y"]\n')


def test_a_predicate_rule_cannot_be_built_in_code_without_the_choice_either() -> None:
    """The same rule in the dataclass, so no caller gets a default by leaving it out."""
    with pytest.raises(ValueError, match="must say no_sequence"):
        HideConfig("159Y", "r", DAY, substitutions=("159Y",))
