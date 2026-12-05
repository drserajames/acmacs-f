"""ae's passage ladder (af.seq.matching.ae_rank_ladder): one copy, read two ways by its callers."""

from __future__ import annotations

from pathlib import Path

import pytest

from af.map.colouring import serum_record_rank
from af.seq import matching as M
from af.seq.passage_match import PassageMatcher
from af.tables.rules import Rules

from ..tables.synthetic_rules import write_rules


@pytest.mark.parametrize(
    ("identical", "mine", "theirs", "same_egg", "rank"),
    [
        (True, ("E", "3"), ("E", "3"), True, 0),
        (False, ("E", "3"), ("E", "3"), True, 10),
        (False, ("E", "3"), ("E", "2"), True, 20),
        (False, ("MDCK", "1"), ("SIAT", "1"), True, 50),
        (False, ("MDCK", "1"), ("E", "1"), False, 90),
        (False, None, ("E", "1"), True, 50),  # no last step: only the egg test is left
    ],
)
def test_the_ladder(identical, mine, theirs, same_egg, rank) -> None:
    assert M.ae_rank_ladder(identical, mine, theirs, same_egg) == rank


def Cand(passage: str, passage_class: str) -> M.Candidate:  # noqa: N802 - reads as the record
    name = "A/EXAMPLETOWN/7/2024"
    return M.Candidate("EPI_ISL_1", "EPI1", "h3", name, passage, passage_class, "a")


def test_antigen_ties_read_raw_steps_and_whole_history_classes() -> None:
    # raw steps: GISAID's C1 is not MDCK1 to an antigen tie, so only the class test is left
    assert M.ae_passage_rank("MDCK1", M.CELL, Cand("C1", M.CELL)) == 50
    assert M.ae_passage_rank("E3E2", M.EGG, Cand("E3/E2", M.EGG)) == 0  # separators ignored
    assert M.ae_passage_rank("", M.EGG, Cand("E3", M.EGG)) == 90


def test_sera_read_canonical_passages(tmp_path: Path) -> None:
    passages = PassageMatcher(Rules(write_rules(tmp_path / "rules")).passage_tokens)
    # canonical: GISAID's C1 IS MDCK1 to a serum's record, as to ae
    assert serum_record_rank("MDCK1", "C1", passages) == 0
    assert serum_record_rank("E5", "E3", passages) == 20
    assert serum_record_rank("", "E3", passages) == 90
