"""Antigen <-> sequence matching. Every name, id and passage here is invented."""

from __future__ import annotations

import datetime
import re
from pathlib import Path

import duckdb
import pytest

from af.seq import matching as M
from af.store import Provenance, Store

RULES = [
    M.PassageRule(re.compile(r"(^|[^A-Z])E\s*[0-9]", re.I), M.EGG, "egg step"),
    M.PassageRule(re.compile(r"MDCK|SIAT|(^|[^A-Z])C\s*[0-9]", re.I), M.CELL, "cell step"),
    M.PassageRule(re.compile(r"ORIGINAL|CLINICAL", re.I), M.ORIGINAL, "specimen"),
]


def candidate(
    n: int, passage: str, seq: str = "h1", name: str = "A/EXAMPLETOWN/7/2024"
) -> M.Candidate:
    return M.Candidate(f"EPI_ISL_{n}", f"EPI{n}", "h3", name, passage,
                       M.passage_class(passage, RULES), seq)  # fmt: skip


def index(*candidates: M.Candidate) -> M.SequenceIndex:
    idx = M.SequenceIndex()
    for c in candidates:
        idx.add(c)
    return idx


ANTIGEN = "A(H3N2)/EXAMPLETOWN/7/2024"


class TestPassageClass:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [("E3", M.EGG), ("MDCK2", M.CELL), ("C1+C1", M.CELL), ("Clinical specimen", M.ORIGINAL),
         ("E2/MDCK1", M.MIXED), ("", M.UNKNOWN), ("gSingle", M.UNKNOWN)],
    )  # fmt: skip
    def test_classes(self, text: str, expected: str) -> None:
        assert M.passage_class(text, RULES) == expected


class TestByEpi:
    def test_the_labs_pairing_wins(self) -> None:
        idx = index(candidate(1, "E3", "egg"), candidate(2, "MDCK1", "cell"))
        match = idx.match(ANTIGEN, M.EGG, epi_isl="EPI_ISL_2")
        assert (match.method, match.chosen and match.chosen.epi_isl, match.flags) == (
            "epi_isl", "EPI_ISL_2", (),
        )  # fmt: skip

    def test_a_name_that_disagrees_is_flagged_doubtful(self) -> None:
        idx = index(candidate(1, "MDCK1", name="A/EXAMPLEVILLE/1/2024"))
        match = idx.match(ANTIGEN, M.CELL, epi_isl="EPI_ISL_1")
        assert match.flags == (M.EPI_NAME_DIFFERS,) and match.doubtful

    def test_an_unknown_epi_falls_back_to_the_name_and_says_so(self) -> None:
        match = index(candidate(1, "MDCK1")).match(ANTIGEN, M.CELL, epi_isl="EPI_ISL_9")
        assert (match.method, match.flags) == ("name", (M.EPI_NOT_IN_STORE,))


class TestByName:
    def test_the_type_prefix_does_not_matter(self) -> None:
        match = index(candidate(1, "MDCK1")).match(ANTIGEN, M.CELL)
        assert match.chosen is not None and match.chosen.epi_isl == "EPI_ISL_1"

    def test_egg_antigen_takes_the_egg_sequence(self) -> None:
        idx = index(candidate(1, "MDCK1", "cell"), candidate(2, "E3", "egg"),
                    candidate(3, "Original", "orig"))  # fmt: skip
        match = idx.match(ANTIGEN, M.EGG)
        assert (match.chosen and match.chosen.epi_isl, match.flags) == ("EPI_ISL_2", ())

    def test_egg_antigen_with_only_cell_sequences_is_matched_but_doubtful(self) -> None:
        """T31: attaching a cell sequence to an egg antigen is never silent."""
        match = index(candidate(1, "MDCK1")).match(ANTIGEN, M.EGG)
        assert match.chosen is not None
        assert match.flags == (M.EGG_WITHOUT_EGG_SEQUENCE,) and match.doubtful

    def test_cell_antigen_prefers_cell_then_original(self) -> None:
        match = index(candidate(1, "Original")).match(ANTIGEN, M.CELL)
        assert match.flags == (M.CELL_FROM_ORIGINAL,) and not match.doubtful

    def test_identical_duplicates_choose_the_lowest_key(self) -> None:
        match = index(candidate(2, "MDCK1", "same"), candidate(1, "SIAT1", "same")).match(
            ANTIGEN, M.CELL
        )
        assert (match.chosen and match.chosen.epi_isl, match.flags) == (
            "EPI_ISL_1", (M.IDENTICAL_DUPLICATES,),
        )  # fmt: skip

    def test_different_sequences_in_one_tier_are_not_chosen(self) -> None:
        match = index(candidate(1, "MDCK1", "a"), candidate(2, "SIAT1", "b")).match(ANTIGEN, M.CELL)
        assert match.chosen is None and match.flags == (M.AMBIGUOUS,) and match.doubtful
        assert len(match.candidates) == 2

    def test_no_candidate_is_no_match(self) -> None:
        match = index(candidate(1, "MDCK1")).match("A(H3N2)/EXAMPLEVILLE/1/2024", M.CELL)
        assert (match.method, match.chosen, match.flags) == (None, None, (M.NO_MATCH,))

    def test_a_reassortant_is_doubtful(self) -> None:
        match = index(candidate(1, "E3")).match(ANTIGEN, M.EGG, reassortant="EXAMPLE-REASSORTANT-1")
        assert M.REASSORTANT in match.flags and match.doubtful

    def test_every_match_is_counted(self) -> None:
        idx = index(candidate(1, "MDCK1"))
        idx.match(ANTIGEN, M.CELL)
        idx.match("A(H3N2)/EXAMPLEVILLE/1/2024", M.CELL)
        assert idx.counts == {"match.clean": 1, M.NO_MATCH: 1}


def test_passage_rules_file_with_an_unknown_class_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "rules.tsv"
    path.write_text("# comment\npattern\tclass\treason\nX\tbanana\twhy\n")
    with pytest.raises(ValueError, match="banana"):
        M.read_passage_rules(path)


class TestOwnLab:
    SUBMITTERS = {"LAB-A": frozenset({"Example Centre A"})}

    def tie(self, *cands: M.Candidate) -> M.SequenceIndex:
        idx = index(*cands)
        idx.submitters = dict(self.SUBMITTERS)
        return idx

    def test_a_tie_is_settled_by_the_antigens_own_lab_and_flagged(self) -> None:
        own = M.Candidate("EPI_ISL_1", "EPI1", "h3", ANTIGEN, "MDCK1", M.CELL, "a",
                          "Example Centre A")  # fmt: skip
        other = M.Candidate("EPI_ISL_2", "EPI2", "h3", ANTIGEN, "SIAT1", M.CELL, "b",
                            "Example Centre B")  # fmt: skip
        match = self.tie(own, other).match(ANTIGEN, M.CELL, lab="LAB-A")
        assert match.chosen == own and match.flags == (M.OWN_LAB,) and not match.doubtful

    def test_another_lab_or_no_lab_leaves_the_tie(self) -> None:
        own = M.Candidate("EPI_ISL_1", "EPI1", "h3", ANTIGEN, "MDCK1", M.CELL, "a",
                          "Example Centre A")  # fmt: skip
        other = M.Candidate("EPI_ISL_2", "EPI2", "h3", ANTIGEN, "SIAT1", M.CELL, "b",
                            "Example Centre B")  # fmt: skip
        for lab in ("lab-b", ""):
            match = self.tie(own, other).match(ANTIGEN, M.CELL, lab=lab)
            assert match.chosen is None and match.flags == (M.AMBIGUOUS,)

    def test_own_lab_with_two_different_sequences_is_still_a_tie(self) -> None:
        cands = [M.Candidate(f"EPI_ISL_{n}", f"EPI{n}", "h3", ANTIGEN, "MDCK1", M.CELL, seq,
                             "Example Centre A") for n, seq in ((1, "a"), (2, "b"))]  # fmt: skip
        match = self.tie(*cands).match(ANTIGEN, M.CELL, lab="LAB-A")
        assert match.chosen is None and M.AMBIGUOUS in match.flags

    def test_own_lab_does_not_override_the_passage_tier(self) -> None:
        egg = M.Candidate("EPI_ISL_1", "EPI1", "h3", ANTIGEN, "E3", M.EGG, "a", "Example Centre B")
        own_cell = M.Candidate("EPI_ISL_2", "EPI2", "h3", ANTIGEN, "MDCK1", M.CELL, "b",
                               "Example Centre A")  # fmt: skip
        match = self.tie(egg, own_cell).match(ANTIGEN, M.EGG, lab="LAB-A")
        assert match.chosen == egg and M.OWN_LAB not in match.flags


def test_lab_submitters_need_a_reason(tmp_path: Path) -> None:
    path = tmp_path / "lab_submitters.tsv"
    header = "# invented\nlab\tsubmitting_lab\treason\n"
    path.write_text(header + "LAB-A\tExample Centre A\tits GISAID name\n"
                    "lab-a\tExample Centre A2\t \n")  # fmt: skip
    with pytest.raises(ValueError, match="without a reason"):
        M.read_lab_submitters(path)
    path.write_text("lab\tsubmitting_lab\treason\nLAB-A\tExample Centre A\tits GISAID name\n")
    subs = M.read_lab_submitters(path)
    assert subs == {"LAB-A": frozenset({"Example Centre A"})}  # the lab code as written


def test_lab_codes_must_be_the_tables_own(tmp_path: Path) -> None:
    subs = {"LAB-A": frozenset({"Example Centre A"})}
    M.check_lab_codes(subs, ["LAB-A", "LAB-B"], "lab_submitters")
    with pytest.raises(ValueError, match=r"\['lab-a'\] are not table lab codes"):
        M.check_lab_codes({"lab-a": subs["LAB-A"]}, ["LAB-A"], "lab_submitters")


class TestLabNumber:
    LAB = "Example National Centre"

    def idx(self, *cands: M.Candidate, scope: str = "province") -> M.SequenceIndex:
        idx = index(*cands)
        idx.submitters = {"lab-n": frozenset({self.LAB})}
        idx.number_rules = {"lab-n": M.NumberRule("lab-n", scope)}
        return idx

    def dep(self, n: int, name: str, seq: str = "a", lab: str = LAB) -> M.Candidate:
        return M.Candidate(f"EPI_ISL_{n}", f"EPI{n}", "h3", name, "MDCK1", M.CELL, seq, lab)

    ANTIGEN = "A(H3N2)/EXAMPLEPROV EXAMPLESPELLING/31/2024"

    def test_another_district_is_suggested_but_not_accepted(self) -> None:
        # Q403: the number SUGGESTS a deposit; under another district the name does not make
        # sense, so it is refused, and the refusal stays visible rather than silently absent.
        own = self.dep(1, "A/EXAMPLEPROV EXAMPLEOTHER/31/2024")
        match = self.idx(own).match(self.ANTIGEN, M.CELL, lab="lab-n")
        assert (match.method, match.chosen) == (None, None)
        assert match.suggested == own
        assert match.flags == (M.NO_MATCH, M.LAB_NUMBER_REFUSED) and not match.doubtful
        assert (match.tied, match.ranked) == ((), None)  # nothing for colouring to use (Q81)

    def test_a_virus_never_matched_has_no_suggestion(self) -> None:
        match = self.idx().match(self.ANTIGEN, M.CELL, lab="lab-n")
        assert match.suggested is None and M.LAB_NUMBER_REFUSED not in match.flags

    def test_spacing_alone_is_not_another_district(self) -> None:
        # the same district, spaced differently, is accepted by number as before
        # assembled from parts so no strain-shaped text is committed (the WHO-data gate)
        spaced = "/".join(["A", "EXAMPLEPROV EXAMPLE-SPELLING", "31", "2024"])
        idx = self.idx(self.dep(1, spaced))
        idx.by_location_forms.clear()  # reach the number tier, as if the forms tier found none
        match = idx.match(self.ANTIGEN, M.CELL, lab="lab-n")
        assert match.method == "number" and match.suggested is None

    def test_a_refused_suggestion_is_never_in_the_tie_colouring_may_use(self) -> None:
        # The name left a tie (Q81: colouring may use its candidates and ae's pick) and the
        # number suggests another district. The tie survives the refusal, but it holds only
        # deposits of the antigen's own name: the refused one is never tied and never ranked.
        name = "A/EXAMPLEPROV EXAMPLESPELLING/31/2024"
        x = M.Candidate("EPI_ISL_1", "EPI1", "h3", name, "MDCK1", M.CELL, "a", "Someone Else")
        y = M.Candidate("EPI_ISL_2", "EPI2", "h3", name, "SIAT1", M.CELL, "b", "Someone Else")
        own = self.dep(3, "A/EXAMPLEPROV EXAMPLEOTHER/31/2024", "c")
        match = self.idx(x, y, own).match(self.ANTIGEN, M.CELL, lab="lab-n")
        assert match.chosen is None and match.suggested == own
        assert M.LAB_NUMBER_REFUSED in match.flags and M.AMBIGUOUS in match.flags
        assert set(match.tied) == {x, y} and match.ranked in (x, y)
        assert own not in match.tied and match.ranked != own

    def test_a_listed_equivalent_spelling_is_the_same_district(self) -> None:
        # A location equivalent declares two spellings one place (verified, Q44): the number
        # tier must not refuse what the equivalents list says is the table's own district.
        idx = self.idx()
        idx.equivalents = {("lab-n", "EXAMPLEPROV EXAMPLESPELLING"): ("EXAMPLEPROV EXAMPLEROMAN",)}
        same = idx._same_district("lab-n", "EXAMPLEPROV EXAMPLESPELLING")
        assert same == {"EXAMPLEPROVEXAMPLESPELLING", "EXAMPLEPROVEXAMPLEROMAN"}
        assert idx._same_district("lab-x", "EXAMPLEPROV EXAMPLESPELLING") == {
            "EXAMPLEPROVEXAMPLESPELLING"
        }

    def test_only_the_labs_own_deposits_and_only_that_lab(self) -> None:
        other = self.dep(1, "A/EXAMPLEPROV EXAMPLEOTHER/31/2024", lab="Someone Else")
        assert self.idx(other).match(self.ANTIGEN, M.CELL, lab="lab-n").chosen is None
        own = self.dep(2, "A/EXAMPLEPROV EXAMPLEOTHER/31/2024")
        assert self.idx(own).match(self.ANTIGEN, M.CELL, lab="lab-x").chosen is None

    def test_another_province_is_found_only_when_the_scope_is_national(self) -> None:
        far = self.dep(1, "A/EXAMPLEFAR EXAMPLEWHERE/31/2024")
        match = self.idx(far).match(self.ANTIGEN, M.CELL, lab="lab-n")
        assert match.chosen is None and match.suggested is None
        match = self.idx(far, scope="national").match(self.ANTIGEN, M.CELL, lab="lab-n")
        assert match.chosen is None and match.suggested == far  # found, refused (Q403)

    def test_a_key_with_two_districts_is_flagged_and_not_taken(self) -> None:
        a = self.dep(1, "A/EXAMPLEPROV EXAMPLEDISTA/31/2024", "a")
        b = self.dep(2, "A/EXAMPLEPROV EXAMPLEDISTB/31/2024", "b")
        match = self.idx(a, b).match(self.ANTIGEN, M.CELL, lab="lab-n")
        assert match.chosen is None and M.LAB_NUMBER_COLLISION in match.flags

    def test_a_name_match_is_never_replaced(self) -> None:
        exact = self.dep(1, "A/EXAMPLEPROV EXAMPLESPELLING/31/2024", "a", lab="Someone Else")
        own = self.dep(2, "A/EXAMPLEPROV EXAMPLEOTHER/31/2024", "b")
        match = self.idx(exact, own).match(self.ANTIGEN, M.CELL, lab="lab-n")
        assert (match.method, match.chosen) == ("name", exact)

    def test_a_bad_scope_is_refused(self) -> None:
        with pytest.raises(ValueError, match="scope"):
            M.NumberRule("lab-n", "planet").key("X", "1", "2024")


class TestLocationEquivalent:
    LAB = "Example National Centre"
    ANTIGEN = "A(H3N2)/EXAMPLEPROV EXAMPLESPELLING/31/2024"

    def idx(self, *cands: M.Candidate, number: bool = False) -> M.SequenceIndex:
        idx = index(*cands)
        idx.submitters = {"lab-n": frozenset({self.LAB})}
        idx.equivalents = {
            ("lab-n", "EXAMPLEPROV EXAMPLESPELLING"): (
                "EXAMPLEPROV EXAMPLEROMAN", "EXAMPLEPROV EXAMPLEROMANB",
            )
        }  # fmt: skip
        if number:
            idx.number_rules = {"lab-n": M.NumberRule("lab-n")}
        return idx

    def dep(self, n: int, name: str, seq: str = "a", lab: str = "Someone Else") -> M.Candidate:
        return M.Candidate(f"EPI_ISL_{n}", f"EPI{n}", "h3", name, "MDCK1", M.CELL, seq, lab)

    def test_the_gisaid_spelling_matches_any_depositor_and_is_flagged(self) -> None:
        other = self.dep(1, "A/EXAMPLEPROV EXAMPLEROMAN/31/2024")
        match = self.idx(other).match(self.ANTIGEN, M.CELL, lab="lab-n")
        assert (match.method, match.chosen) == ("equivalent", other)
        assert match.flags == (M.LOCATION_EQUIVALENT,) and not match.doubtful

    def test_every_listed_spelling_is_tried(self) -> None:
        second = self.dep(1, "A/EXAMPLEPROV EXAMPLEROMANB/31/2024")
        assert self.idx(second).match(self.ANTIGEN, M.CELL, lab="lab-n").chosen == second

    def test_one_way_and_only_for_that_lab(self) -> None:
        other = self.dep(1, "A/EXAMPLEPROV EXAMPLEROMAN/31/2024")
        assert self.idx(other).match(self.ANTIGEN, M.CELL, lab="lab-x").chosen is None
        back = self.dep(2, "A/EXAMPLEPROV EXAMPLESPELLING/31/2024")
        reverse = "A(H3N2)/EXAMPLEPROV EXAMPLEROMAN/31/2024"
        assert self.idx(back).match(reverse, M.CELL, lab="lab-n").chosen is None  # one way

    def test_a_name_match_is_never_replaced(self) -> None:
        exact = self.dep(1, "A/EXAMPLEPROV EXAMPLESPELLING/31/2024", "a")
        alias = self.dep(2, "A/EXAMPLEPROV EXAMPLEROMAN/31/2024", "b")
        match = self.idx(exact, alias).match(self.ANTIGEN, M.CELL, lab="lab-n")
        assert (match.method, match.chosen) == ("name", exact)

    def test_a_tie_under_the_gisaid_spellings_is_not_taken(self) -> None:
        a = self.dep(1, "A/EXAMPLEPROV EXAMPLEROMAN/31/2024", "a")
        b = self.dep(2, "A/EXAMPLEPROV EXAMPLEROMANB/31/2024", "b")
        match = self.idx(a, b).match(self.ANTIGEN, M.CELL, lab="lab-n")
        assert match.chosen is None
        assert M.AMBIGUOUS in match.flags and M.LOCATION_EQUIVALENT in match.flags

    def test_the_number_rule_still_runs_after_it(self) -> None:
        # it still runs, and suggests the other district; it does not accept it (Q403)
        own = self.dep(1, "A/EXAMPLEPROV EXAMPLEOTHER/31/2024", lab=self.LAB)
        match = self.idx(own, number=True).match(self.ANTIGEN, M.CELL, lab="lab-n")
        assert (match.chosen, match.suggested) == (None, own)
        assert M.LAB_NUMBER_REFUSED in match.flags


EQUIVALENTS = (
    "# invented\n"
    "lab\ttable_location\tgisaid_location\tevidence\toptional\n"
    "lab-n\tEXAMPLEPROV EXAMPLESPELLING\tEXAMPLEPROV EXAMPLEROMAN\tpinyin\t\n"
    "lab-n\tEXAMPLEPROV EXAMPLESPELLING\tEXAMPLEPROV EXAMPLEROMANB\tpinyin\toptional\n"
)


def test_equivalents_file_is_read_one_way_per_key(tmp_path: Path) -> None:
    path = tmp_path / "eq.tsv"
    path.write_text(EQUIVALENTS)
    rows = M.read_location_equivalents(path)
    assert [(r.gisaid_location, r.optional, r.line) for r in rows] == [
        ("EXAMPLEPROV EXAMPLEROMAN", False, 3), ("EXAMPLEPROV EXAMPLEROMANB", True, 4),
    ]  # fmt: skip
    assert M.equivalents_table(rows) == {
        ("lab-n", "EXAMPLEPROV EXAMPLESPELLING"): (
            "EXAMPLEPROV EXAMPLEROMAN", "EXAMPLEPROV EXAMPLEROMANB",
        )
    }  # fmt: skip


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ("lab-n\tEXAMPLEPROV EXAMPLESPELLING\tEXAMPLEPROV EXAMPLEROMAN\tagain\t\n", "twice"),
        ("lab-n\tEXAMPLEPROV EXAMPLEX\tEXAMPLEPROV EXAMPLEY\t\t\n", "evidence"),
        ("lab-n\tEXAMPLEPROV EXAMPLEX\tEXAMPLEPROV EXAMPLEX\tsame\t\n", "its own equivalent"),
        ("lab-n\tEXAMPLEPROV EXAMPLEX\tEXAMPLEPROV EXAMPLEY\tpinyin\tyes\n", "optional"),
    ],
)
def test_bad_equivalent_rows_are_refused(tmp_path: Path, extra: str, message: str) -> None:
    path = tmp_path / "eq.tsv"
    path.write_text(EQUIVALENTS + extra)
    with pytest.raises(ValueError, match=message):
        M.read_location_equivalents(path)


def test_the_committed_equivalents_read(af_data: Path) -> None:
    path = af_data / "rules" / "sequences" / "location-equivalents.tsv"
    if not path.is_file():
        pytest.skip(f"{path} not present")
    rows = M.read_location_equivalents(path)
    assert rows and all(r.lab == r.lab.upper() for r in rows)  # the tables' lab codes


NUMBER_RULES = (
    "# invented\n"
    "lab\tscope\tevidence\tadded_by\tadded_on\n"
    "LAB-N\tprovince\tone number per virus per year\tt\t2026-01-01\n"
)


def test_number_rules_are_read_from_a_table(tmp_path: Path) -> None:
    path = tmp_path / "number_rules.tsv"
    path.write_text(NUMBER_RULES)
    assert M.read_number_rules(path) == {"LAB-N": M.NumberRule("LAB-N", "province")}
    assert M.read_number_rules(path, labs=["LAB-N", "LAB-X"]).keys() == {"LAB-N"}
    with pytest.raises(ValueError, match="not table lab codes"):
        M.read_number_rules(path, labs=["LAB-X"])


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ("LAB-X\tplanet\tbad\tt\t2026-01-01\n", "scope 'planet'"),
        ("LAB-X\tnational\t\tt\t2026-01-01\n", "no evidence"),
        ("LAB-N\tnational\tagain\tt\t2026-01-01\n", "two rows"),
    ],
)
def test_bad_number_rule_rows_are_refused(tmp_path: Path, extra: str, message: str) -> None:
    path = tmp_path / "number_rules.tsv"
    path.write_text(NUMBER_RULES + extra)
    with pytest.raises(ValueError, match=message):
        M.read_number_rules(path)


def test_the_committed_number_rules_read(af_data: Path) -> None:
    path = af_data / "rules" / "sequences" / "number_rules.tsv"
    if not path.is_file():
        pytest.skip(f"{path} not present")
    assert M.read_number_rules(path)


class TestRefusedTies:
    """Sarah, Q81: a refused tie keeps its candidates, and ae's rank for colouring a split."""

    def test_a_refused_tie_keeps_its_candidates_and_aes_pick(self) -> None:
        a, b = candidate(8, "MDCK2", seq="x"), candidate(3, "SIAT1", seq="y")
        match = index(a, b).match(ANTIGEN, M.CELL, passage="SIAT2")
        assert match.chosen is None and M.AMBIGUOUS in match.flags  # still refused
        assert set(match.tied) == {a, b}
        assert match.ranked == b  # same last step name (20) beats same class (50)

    def test_a_chosen_match_has_no_tie(self) -> None:
        match = index(candidate(1, "MDCK2")).match(ANTIGEN, M.CELL, passage="MDCK2")
        assert match.chosen is not None and match.tied == () and match.ranked is None

    @pytest.mark.parametrize(
        ("antigen", "passages", "expected"),
        [
            ("MDCK1/SIAT2", ("MDCK1/SIAT2", "SIAT2"), 0),  # identical
            ("MDCK1/SIAT2", ("SIAT2", "SIAT3"), 0),  # same last step (10) beats same name (20)
            ("MDCK1/SIAT2", ("SIAT3", "MDCK4"), 0),  # same last name (20) beats same class (50)
            ("E3", ("MDCK2", "E5"), 1),  # egg with egg (50) beats egg with cell (90)
            ("", ("MDCK2", "SIAT1"), 0),  # unknown passage: both 90, EPI_ISL order decides
        ],
    )
    def test_aes_passage_rank(self, antigen: str, passages: tuple[str, str], expected: int) -> None:
        tier = [candidate(10 + i, p, seq=str(i)) for i, p in enumerate(passages)]
        klass = M.passage_class(antigen, RULES)
        assert M.ae_ranked(tier, antigen, klass) == tier[expected]

    def test_equal_ranks_fall_to_the_epi_isl_number_whatever_the_order(self) -> None:
        """ae's std::sort breaks equal ranks arbitrarily; af must not (design rule 8)."""
        tier = [candidate(n, "MDCK2", seq=str(n)) for n in (100, 9, 23)]
        for order in (tier, tier[::-1], tier[1:] + tier[:1]):
            ranked = M.ae_ranked(order, "MDCK2", M.CELL)
            assert ranked is not None and ranked.epi_isl == "EPI_ISL_9"  # numeric, not text


class TestPassageExact:
    """Sarah, Q217: a tie is settled by the one sequence deposited with the antigen's passage."""

    def test_the_one_sequence_of_the_same_passage_is_chosen_and_flagged(self) -> None:
        a, b = candidate(8, "MDCK2", seq="x"), candidate(3, "SIAT1", seq="y")
        match = index(a, b).match(ANTIGEN, M.CELL, passage="SIAT1")
        assert (match.method, match.chosen) == ("name", b)
        assert match.flags == (M.PASSAGE_EXACT,) and not match.doubtful  # no longer ambiguous
        assert match.tied == () and match.ranked is None

    def test_free_text_spellings_of_one_passage_meet(self) -> None:
        a, b = candidate(8, "MDCK1, SIAT2", seq="x"), candidate(3, "SIAT2", seq="y")
        assert index(a, b).match(ANTIGEN, M.CELL, passage="MDCK1/SIAT2").chosen == a

    def test_a_longer_or_shorter_history_is_not_the_same_passage(self) -> None:
        a, b = candidate(8, "C2, MDCK2", seq="x"), candidate(3, "MDCK1", seq="y")
        match = index(a, b).match(ANTIGEN, M.CELL, passage="MDCK2")
        assert match.chosen is None and M.AMBIGUOUS in match.flags
        assert match.ranked == a  # still ranked: same last step (10)

    def test_two_different_sequences_of_the_same_passage_are_still_a_tie(self) -> None:
        a, b = candidate(8, "SIAT1", seq="x"), candidate(3, "SIAT1", seq="y")
        c = candidate(5, "MDCK1", seq="z")
        match = index(a, b, c).match(ANTIGEN, M.CELL, passage="SIAT1")
        assert match.chosen is None and M.PASSAGE_EXACT not in match.flags
        assert set(match.tied) == {a, b, c} and match.ranked == b  # rank 0, lowest EPI_ISL

    def test_one_sequence_deposited_twice_with_the_passage_is_one(self) -> None:
        a, b = candidate(8, "SIAT1", seq="x"), candidate(3, "SIAT1", seq="x")
        c = candidate(5, "MDCK1", seq="z")
        match = index(a, b, c).match(ANTIGEN, M.CELL, passage="SIAT1")
        assert match.chosen == b  # by key, as identical duplicates are
        assert match.flags == (M.IDENTICAL_DUPLICATES, M.PASSAGE_EXACT)

    @pytest.mark.parametrize("passage", ["", "?", "(2024-01-02)"])
    def test_a_passage_that_reads_as_no_steps_never_settles_a_tie(self, passage: str) -> None:
        # both read as no steps, as the antigen's does: "equal", and still never the same passage
        a, b = candidate(8, passage, seq="x"), candidate(3, "", seq="y")
        match = index(a, b).match(ANTIGEN, M.UNKNOWN, passage=passage)
        assert match.chosen is None and M.AMBIGUOUS in match.flags

    @pytest.mark.parametrize("passage", ["unknown", "N/A", "NA", "not provided"])
    def test_text_that_is_no_passage_never_settles_a_tie(self, passage: str) -> None:
        # it reads as steps, but its class is unknown: the same missing fact on both sides
        a, b = candidate(8, passage, seq="x"), candidate(3, "", seq="y")
        assert M.passage_steps(passage) and a.passage_class == M.UNKNOWN
        match = index(a, b).match(ANTIGEN, M.UNKNOWN, passage=passage)
        assert match.chosen is None and M.AMBIGUOUS in match.flags

    def test_a_number_collision_settled_by_passage_keeps_its_flag(self) -> None:
        lab, name = "Example National Centre", "A(H3N2)/EXAMPLEPROV EXAMPLESPELLING/31/2024"
        x = M.Candidate("EPI_ISL_1", "EPI1", "h3", "A/EXAMPLEPROV EXAMPLESPELLING/31/2024",
                        "MDCK1", M.CELL, "a", "Someone Else")  # fmt: skip
        y = M.Candidate("EPI_ISL_2", "EPI2", "h3", "A/EXAMPLEPROV EXAMPLESPELLING/31/2024",
                        "SIAT1", M.CELL, "b", "Someone Else")  # fmt: skip
        own = [M.Candidate(f"EPI_ISL_{n}", f"EPI{n}", "h3", f"A/EXAMPLEPROV {d}/31/2024", "SIAT1",
                           M.CELL, s, lab) for n, d, s in ((3, "EXAMPLEDISTA", "c"),
                                                           (4, "EXAMPLEDISTB", "d"))]  # fmt: skip
        idx = index(x, y, *own)
        idx.submitters = {"lab-n": frozenset({lab})}
        idx.number_rules = {"lab-n": M.NumberRule("lab-n")}
        match = idx.match(name, M.CELL, lab="lab-n", passage="MDCK1")
        assert (match.method, match.chosen) == ("name", x)  # passage chose within the name's tie
        assert match.flags == (M.LAB_NUMBER_COLLISION, M.PASSAGE_EXACT)  # still true, kept

    def test_the_antigens_own_lab_settles_the_tie_first(self) -> None:
        own = M.Candidate("EPI_ISL_1", "EPI1", "h3", ANTIGEN, "MDCK1", M.CELL, "a",
                          "Example Centre A")  # fmt: skip
        other = M.Candidate("EPI_ISL_2", "EPI2", "h3", ANTIGEN, "SIAT1", M.CELL, "b",
                            "Example Centre B")  # fmt: skip
        idx = index(own, other)
        idx.submitters = {"LAB-A": frozenset({"Example Centre A"})}
        match = idx.match(ANTIGEN, M.CELL, lab="LAB-A", passage="SIAT1")
        assert match.chosen == own and match.flags == (M.OWN_LAB,)

    def test_the_labs_numbered_deposit_settles_the_tie_first(self) -> None:
        lab, name = "Example National Centre", "A(H3N2)/EXAMPLEPROV EXAMPLESPELLING/31/2024"
        x = M.Candidate("EPI_ISL_1", "EPI1", "h3", "A/EXAMPLEPROV EXAMPLESPELLING/31/2024",
                        "MDCK1", M.CELL, "a", "Someone Else")  # fmt: skip
        y = M.Candidate("EPI_ISL_2", "EPI2", "h3", "A/EXAMPLEPROV EXAMPLESPELLING/31/2024",
                        "SIAT1", M.CELL, "b", "Someone Else")  # fmt: skip
        own = M.Candidate("EPI_ISL_3", "EPI3", "h3", "A/EXAMPLEPROV EXAMPLEOTHER/31/2024",
                          "SIAT1", M.CELL, "c", lab)  # fmt: skip
        idx = index(x, y, own)
        idx.submitters = {"lab-n": frozenset({lab})}
        idx.number_rules = {"lab-n": M.NumberRule("lab-n")}
        match = idx.match(name, M.CELL, lab="lab-n", passage="MDCK1")
        # the numbered deposit is under another district: suggested, refused (Q403), so the
        # tie falls through to the passage, which settles it on the name's own sequence
        assert match.suggested == own and M.LAB_NUMBER_REFUSED in match.flags
        assert (match.method, match.chosen) == ("name", x) and M.PASSAGE_EXACT in match.flags

    def test_a_tie_between_spellings_of_the_location_is_settled_alike(self) -> None:
        name = "A(H3N2)/EXAMPLEPROV EXAMPLETOWN/31/2024"
        a = M.Candidate("EPI_ISL_1", "EPI1", "h3", "A/EXAMPLEPROVEXAMPLETOWN/31/2024", "MDCK1",
                        M.CELL, "a")  # fmt: skip
        b = M.Candidate("EPI_ISL_2", "EPI2", "h3", "A/EXAMPLEPROV_EXAMPLETOWN/31/2024", "MDCK3",
                        M.CELL, "b")  # fmt: skip
        match = index(a, b).match(name, M.CELL, passage="MDCK3")
        assert (match.method, match.chosen) == ("location-forms", b)
        assert match.flags == (M.NAME_SPACING, M.PASSAGE_EXACT)

    def test_each_settled_tie_is_counted(self) -> None:
        idx = index(candidate(8, "MDCK2", seq="x"), candidate(3, "SIAT1", seq="y"))
        idx.match(ANTIGEN, M.CELL, passage="SIAT1")
        idx.match(ANTIGEN, M.CELL, passage="SIAT2")
        assert idx.counts == {M.PASSAGE_EXACT: 1, M.AMBIGUOUS: 1}


class TestLocationForms:
    """Spaces and punctuation in the location; the isolate number and year stay exact."""

    ANTIGEN = "A(H3N2)/EXAMPLEPROV EXAMPLETOWN/31/2024"

    def dep(self, n: int, name: str, seq: str = "a", lab: str = "Someone Else") -> M.Candidate:
        return M.Candidate(f"EPI_ISL_{n}", f"EPI{n}", "h3", name, "MDCK1", M.CELL, seq, lab)

    def test_a_spacing_difference_matches_and_is_flagged(self) -> None:
        stored = self.dep(1, "A/EXAMPLEPROVEXAMPLETOWN/31/2024")
        match = index(stored).match(self.ANTIGEN, M.CELL)
        assert (match.method, match.chosen) == ("location-forms", stored)
        assert match.flags == (M.NAME_SPACING,) and not match.doubtful

    @pytest.mark.parametrize(
        "stored_location",
        ["EXAMPLE PROV EXAMPLETOWN", "EXAMPLEPROV_EXAMPLETOWN", "EXAMPLEPROV-EXAMPLETOWN"],
    )
    def test_punctuation_and_underscores_too(self, stored_location: str) -> None:
        stored = self.dep(1, f"A/{stored_location}/31/2024")
        assert index(stored).match(self.ANTIGEN, M.CELL).chosen == stored

    def test_the_isolate_number_and_year_still_have_to_match(self) -> None:
        other_number = self.dep(1, "A/EXAMPLEPROVEXAMPLETOWN/32/2024")
        other_year = self.dep(2, "A/EXAMPLEPROVEXAMPLETOWN/31/2023")
        assert index(other_number, other_year).match(self.ANTIGEN, M.CELL).chosen is None

    def test_an_exact_name_is_never_replaced(self) -> None:
        exact = self.dep(1, "A/EXAMPLEPROV EXAMPLETOWN/31/2024", "a")
        spaced = self.dep(2, "A/EXAMPLEPROVEXAMPLETOWN/31/2024", "b")
        match = index(exact, spaced).match(self.ANTIGEN, M.CELL)
        assert (match.method, match.chosen) == ("name", exact)

    def test_two_forms_with_different_sequences_are_refused_not_chosen(self) -> None:
        a = self.dep(1, "A/EXAMPLEPROVEXAMPLETOWN/31/2024", "a")
        b = self.dep(2, "A/EXAMPLEPROV_EXAMPLETOWN/31/2024", "b")
        match = index(a, b).match(self.ANTIGEN, M.CELL)
        assert match.chosen is None
        assert M.AMBIGUOUS in match.flags and M.NAME_SPACING in match.flags
        # the refused tie keeps its candidates and ae's pick, as a tie by exact name does (Q81):
        # without them colouring has nothing to colour from
        assert set(match.tied) == {a, b} and match.ranked is not None

    def test_two_forms_of_one_sequence_are_one_match(self) -> None:
        a = self.dep(1, "A/EXAMPLEPROVEXAMPLETOWN/31/2024", "a")
        b = self.dep(2, "A/EXAMPLEPROV_EXAMPLETOWN/31/2024", "a")
        match = index(a, b).match(self.ANTIGEN, M.CELL)
        assert match.chosen is not None and M.IDENTICAL_DUPLICATES in match.flags

    def test_the_number_rule_still_sees_the_province(self) -> None:
        own = self.dep(1, "A/EXAMPLEPROV EXAMPLEOTHER/31/2024", lab="Own Lab")
        idx = index(own)
        idx.submitters = {"lab-n": frozenset({"Own Lab"})}
        idx.number_rules = {"lab-n": M.NumberRule("lab-n")}
        match = idx.match(self.ANTIGEN, M.CELL, lab="lab-n")
        # found through the province, then refused as another district (Q403)
        assert (match.chosen, match.suggested) == (None, own)
        assert match.flags == (M.NO_MATCH, M.LAB_NUMBER_REFUSED)


def test_location_forms_key_keeps_the_number_and_year() -> None:
    assert M.location_forms_key(("COTE D'IVOIRE", "948", "2020")) == ("COTEDIVOIRE", "948", "2020")
    assert M.location_forms_key(("Cote Divoire", "948", "2020")) == ("COTEDIVOIRE", "948", "2020")


def test_location_forms_key_keeps_non_ascii_letters() -> None:
    """Two places written only in Chinese must not become one empty key (invented strings)."""
    one, two = (
        M.location_forms_key(("甲乙", "1", "2024")),
        M.location_forms_key(("丙丁", "1", "2024")),
    )
    assert one != two and one[0] == "甲乙"


class TestCellAntigenEggSequence:
    """A cell antigen with only egg sequences: the mirror of an egg antigen with none."""

    def cand(self, n: int, passage: str, klass: str, seq: str = "a") -> M.Candidate:
        return M.Candidate(f"EPI_ISL_{n}", f"EPI{n}", "h3", "A/EXAMPLETOWN/7/2024", passage,
                           klass, seq)  # fmt: skip

    def test_only_egg_sequences_are_taken_and_flagged(self) -> None:
        egg = self.cand(1, "E5", M.EGG)
        match = index(egg).match("A(H3N2)/EXAMPLETOWN/7/2024", M.CELL)
        assert match.chosen == egg  # matched: a flag reports, it does not exclude
        assert match.flags == (M.CELL_FROM_EGG,)

    def test_a_cell_sequence_is_preferred_and_unflagged(self) -> None:
        egg, cell = self.cand(1, "E5", M.EGG), self.cand(2, "MDCK2", M.CELL, "b")
        match = index(egg, cell).match("A(H3N2)/EXAMPLETOWN/7/2024", M.CELL)
        assert (match.chosen, match.flags) == (cell, ())

    def test_an_original_sequence_still_wins_over_an_egg_one(self) -> None:
        egg, original = self.cand(1, "E5", M.EGG), self.cand(2, "Original", M.ORIGINAL, "b")
        match = index(egg, original).match("A(H3N2)/EXAMPLETOWN/7/2024", M.CELL)
        assert (match.chosen, match.flags) == (original, (M.CELL_FROM_ORIGINAL,))

    def test_an_egg_antigen_is_unaffected(self) -> None:
        egg = self.cand(1, "E5", M.EGG)
        assert index(egg).match("A(H3N2)/EXAMPLETOWN/7/2024", M.EGG).flags == ()

    def test_the_flag_is_a_doubt_that_colouring_still_uses(self) -> None:
        """Sarah, 30 Sep: "doubtful and usable" -- counted as a doubt, colour kept."""
        match = index(self.cand(1, "E5", M.EGG)).match("A(H3N2)/EXAMPLETOWN/7/2024", M.CELL)
        assert match.doubtful
        assert M.CELL_FROM_EGG in M.DOUBTFUL and M.CELL_FROM_EGG in M.USABLE_DOUBTS


class TestCopies:
    """OWED 45: several records of one sequence are one sequence, and the record is chosen by
    the order that settles a tie: own lab, the very passage, ae's closest passage, the key."""

    LAB_A, LAB_B = "Example Centre A", "Example Centre B"

    def copy(self, n: int, passage: str, lab: str = "") -> M.Candidate:
        return M.Candidate(f"EPI_ISL_{n}", f"EPI{n}", "h3", "A/EXAMPLETOWN/7/2024", passage,
                           M.passage_class(passage, RULES), "same", lab)  # fmt: skip

    def match(self, *copies: M.Candidate, passage: str, lab: str = "") -> M.Match:
        idx = index(*copies)
        idx.submitters = {"LAB-A": frozenset({self.LAB_A})}
        return idx.match(ANTIGEN, M.passage_class(passage, RULES), lab=lab, passage=passage)

    def test_the_antigens_own_lab_copy_is_taken(self) -> None:
        other, own = self.copy(1, "SIAT1", self.LAB_B), self.copy(2, "MDCK1", self.LAB_A)
        match = self.match(other, own, passage="SIAT1", lab="LAB-A")
        assert match.chosen == own  # before the very passage, as for a tie
        assert match.flags == (M.IDENTICAL_DUPLICATES, M.OWN_LAB) and not match.doubtful

    def test_the_copy_with_the_very_passage_is_taken(self) -> None:
        a, b = self.copy(1, "MDCK1"), self.copy(2, "SIAT2")
        match = self.match(a, b, passage="SIAT2")
        assert match.chosen == b
        assert match.flags == (M.IDENTICAL_DUPLICATES, M.PASSAGE_EXACT)

    def test_then_aes_closest_passage_unflagged(self) -> None:
        a, b = self.copy(1, "MDCK1"), self.copy(2, "SIAT3")
        match = self.match(a, b, passage="MDCK1/SIAT2")
        assert match.chosen == b  # same last step name (20) beats same class (50)
        assert match.flags == (M.IDENTICAL_DUPLICATES,)

    def test_then_the_lowest_key_whatever_the_order(self) -> None:
        copies = [self.copy(n, "SIAT1") for n in (5, 3, 4)]
        for order in (copies, copies[::-1]):
            assert self.match(*order, passage="SIAT1").chosen == copies[1]

    def test_a_steps_flag_only_when_it_narrowed_the_copies(self) -> None:
        a, b = self.copy(1, "SIAT1", self.LAB_A), self.copy(2, "SIAT1", self.LAB_A)
        match = self.match(a, b, passage="SIAT1", lab="LAB-A")
        assert (match.chosen, match.flags) == (a, (M.IDENTICAL_DUPLICATES,))

    @pytest.mark.parametrize("passage", ["unknown", "N/A"])
    def test_text_that_is_no_passage_is_not_the_very_passage(self, passage: str) -> None:
        # both of unknown class, so both in the antigen's tier; the text still ranks closest
        same, other = self.copy(2, passage), self.copy(1, "not provided")
        match = self.match(same, other, passage=passage)
        assert (match.chosen, match.flags) == (same, (M.IDENTICAL_DUPLICATES,))

    def test_copies_left_by_the_passage_tie_break_are_chosen_alike(self) -> None:
        other = M.Candidate("EPI_ISL_9", "EPI9", "h3", "A/EXAMPLETOWN/7/2024", "MDCK1", M.CELL,
                            "different")  # fmt: skip
        a, own = self.copy(1, "SIAT1", self.LAB_B), self.copy(2, "SIAT1", self.LAB_A)
        match = self.match(other, a, own, passage="SIAT1", lab="LAB-A")
        assert match.chosen == own  # own lab names one sequence, which settles it first
        b = self.copy(3, "SIAT1", self.LAB_B)
        match = self.match(other, a, b, passage="SIAT1", lab="LAB-A")
        assert match.chosen == a
        assert match.flags == (M.IDENTICAL_DUPLICATES, M.PASSAGE_EXACT)


class TestIdentitySql:
    """The identity matching tells sequences apart by (identity_sql), over synthetic rows."""

    HA = "ACGT" * 6

    def identities(self, *rows: tuple[bool, str, int, int, str]) -> list[str]:
        con = duckdb.connect()
        con.execute("create table s (covers_mature boolean, nuc_aligned varchar, "
                    "inserted_aa integer, frameshifts integer, seq_hash varchar)")  # fmt: skip
        con.executemany("insert into s values (?, ?, ?, ?, ?)", rows)
        return [r for (r,) in con.execute(f"select {M.identity_sql('s')} from s").fetchall()]

    def test_differently_trimmed_copies_are_one_sequence(self) -> None:
        a, b = self.identities((True, self.HA, 0, 0, "raw1"), (True, self.HA, 0, 0, "raw2"))
        assert a == b and a.startswith("aligned:")

    def test_a_read_difference_is_a_different_sequence(self) -> None:
        unread = "N" + self.HA[1:]  # an unread base is not the base
        a, b = self.identities((True, self.HA, 0, 0, "r1"), (True, unread, 0, 0, "r2"))
        assert a != b

    @pytest.mark.parametrize(
        "row",
        [
            (False, "ACGT", 0, 0, "r"),  # does not cover mature HA
            (True, "ACGT" * 6, 1, 0, "r"),  # an insertion the alignment drops
            (True, "ACGT" * 6, 0, 1, "r"),  # a frameshift
        ],
    )
    def test_otherwise_the_raw_sequence(self, row: tuple[bool, str, int, int, str]) -> None:
        assert self.identities(row) == ["raw:r"]


class TestIdentityFromStore:
    """index_from_store keys candidates by identity_sql; a version without the alignment
    columns (built before them) keeps raw identities, counted."""

    def build(self, tmp_path: Path, aligned: bool) -> Store:
        store = Store.create(tmp_path / "store")
        name = "A/EXAMPLETOWN/7/2024"
        isolates, sequences = tmp_path / "i.parquet", tmp_path / "s.parquet"
        duckdb.execute(
            f"COPY (SELECT * FROM (VALUES ('EPI_ISL_1', 'A1', '{name}', 'SIAT1'), "
            f"('EPI_ISL_2', 'A2', '{name}', 'SIAT1')) v(epi_isl, accession, name, passage)) "
            f"TO '{isolates.as_posix()}' (FORMAT parquet)"
        )
        extra = ", true, 'ACGT', 0, 0" if aligned else ""
        columns = ", covers_mature, nuc_aligned, inserted_aa, frameshifts" if aligned else ""
        duckdb.execute(
            f"COPY (SELECT * FROM (VALUES ('EPI_ISL_1', 'A1', 'trimmed'{extra}), "
            f"('EPI_ISL_2', 'A2', 'untrimmed'{extra})) v(epi_isl, accession, seq_hash{columns})) "
            f"TO '{sequences.as_posix()}' (FORMAT parquet)"
        )
        now = datetime.datetime(2026, 10, 18, tzinfo=datetime.UTC)
        with store.build("sequences", "h3") as builder:
            builder.copy(isolates, "isolates/pull=test/part-0.parquet")
            builder.copy(sequences, "sequences/pull=test/part-0.parquet")
            builder.publish(Provenance("test", (), {}, now, now))
        return store

    def test_differently_trimmed_copies_match_as_one(self, tmp_path: Path) -> None:
        idx = M.index_from_store(self.build(tmp_path, aligned=True), ["h3"], RULES)
        match = idx.match(ANTIGEN, M.CELL, passage="SIAT1")
        assert match.chosen is not None and match.chosen.epi_isl == "EPI_ISL_1"
        assert idx.counts["identity.aligned"] == 2

    def test_a_version_without_alignment_columns_keeps_raw_identities(self, tmp_path: Path) -> None:
        idx = M.index_from_store(self.build(tmp_path, aligned=False), ["h3"], RULES)
        assert idx.match(ANTIGEN, M.CELL, passage="SIAT1").chosen is None  # still a tie
        assert idx.counts["identity.raw"] == 2
        assert idx.counts["identity.version-without-alignment"] == 1

    def test_a_withheld_record_is_no_candidate(self, tmp_path: Path) -> None:
        """The other record of the virus is chosen; the withheld one is counted (OWED 57)."""
        store = self.build(tmp_path, aligned=True)
        idx = M.index_from_store(store, ["h3"], RULES, withheld={"EPI_ISL_1": "h3.copies"})
        match = idx.match(ANTIGEN, M.CELL, passage="SIAT1")
        assert match.chosen is not None and match.chosen.epi_isl == "EPI_ISL_2"
        assert "EPI_ISL_1" not in idx.by_epi
        assert idx.counts["withheld.h3.copies"] == 1 and idx.counts["identity.aligned"] == 1

    def test_an_antigen_whose_records_are_all_withheld_is_unmatched(self, tmp_path: Path) -> None:
        withheld = {"EPI_ISL_1": "h3.copies", "EPI_ISL_2": "h3.mosaics"}
        idx = M.index_from_store(self.build(tmp_path, aligned=True), ["h3"], RULES, None, withheld)
        assert idx.match(ANTIGEN, M.CELL, passage="SIAT1").chosen is None
        assert {k: v for k, v in idx.counts.items() if k.startswith("withheld.")} == {
            "withheld.h3.copies": 1, "withheld.h3.mosaics": 1,
        }  # fmt: skip
