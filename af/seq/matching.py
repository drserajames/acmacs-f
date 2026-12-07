"""Which stored sequence belongs with a table antigen.

Two ways in, in this order:

1. **EPI_ISL**, when the lab paired the antigen with a GISAID isolate (CDC does). The pairing
   is the lab's statement, so it wins; a name that disagrees with it is flagged, not used.
2. **Name**, for everything else: the location/isolate/year part of the normalised name
   (:mod:`af.seq.names`), within the datasets of the antigen's subtype. The type prefix is
   left out because GISAID names carry a bare ``A`` where table names carry ``A(H3N2)``.

A name often has several sequences: one virus deposited more than once, typically as the
original specimen and as an egg or cell isolate (about 4,000 shared names per A subtype in
the definitive set). The antigen's passage chooses among them: an egg antigen takes an egg
sequence, a cell antigen a cell sequence, and failing that the original specimen. A tie
left after that is often one virus registered as a separate isolate by each centre that
grew it; when exactly one sequence of the tie was submitted by the antigen's own lab, that
one is taken and flagged ``match.own-lab``. Labs map to GISAID submitters through a named
table (``lab_submitters.tsv``, acmacs-f-data), never a pattern: submitters rename (NIID is
now JIHS) and similar names belong to other institutes. What cannot be chosen by those
rules is **flagged, never taken silently** (T31): an egg antigen with only cell sequences is
still matched, but flagged doubtful; a tie between different sequences is not matched.

Last, for a lab that numbers its viruses uniquely (CNIC: one number per virus per year,
Sarah Q52), a name that found nothing or left a tie may be matched by **number**: the lab's
own deposit with the same isolate number and year, within the same province (the first word
of the location) unless the rule's scope is national. It is taken only when that key has one
district among the lab's deposits, flagged ``match.lab-number``; a key with several is flagged
``match.lab-number-collision`` and left.

The number only **suggests**; it is **accepted** only when the deposit's location is the
table's own, up to spaces and punctuation (Sarah, Q403: "should be used to find suggested
matches, but not accept them if the name does not make sense. District seems reasonable"). One
CNIC number is used for different viruses in one province and year: measured on 30 Nov 2026,
number-tier pairs agreed with the table's collection day in 19% of rows against 95% for
exact-name pairs, and the disagreements were district changes. A suggestion under another
district is refused, flagged ``match.lab-number-refused-district`` and kept on the match as
``suggested``, so a refusal can be told from a virus never matched. A district that is only
spelt differently belongs in the location equivalents below, which run first.

Between the two, a **location equivalent** (``location-equivalents.tsv``, acmacs-f-data) may
join a lab's own location spelling to GISAID's, one way, keyed by (lab, table location): a
name that found nothing is looked up again under each GISAID spelling the table lists for it,
flagged ``match.location-equivalent``. It reaches deposits by any centre, which the number
rule, keyed on the lab's own deposits, cannot.

A tie that every rule above left is settled, last, by the antigen's own **passage**: when
exactly one sequence of the tie was deposited with the very passage the table gives (step for
step, ae's rank 0), that one is taken and flagged ``match.passage-exact`` (Sarah, Q217: the
closest passage). A tie still left is refused, and keeps its candidates and ae's ranked pick
for colouring (Q81).

Candidates are told apart by their **sequence identity** (:func:`identity_sql`): the aligned
mature HA where the alignment covers it with no insertion or frameshift, else the raw
sequence. One virus deposited twice and trimmed differently is then one sequence, not a tie
(OWED 45). Several records of one sequence are still several records, each with its own
passage and EPI_ISL, so one is taken by the same order that settles a tie: the antigen's own
lab's, then the antigen's very passage, then ae's closest passage, then the lowest key
(:func:`_one_copy`).

Passage classes of GISAID's free-text passages come from a rule table
(``gisaid_passage_classes.tsv``, acmacs-f-data); table antigens bring their own class from
the table parsers.
"""

from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import duckdb

from af.seq.names import loose_key
from af.seq.round_pin import RoundPin
from af.store import Store, StoreRef

EGG, CELL, ORIGINAL, MIXED, UNKNOWN = "egg", "cell", "original", "mixed", "unknown"

# Flags. Those in DOUBTFUL make a match doubtful: a caller must not use it unreviewed.
EPI_NOT_IN_STORE = "match.epi-not-in-store"
EPI_NAME_DIFFERS = "match.epi-name-differs"
SEVERAL_ACCESSIONS = "match.several-accessions"
EGG_WITHOUT_EGG_SEQUENCE = "match.egg-antigen-non-egg-sequence"
CELL_FROM_ORIGINAL = "match.cell-antigen-original-sequence"
CELL_FROM_EGG = "match.cell-antigen-egg-sequence"
IDENTICAL_DUPLICATES = "match.identical-duplicates"
AMBIGUOUS = "match.ambiguous"
OWN_LAB = "match.own-lab"
PASSAGE_EXACT = "match.passage-exact"  # a tie settled by the one sequence of the same passage
LAB_NUMBER = "match.lab-number"
LAB_NUMBER_COLLISION = "match.lab-number-collision"
LAB_NUMBER_REFUSED = "match.lab-number-refused-district"  # suggested, not accepted (Q403)
LOCATION_EQUIVALENT = "match.location-equivalent"
NAME_SPACING = "match.name-spacing"  # same name but for spaces/punctuation in the location
REASSORTANT = "match.reassortant"
NO_MATCH = "match.none"
# How a refused name tie was coloured (Sarah, Q81): every tied candidate gave the same colour,
# so none had to be chosen; or they split and ae's rank chose one (see :func:`ae_ranked`).
TIE_AGREES = "match.tie-agrees"
TIE_RANKED = "match.tie-ranked"
DOUBTFUL = frozenset({EPI_NAME_DIFFERS, SEVERAL_ACCESSIONS, EGG_WITHOUT_EGG_SEQUENCE,
                      CELL_FROM_EGG, AMBIGUOUS, REASSORTANT})  # fmt: skip
# Doubts colouring accepts, flagged and counted (Sarah, Q81 D: "Yes, flagged + counted"): ae uses
# these matches. A match with any other doubt (several accessions, several datasets) is not used.
USABLE_DOUBTS = frozenset({EGG_WITHOUT_EGG_SEQUENCE, CELL_FROM_EGG, REASSORTANT,
                           EPI_NAME_DIFFERS})  # fmt: skip


@dataclass(frozen=True)
class PassageRule:
    pattern: re.Pattern[str]
    passage_class: str
    reason: str


def read_passage_rules(path: Path) -> list[PassageRule]:
    lines = [line for line in path.read_text().splitlines() if not line.startswith("#")]
    rules = [
        PassageRule(re.compile(row["pattern"], re.IGNORECASE), row["class"], row["reason"])
        for row in csv.DictReader(lines, delimiter="\t")
    ]
    bad = [r.passage_class for r in rules if r.passage_class not in (EGG, CELL, ORIGINAL)]
    if not rules or bad:
        raise ValueError(f"{path}: no rules, or unknown classes {bad}")
    return rules


def passage_class(text: str, rules: Sequence[PassageRule]) -> str:
    found = {rule.passage_class for rule in rules if rule.pattern.search(text)}
    if EGG in found and CELL in found:
        return MIXED
    for kind in (EGG, CELL, ORIGINAL):
        if kind in found:
            return kind
    return UNKNOWN


def name_key(name: str) -> tuple[str, str, str] | None:
    """location/isolate/year of a normalised name; None for a name of another shape."""
    parts = name.split("/")
    return (parts[1], parts[2], parts[3]) if len(parts) == 4 else None


def location_forms_key(key: tuple[str, str, str]) -> tuple[str, str, str]:
    """A name key with the location's spaces and punctuation dropped.

    Labs and GISAID space and punctuate one location differently ("SHANDONG RENCHENG" /
    "SHANDONGRENCHENG", "COTE DIVOIRE" / "COTE D'IVOIRE"), and af.seq.names deliberately does not
    rewrite location spellings, so the two forms never meet on the exact key. Only the isolate
    number and year stay exact: they are what makes the key a virus rather than a place.
    """
    return (_location_form(key[0]), key[1], key[2])


def _location_form(location: str) -> str:
    """A location with its spaces and punctuation dropped: one place however it is spaced.
    Letters of every script are kept (:func:`af.seq.names.loose_key`)."""
    return loose_key(location)


@dataclass(frozen=True)
class Candidate:
    epi_isl: str
    accession: str
    dataset: str
    name: str
    passage: str
    passage_class: str
    #: what tells this candidate's sequence from another's (identity_sql); equal for copies
    identity: str
    submitting_lab: str = ""

    @property
    def key(self) -> tuple[str, str]:
        return (self.epi_isl, self.accession)


@dataclass(frozen=True)
class Match:
    method: str | None  # "epi_isl", "name", or None (no sequence)
    chosen: Candidate | None
    candidates: tuple[Candidate, ...]
    flags: tuple[str, ...] = ()
    # A refused name tie (``match.ambiguous``): the candidates it was among, and the one ae's
    # rank would take. Nothing is chosen; colouring may use them (Sarah, Q81).
    tied: tuple[Candidate, ...] = ()
    ranked: Candidate | None = None
    # A pair the number tier found but did not accept (``match.lab-number-refused-district``,
    # Sarah Q403): recorded so a refusal can be told from a virus that was never matched, and
    # never used for a match, a colour or a dot state.
    suggested: Candidate | None = None

    @property
    def doubtful(self) -> bool:
        return any(flag in DOUBTFUL for flag in self.flags)


@dataclass(frozen=True)
class NumberRule:
    """Match by (province, isolate number, year) among ``lab``'s own deposits."""

    lab: str
    scope: str = "province"  # or "national": the number is unique across the country

    def key(self, location: str, isolate: str, year: str) -> tuple[str, str, str]:
        if self.scope not in ("province", "national"):
            raise ValueError(f"number rule scope {self.scope!r}: province or national")
        province = location.split(" ")[0] if self.scope == "province" else ""
        return (province, isolate, year)


@dataclass
class SequenceIndex:
    """Candidates by EPI_ISL and by name key, over one or more sequence datasets."""

    by_epi: dict[str, list[Candidate]] = field(default_factory=lambda: defaultdict(list))
    by_name: dict[tuple[str, str, str], list[Candidate]] = field(
        default_factory=lambda: defaultdict(list)
    )
    counts: Counter[str] = field(default_factory=Counter)
    submitters: dict[str, frozenset[str]] = field(default_factory=dict)  # lab -> GISAID names
    number_rules: dict[str, NumberRule] = field(default_factory=dict)  # lab -> rule
    # (lab, table location) -> GISAID locations (read_location_equivalents)
    equivalents: dict[tuple[str, str], tuple[str, ...]] = field(default_factory=dict)
    #: The same candidates under :func:`location_forms_key`. Kept beside ``by_name`` rather than
    #: replacing it: the number rule reads ``by_name``'s keys and takes the province from the
    #: location's first word, which a key without spaces could not give.
    by_location_forms: dict[tuple[str, str, str], list[Candidate]] = field(
        default_factory=lambda: defaultdict(list)
    )
    _by_number: dict[str, dict[tuple[str, str, str], list[Candidate]]] | None = None

    def add(self, candidate: Candidate) -> None:
        self._by_number = None
        self.by_epi[candidate.epi_isl].append(candidate)
        key = name_key(candidate.name)
        if key is not None:
            self.by_name[key].append(candidate)
            self.by_location_forms[location_forms_key(key)].append(candidate)

    def match(
        self,
        name: str,
        antigen_class: str,
        *,
        epi_isl: str = "",
        reassortant: str = "",
        lab: str = "",
        passage: str = "",
    ) -> Match:
        """The sequence for one antigen; ``antigen_class`` is egg, cell, original or unknown.

        ``lab`` is the lab whose table the antigen is in; it breaks a name tie only through
        ``submitters``. ``passage`` (the antigen's own) settles a tie only when exactly one
        sequence of it has that very passage; otherwise it ranks the tie, which stays refused.
        """
        flags: list[str] = [REASSORTANT] if reassortant else []
        if epi_isl:
            found = self.by_epi.get(epi_isl, [])
            if found:
                result = self._from_epi(found, name, flags)
                self.counts.update(result.flags or ["match.clean"])
                return result
            flags.append(EPI_NOT_IN_STORE)
        key = name_key(name)
        found = self.by_name.get(key, []) if key is not None else []
        own = self.submitters.get(lab, frozenset())
        result = self._from_name(found, antigen_class, flags, own, passage)
        if not found and key is not None:
            result = self._from_location_forms(result, key, antigen_class, own, passage)
        if result.method is None and key is not None and (lab, key[0]) in self.equivalents:
            result = self._from_equivalent(result, key, lab, antigen_class, own, passage)
        if result.chosen is None and key is not None and lab in self.number_rules:
            result = self._from_number(result, key, lab, antigen_class, passage)
        if result.chosen is None and result.tied:
            result = _from_exact_passage(result, passage, own, antigen_class)
        self.counts.update(result.flags or ["match.clean"])
        return result

    def _from_epi(self, found: list[Candidate], name: str, flags: list[str]) -> Match:
        if any(name_key(c.name) != name_key(name) for c in found):
            flags.append(EPI_NAME_DIFFERS)
        chosen = _one_sequence(found, flags, SEVERAL_ACCESSIONS)
        return Match("epi_isl", chosen, tuple(found), tuple(flags))

    def _from_name(
        self,
        found: list[Candidate],
        antigen_class: str,
        flags: list[str],
        own: frozenset[str],
        passage: str = "",
    ) -> Match:
        if not found:
            return Match(None, None, (), (*flags, NO_MATCH))
        tier = _preferred(found, antigen_class, flags)
        mine = [c for c in tier if c.submitting_lab in own]
        if len({c.identity for c in tier}) > 1 and len({c.identity for c in mine}) == 1:
            flags.append(OWN_LAB)  # a tie only the antigen's own lab's submission settles
            tier = mine
        chosen = _one_sequence(tier, flags, AMBIGUOUS, own, passage, antigen_class)
        if chosen is None:
            ranked = ae_ranked(tier, passage, antigen_class)
            return Match("name", None, tuple(found), tuple(flags), tuple(tier), ranked)
        return Match("name", chosen, tuple(found), tuple(flags))

    def _from_location_forms(
        self,
        result: Match,
        key: tuple[str, str, str],
        antigen_class: str,
        own: frozenset[str],
        passage: str,
    ) -> Match:
        """The same name with the location's spaces and punctuation dropped, when it found none.

        A different spelling of one place, not a different place: the isolate number and year
        still have to match exactly. Measured on the live store (29 Sep 2026), this joins 235
        pairs of name forms, and every one is the same virus; where two forms carry different
        sequences the usual tie rules still refuse them rather than choose.
        """
        found = self.by_location_forms.get(location_forms_key(key), [])
        if not found:
            return result
        flags = [f for f in result.flags if f != NO_MATCH]
        loose = self._from_name(found, antigen_class, flags, own, passage)
        # replace, not a new Match: a refused tie keeps its candidates and ae's pick (Q81)
        return replace(loose, method="location-forms", flags=(*loose.flags, NAME_SPACING))

    def _from_equivalent(
        self,
        result: Match,
        key: tuple[str, str, str],
        lab: str,
        antigen_class: str,
        own: frozenset[str],
        passage: str,
    ) -> Match:
        """The name again under each GISAID spelling of the lab's location, when it found none."""
        location, isolate, year = key
        found = [
            c
            for gisaid in self.equivalents[(lab, location)]
            for c in self.by_name.get((gisaid, isolate, year), [])
        ]
        if not found:
            return result
        flags = [f for f in result.flags if f != NO_MATCH]
        found_result = self._from_name(found, antigen_class, flags, own, passage)
        return replace(
            found_result, method="equivalent", flags=(*found_result.flags, LOCATION_EQUIVALENT)
        )

    def _same_district(self, lab: str, location: str) -> set[str]:
        """The table location's forms that name its own district: itself, however spaced, and
        each GISAID spelling the location equivalents list for it (the same place, verified)."""
        return {_location_form(x) for x in (location, *self.equivalents.get((lab, location), ()))}

    def _from_number(
        self,
        result: Match,
        key: tuple[str, str, str],
        lab: str,
        antigen_class: str,
        passage: str = "",
    ) -> Match:
        """The lab's own deposit with this number: only for a name with no match or a tie."""
        rule = self.number_rules[lab]
        found = self._numbered(lab).get(rule.key(*key), [])
        if not found:
            return result
        flags = [f for f in result.flags if f != NO_MATCH]
        if len({c.name.split("/")[1] for c in found}) > 1:  # districts of the key
            return replace(result, flags=(*result.flags, LAB_NUMBER_COLLISION))
        tier = _preferred(found, antigen_class, flags)
        chosen = _one_sequence(tier, flags, AMBIGUOUS, passage=passage, antigen_class=antigen_class)
        if chosen is None:
            return result  # the number finds the same tie: nothing gained
        if _location_form(chosen.name.split("/")[1]) not in self._same_district(lab, key[0]):
            # The number SUGGESTS this deposit, but under another district the name does not
            # make sense, so it is not accepted (Sarah, Q403). It stays visible, never used:
            # the result's own tie, if any, holds only candidates of the table's district (its
            # name, its spacing, or a listed equivalent), so the refused deposit is never in
            # ``tied`` or ``ranked`` for colouring to take.
            return replace(result, flags=(*result.flags, LAB_NUMBER_REFUSED), suggested=chosen)
        flags = [f for f in flags if f != AMBIGUOUS]
        return Match("number", chosen, tuple(found), (*flags, LAB_NUMBER))

    def _numbered(self, lab: str) -> dict[tuple[str, str, str], list[Candidate]]:
        if self._by_number is None:
            self._by_number = {}
        if lab not in self._by_number:
            own, rule = self.submitters.get(lab, frozenset()), self.number_rules[lab]
            table: dict[tuple[str, str, str], list[Candidate]] = defaultdict(list)
            for key, cands in self.by_name.items():
                for c in cands:
                    if c.submitting_lab in own:
                        table[rule.key(*key)].append(c)
            self._by_number[lab] = dict(table)
        return self._by_number[lab]


def _preferred(found: list[Candidate], antigen_class: str, flags: list[str]) -> list[Candidate]:
    """The candidates of the best passage tier for this antigen."""
    by_class: dict[str, list[Candidate]] = defaultdict(list)
    for candidate in found:
        by_class[candidate.passage_class].append(candidate)
    if antigen_class == EGG:
        if by_class[EGG]:
            return by_class[EGG]
        flags.append(EGG_WITHOUT_EGG_SEQUENCE)
        return by_class[ORIGINAL] or by_class[CELL] or found
    if antigen_class == CELL:
        if by_class[CELL]:
            return by_class[CELL]
        if by_class[ORIGINAL]:
            flags.append(CELL_FROM_ORIGINAL)
            return by_class[ORIGINAL]
        if by_class[EGG]:
            # The mirror of EGG_WITHOUT_EGG_SEQUENCE, and doubtful for the same reason: egg
            # adaptation substitutes antigenic positions, so an egg sequence stands in badly
            # for a cell-grown antigen. Still matched, because a flag reports rather than
            # excludes, and the antigen would otherwise have no sequence at all.
            flags.append(CELL_FROM_EGG)
        return found
    return by_class[antigen_class] or found


_STEP = re.compile(r"([A-Z]+)\s*(\d+|X|\?)?")


def passage_steps(text: str) -> tuple[tuple[str, str], ...]:
    """A passage as (name, count) steps, read loosely from free text ("MDCK1/SIAT2", "E3").

    Only for ranking a tie: GISAID passages are free text, and a string this cannot read
    fully still yields its last step, which is what the rank compares.
    """
    return tuple((name, count or "") for name, count in _STEP.findall(text.upper()))


def ae_rank_ladder(
    identical: bool,
    mine_last: tuple[str, str] | None,
    theirs_last: tuple[str, str] | None,
    same_egg: bool,
) -> int:
    """ae's passage similarity ladder (``SeqdbSelected::filter_name``), lower is closer.

    Identical 0; the same last step (name and count) 10; the same last step name 20; both egg or
    both not 50; otherwise 90. The one copy of the ladder. Each caller reads the two passages its
    own way and ranks one it cannot read 90 before asking: antigen ties read raw steps and af's
    classes (:func:`ae_passage_rank`), sera read canonical passages and the last step's egg
    (``af.map.colouring.serum_record_rank``).

    The two readings differ ON PURPOSE: this is not an oversight. Reading antigen ties
    canonically, as sera are read, was measured in Dec 2026 over every table of the four
    validation rounds. It changed 150 of 495 distinct name-tie picks, 134 of them to a different
    sequence. Only 7 changed the clade field: 4 moved to a record with no clade (losing their
    colour) and 2 switched clade. That costs output for tidiness, so the coordinator kept both
    readings. Measure again before unifying them.
    """
    if identical:
        return 0
    if mine_last and theirs_last:
        if mine_last == theirs_last:
            return 10
        if mine_last[0] == theirs_last[0]:
            return 20
    return 50 if same_egg else 90


def ae_passage_rank(antigen: str, antigen_class: str, candidate: Candidate) -> int:
    """ae's passage similarity (:func:`ae_rank_ladder`) of a candidate to an antigen tie.

    The passages are read loosely as raw steps (:func:`passage_steps`), and the egg test uses af's
    whole-history classes, so a GISAID "C1" and a table's "MDCK1" rank as same-class (50) where
    ae, knowing C is MDCK, ranks them 10. Either passage with no steps ranks 90. Not to be
    confused with :meth:`af.seq.passage_match.PassageMatcher.score`, Sarah's passage-matched
    record (Q81), a different rule.
    """
    mine, theirs = passage_steps(antigen), passage_steps(candidate.passage)
    if not mine or not theirs:
        return 90
    same_egg = (antigen_class == EGG) == (candidate.passage_class == EGG)
    return ae_rank_ladder(mine == theirs, mine[-1], theirs[-1], same_egg)


def _from_exact_passage(
    result: Match,
    passage: str,
    own: frozenset[str] = frozenset(),
    antigen_class: str = UNKNOWN,
) -> Match:
    """A refused tie settled by the one sequence deposited with the antigen's very passage.

    Sarah, Q217: a tie takes the closest passage, and nothing is closer than the same one.
    The last step of :meth:`SequenceIndex.match`, so the lab's own deposit (own-lab, number)
    still settles a tie first, and every route to a refused tie (name, location forms,
    equivalents) is settled alike. Several such sequences that differ are still a tie: the
    passage cannot tell them apart. The same sequence deposited more than once is one, taken by
    key as identical duplicates are. Compared step for step (:func:`passage_steps`, ae's rank
    0), so GISAID's free-text spellings of a passage meet the table's, while a longer or
    shorter history does not; an antigen passage that reads as no steps never matches. Nor
    does a candidate whose passage has no known class: "unknown" or "N/A" on both sides is the
    same missing fact, not the same passage, though it reads as steps.
    """
    same = _same_passage(result.tied, passage)
    if not same or len({c.identity for c in same}) != 1:
        return result
    flags = [f for f in result.flags if f != AMBIGUOUS]  # chosen now, no longer refused
    chosen = same[0] if len(same) == 1 else _one_copy(same, flags, own, passage, antigen_class)
    return replace(result, chosen=chosen, flags=(*flags, PASSAGE_EXACT), tied=(), ranked=None)


def ae_ranked(tier: Sequence[Candidate], passage: str, antigen_class: str) -> Candidate | None:
    """The candidate ae would take from a tie: best passage rank, then the lowest EPI_ISL number
    and accession, so the choice never depends on input order (design rule 8; ae's
    std::sort breaks equal ranks arbitrarily). ae's reassortant term is left out: af keys
    candidates by name, and a reassortant's GISAID name never shares a key with its parent's.
    """
    if not tier:
        return None
    return min(
        tier,
        key=lambda c: (
            ae_passage_rank(passage, antigen_class, c),
            epi_order(c.epi_isl),
            c.accession,
        ),
    )


def epi_order(epi_isl: str) -> tuple[int, str]:
    """Sort key for EPI_ISL ids by their number (EPI_ISL_9 before EPI_ISL_10); others last."""
    digits = epi_isl.rsplit("_", 1)[-1]
    return (int(digits), epi_isl) if digits.isdigit() else (1 << 62, epi_isl)


def _one_sequence(
    tier: list[Candidate],
    flags: list[str],
    ambiguous_flag: str,
    own: frozenset[str] = frozenset(),
    passage: str = "",
    antigen_class: str = UNKNOWN,
) -> Candidate | None:
    """One candidate, or several that carry the same sequence; otherwise none, flagged."""
    if len(tier) == 1:
        return tier[0]
    if len({c.identity for c in tier}) == 1:
        return _one_copy(tier, flags, own, passage, antigen_class)
    flags.append(ambiguous_flag)
    return None


def _one_copy(
    copies: list[Candidate],
    flags: list[str],
    own: frozenset[str],
    passage: str,
    antigen_class: str,
) -> Candidate:
    """One of several records of one sequence, flagged ``match.identical-duplicates``.

    The sequence is settled, but the record still matters: it brings its own passage and
    EPI_ISL into the join. So copies are narrowed in the order that settles a tie (OWED 45,
    with 10): the antigen's own lab's deposits, then those with the antigen's very passage
    (Q217, Q223), each flagged when it narrowed them; then ae's closest passage; then the
    lowest key, so the choice never depends on input order (design rule 8).
    """
    flags.append(IDENTICAL_DUPLICATES)
    mine = [c for c in copies if c.submitting_lab in own]
    if mine and len(mine) < len(copies):
        flags.append(OWN_LAB)
        copies = mine
    exact = _same_passage(copies, passage)
    if exact and len(exact) < len(copies):
        flags.append(PASSAGE_EXACT)
        copies = exact
    return min(copies, key=lambda c: (ae_passage_rank(passage, antigen_class, c), c.key))


def _same_passage(candidates: Iterable[Candidate], passage: str) -> list[Candidate]:
    """The candidates deposited with this very passage, step for step (see
    :func:`_from_exact_passage`): none for a passage that reads as no steps, nor any candidate
    whose passage has no known class."""
    mine = passage_steps(passage)
    return [
        c
        for c in candidates
        if mine and c.passage_class != UNKNOWN and passage_steps(c.passage) == mine
    ]


def sequences_ref(
    store: Store, dataset: str, refs: Mapping[str, StoreRef] | None = None
) -> StoreRef:
    """The ``sequences/<dataset>`` version to read: pinned in ``refs``, else CURRENT.

    A result read from CURRENT cannot be reproduced once CURRENT moves (design rule 5), so a
    caller that must reproduce one pins the versions; a pin list without the dataset is an
    error, never a silent fall-back to CURRENT.
    """
    if refs is None:
        return store.current("sequences", dataset)
    if dataset not in refs:
        raise ValueError(f"no pinned sequences version for {dataset!r} (pinned: {sorted(refs)})")
    return refs[dataset]


def index_from_store(
    store: Store,
    datasets: Iterable[str],
    passage_rules: Sequence[PassageRule],
    refs: Mapping[str, StoreRef] | None = None,
    withheld: Mapping[str, str] | None = None,
    pin: RoundPin | None = None,
) -> SequenceIndex:
    """Candidates from ``sequences/<dataset>``: the ``refs`` versions, else CURRENT.

    A record whose EPI_ISL is ``withheld`` (EPI_ISL -> the selection rule withholding it,
    :attr:`af.seq.matching_rules.MatchingRules.withheld`) is no candidate, under any of its
    accessions (Q281 a): it does not represent the virus it is named for, so an antigen falls to
    another record of that virus or stays unmatched. Each is counted, ``withheld.<rule>``.

    With a round ``pin`` (:mod:`af.seq.round_pin`) a record the round did not hold is no
    candidate either, for the same reason it must be dropped here and not after matching: the
    antigen then falls to the record the round held. Counted ``pin.not-admitted``, and each
    admitted record by its key, ``pin.admitted.epi_isl`` or ``pin.admitted.name+hash``. A
    dataset the pin admits nothing of is an error (design rule 1).
    """
    withheld = withheld or {}
    index = SequenceIndex()
    for dataset in datasets:
        version = store.resolve(sequences_ref(store, dataset, refs))
        isolates = str(version / "isolates" / "*" / "*.parquet")
        # A store without submitters gives none: the own-lab rule then never applies, and
        # check_lab_submitters reports every named submitter as missing.
        columns = {c for (c, *_) in duckdb.execute(
            "describe select * from read_parquet(?)", [isolates]).fetchall()}  # fmt: skip
        submitter = "coalesce(i.submitting_lab, '')" if "submitting_lab" in columns else "''"
        sequences = str(version / "sequences" / "*" / "*.parquet")
        stored = {c for (c, *_) in duckdb.execute(
            "describe select * from read_parquet(?)", [sequences]).fetchall()}  # fmt: skip
        dataset_pin = pin.for_dataset(dataset) if pin is not None else None
        if dataset_pin is not None and dataset_pin.name_hashes and "nuc_aligned" not in stored:
            raise ValueError(
                f"sequences/{dataset}: the pin admits by name and ae hash, which needs the "
                "aligned sequences this version does not have"
            )
        aligned = "s.nuc_aligned" if dataset_pin is not None and "nuc_aligned" in stored else "NULL"
        if stored >= ALIGNMENT_COLUMNS:
            identity = identity_sql("s")
        else:  # a version without the alignment knows only its raw sequences: counted
            identity = "'raw:' || s.seq_hash"
            index.counts["identity.version-without-alignment"] += 1
        rows = duckdb.execute(
            f"select i.epi_isl, i.accession, i.name, i.passage, {identity}, " + submitter +
            f", {aligned} from read_parquet(?) i join read_parquet(?) s using (epi_isl, accession)",
            [isolates, sequences],
        ).fetchall()  # fmt: skip
        admitted = refused = 0
        for epi_isl, accession, name, passage, identity, submitter, nuc_aligned in rows:
            if (rule := withheld.get(epi_isl)) is not None:
                index.counts[f"withheld.{rule}"] += 1
                continue
            if dataset_pin is not None:
                if (key := dataset_pin.admits(epi_isl, name, nuc_aligned)) is None:
                    index.counts["pin.not-admitted"] += 1
                    refused += 1
                    continue
                index.counts[f"pin.admitted.{key}"] += 1
                admitted += 1
            kind = passage_class(passage, passage_rules)
            index.counts[f"passage.{kind}"] += 1
            index.counts[f"identity.{identity.split(':', 1)[0]}"] += 1
            index.add(
                Candidate(epi_isl, accession, dataset, name, passage, kind, identity, submitter)
            )
        if dataset_pin is not None and refused and not admitted:
            raise ValueError(
                f"sequences/{dataset}: the pin {dataset_pin.path} admits none of its "
                f"{refused} records"
            )
    return index


#: The sequences columns :func:`identity_sql` reads beyond ``seq_hash``.
ALIGNMENT_COLUMNS = frozenset({"covers_mature", "nuc_aligned", "inserted_aa", "frameshifts"})


def identity_sql(alias: str) -> str:
    """SQL for a stored sequence's identity, over the sequences table aliased ``alias``.

    ``aligned:<sha256>`` of the aligned mature HA when the alignment covers it with no
    insertion or frameshift there, else ``raw:<seq_hash>``. The aligned mature HA is what
    every use downstream reads, so two deposits of one virus trimmed differently, or differing
    only outside mature HA, are one sequence. It keeps what was read: an ambiguous base or an
    unread stretch is still a difference. The alignment drops insertions against the
    reference, so a sequence with one (or a frameshift, an insertion of other length) keeps its
    raw identity: two such could otherwise look the same while differing.
    The serology join compares records of one preparation by the same expression.
    """
    s = alias
    return (
        f"CASE WHEN {s}.covers_mature AND {s}.inserted_aa = 0 AND {s}.frameshifts = 0 "
        f"THEN 'aligned:' || sha256({s}.nuc_aligned) ELSE 'raw:' || {s}.seq_hash END"
    )


def read_lab_submitters(path: Path) -> dict[str, frozenset[str]]:
    """``lab_submitters.tsv``: lab, the exact GISAID submitting-lab name, and a reason."""
    lines = [line for line in path.read_text().splitlines() if not line.startswith("#")]
    rows = list(csv.DictReader(lines, delimiter="\t"))
    if unexplained := [r["submitting_lab"] for r in rows if not (r.get("reason") or "").strip()]:
        raise ValueError(f"{path}: rows without a reason: {unexplained}")
    out: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        out[row["lab"].strip()].add(row["submitting_lab"])  # the tables' lab code, exactly
    return {lab: frozenset(names) for lab, names in out.items()}


def read_number_rules(path: Path, labs: Iterable[str] | None = None) -> dict[str, NumberRule]:
    """``number_rules.tsv``: lab, scope, evidence: labs whose isolate numbers identify a virus.

    Which labs number their viruses uniquely is a fact about each lab, so it is data with its
    evidence, not a lab written into code. With ``labs`` (the table readers' lab codes, from
    config) every row's lab is checked, as :func:`check_lab_codes` checks the other rule tables.
    """
    lines = [line for line in path.read_text().splitlines() if line and not line.startswith("#")]
    reader = csv.DictReader(lines, delimiter="\t")
    if missing := [c for c in ("lab", "scope", "evidence") if c not in (reader.fieldnames or [])]:
        raise ValueError(f"{path}: missing columns {missing}")
    rules: dict[str, NumberRule] = {}
    for row in reader:
        lab, scope = (row["lab"] or "").strip(), (row["scope"] or "").strip()
        if not (row["evidence"] or "").strip():
            raise ValueError(f"{path}: {lab}: no evidence")
        if scope not in ("province", "national"):
            raise ValueError(f"{path}: {lab}: scope {scope!r}: province or national")
        if lab in rules:
            raise ValueError(f"{path}: {lab} has two rows")
        rules[lab] = NumberRule(lab, scope)
    if labs is not None:
        check_lab_codes(rules, labs, str(path))
    return rules


def check_lab_codes(table: Mapping[str, object], labs: Iterable[str], what: str) -> None:
    """Every lab a rule table names must be a lab code the tables use, exactly as written.

    A lab key the tables never use (a different case, a typo) makes its rule silently do
    nothing: the matcher looks the antigen's lab up exactly.
    """
    known = set(labs)
    if unknown := sorted(set(table) - known):
        raise ValueError(f"{what}: lab(s) {unknown} are not table lab codes {sorted(known)}")


def check_lab_submitters(
    store: Store,
    datasets: Iterable[str],
    submitters: dict[str, frozenset[str]],
    refs: Mapping[str, StoreRef] | None = None,
) -> None:
    """Every submitter named in the table must submit something in these store datasets.

    A name that matches nothing has been renamed or mistyped, and would silently stop
    breaking ties.
    """
    paths = [
        str(store.resolve(sequences_ref(store, d, refs)) / "isolates" / "*" / "*.parquet")
        for d in datasets
    ]
    seen = {
        name
        for (name,) in duckdb.execute(
            "select distinct submitting_lab from read_parquet(?)", [paths]
        ).fetchall()
    }
    missing = sorted(n for names in submitters.values() for n in names if n not in seen)
    if missing:
        raise ValueError(f"lab submitters not in the sequence store: {missing}")


@dataclass(frozen=True)
class Equivalent:
    lab: str
    table_location: str
    gisaid_location: str
    optional: bool
    line: int


def read_location_equivalents(path: Path) -> list[Equivalent]:
    """``location-equivalents.tsv``: lab, table_location, gisaid_location, evidence, optional.

    One way (table -> GISAID). A key may list several GISAID spellings (one lab spelling that
    GISAID holds under two romanisations); a repeated (key, GISAID spelling) is an error.
    """
    with path.open(encoding="utf-8") as handle:
        numbered = [
            (n, line) for n, line in enumerate(handle, 1) if line.strip() and line[0] != "#"
        ]
    reader = csv.DictReader([line for _, line in numbered], delimiter="\t")
    required = ("lab", "table_location", "gisaid_location", "evidence")
    if missing := [c for c in required if c not in (reader.fieldnames or [])]:
        raise ValueError(f"{path}: missing columns {missing}")
    out: list[Equivalent] = []
    seen: set[tuple[str, str, str]] = set()
    for (line, _), row in zip(numbered[1:], reader, strict=True):
        cells = {k: (v or "").strip() for k, v in row.items() if k is not None}
        lab, table, gisaid = cells["lab"], cells["table_location"], cells["gisaid_location"]
        if not (lab and table and gisaid and cells["evidence"]):
            raise ValueError(f"{path}:{line}: lab, table_location, gisaid_location and evidence")
        if table == gisaid:
            raise ValueError(f"{path}:{line}: {table!r} is its own equivalent")
        if (lab, table, gisaid) in seen:
            raise ValueError(f"{path}:{line}: ({lab}, {table}) -> {gisaid} is listed twice")
        seen.add((lab, table, gisaid))
        optional = cells.get("optional", "")
        if optional not in ("", "optional"):
            raise ValueError(f"{path}:{line}: optional is 'optional' or blank, not {optional!r}")
        out.append(Equivalent(lab, table, gisaid, optional == "optional", line))
    return out


def equivalents_table(rows: Iterable[Equivalent]) -> dict[tuple[str, str], tuple[str, ...]]:
    """(lab, table location) -> GISAID spellings, the shape :class:`SequenceIndex` takes."""
    table: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in rows:
        table[(row.lab, row.table_location)].append(row.gisaid_location)
    return {key: tuple(spellings) for key, spellings in table.items()}


def check_equivalents(
    store: Store,
    datasets: Iterable[str],
    rows: Sequence[Equivalent],
    refs: Mapping[str, StoreRef] | None = None,
) -> dict[tuple[str, str, str], int]:
    """Stored sequences under each row's GISAID spelling; a row with none is an error.

    A spelling GISAID no longer uses (renamed, or a typo in the table) would otherwise do
    nothing, silently. Rows marked optional may match nothing; they are counted, not refused.
    """
    paths = [
        str(store.resolve(sequences_ref(store, d, refs)) / "isolates" / "*" / "*.parquet")
        for d in datasets
    ]
    held = Counter(
        dict(
            duckdb.execute(
                "select split_part(name, '/', 2), count(*) from read_parquet(?) group by 1",
                [paths],
            ).fetchall()
        )
    )
    counts = {(r.lab, r.table_location, r.gisaid_location): held[r.gisaid_location] for r in rows}
    idle = [r for r in rows if not held[r.gisaid_location] and not r.optional]
    if idle:
        raise ValueError(
            "location equivalents whose GISAID spelling no stored sequence has: "
            + ", ".join(
                f"line {r.line} ({r.lab}, {r.table_location}) -> {r.gisaid_location}" for r in idle
            )  # fmt: skip
        )
    return counts
