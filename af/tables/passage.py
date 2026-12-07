"""Passage histories: parse a lab's passage string into steps and write it canonically.

A passage is segments separated by "/", each a run of steps "<name><count>", e.g. CDC's
"S1C4/C2" (SIAT 1, MDCK 4, then MDCK 2). Step names come from the ``passage_tokens`` rule
table; a count of "X" (unknown) is written "?".

The canonical form is ae's, so that af's strings read like the ones people know:
``C1S1/S1`` -> ``MDCK1SIAT1/SIAT1``; a "/" is written between two consecutive steps of the
same name (``E3E9`` -> ``E3/E9``). A string that does not parse completely is kept upper-cased
and reported: a passage is part of an antigen's identity, so it is never guessed at.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .rules import RuleTable

CLASSES = ("egg", "cell", "original")  # in precedence order; anything else is "unknown"
_DATED = re.compile(r"(.*?)\s*\((\d{4}-\d{2}-\d{2})\)\s*")
# The older pipeline wrote a harvest date M/D/Y on one of its two CDC routes, where af writes ISO on
# both (DECISIONS 25 Sep 2026). The order is FIXED as month/day/year, never guessed per value: it is
# one lab's one output format, not a locale. The data agrees -- of the 10 such dates in the four
# validation rounds' shipped charts, 5 can only be month-first (a second field above 12) and none
# can only be day-first. An impossible date does not match at all, so the text comes back unchanged.
_DATED_MDY = re.compile(r"(.*?)\s*\((0[1-9]|1[0-2])/(0[1-9]|[12]\d|3[01])/((?:19|20)\d\d)\)\s*")
ISO_DATE = "iso"  # as af writes it: MDCK1 (2020-01-31)
MDY_DATE = "month-day-year"  # as the older pipeline wrote it on one CDC route: MDCK1 (01/31/2020)
DATE_SPELLINGS = (ISO_DATE, MDY_DATE)


def split_passage_date(
    text: str, spellings: tuple[str, ...] = (ISO_DATE,)
) -> tuple[str, str | None]:
    """A passage without the harvest date written after it, and that date as ISO; the text
    unchanged and None when it does not end in one.

    The one reading of a passage's date (ae's importer, chart joins, vaccine choice, chain
    bridging and map designations all use it). Only a date in brackets at the END is a harvest
    date; whitespace around it is dropped. GISAID's own spellings are read in
    :mod:`af.seq.passage_match`.

    `spellings` is ISO-only by default, so every caller that reads what af itself wrote is
    unaffected. A caller that pairs against charts the older pipeline wrote passes `MDY_DATE`
    too -- only `af.chain.reference` does, because only it pairs against historical charts.
    It is opt-in rather than the default because admitting a second spelling everywhere would
    silently change what the importer, chart joins and vaccine choice accept. Measured: reading
    ISO only in the reference pairing loses one antigen pair of 304,746 over 84 chart pairs, and
    moves another between pairing stages in three rounds, so the opt-in is not cosmetic
    (notes/chains/DEDUP-PAIRING-SURVEY.md §8). The date is returned ISO whichever spelling read it.
    """
    unknown = [s for s in spellings if s not in DATE_SPELLINGS]
    if unknown or not spellings:
        raise ValueError(f"passage date spellings {spellings!r}: expected some of {DATE_SPELLINGS}")
    if ISO_DATE in spellings and (m := _DATED.fullmatch(text)):
        return (m[1], m[2])
    if MDY_DATE in spellings and (m := _DATED_MDY.fullmatch(text)):
        return (m[1], f"{m[4]}-{m[2]}-{m[3]}")
    return (text, None)


def class_of(classes: list[str]) -> str:
    """One class for a whole passage history (eu-e0's rule, used to choose among a name's
    sequences): "egg" if any step is egg, else "cell" if any is cell, else "original" if
    any is an original specimen, else "unknown" (no passage, or one that could not be read)."""
    return next((c for c in CLASSES if c in classes), "unknown")


@dataclass
class Passage:
    text: str  # canonical
    classes: list[str] = field(default_factory=list)  # class of each step, in order
    problems: list[str] = field(default_factory=list)

    @property
    def is_egg(self) -> bool:
        return "egg" in self.classes


class PassageParser:
    def __init__(self, tokens: RuleTable, lab: str):
        self.tokens = tokens
        self.lab = lab
        in_scope = [r for r in tokens.rules if tokens.in_scope(r, lab=lab)]
        self.canonical_classes = {r["canonical"].upper(): r["class"] for r in in_scope}
        self.canonical_step = re.compile(
            "("
            + "|".join(map(re.escape, sorted(self.canonical_classes, key=len, reverse=True)))
            + r")(\d+|\?)?(\([^()]*\))?",
            re.IGNORECASE,
        )
        names = sorted(
            {r["pattern"] for r in tokens.rules if tokens.in_scope(r, lab=lab)},
            key=len,
            reverse=True,
        )
        self.step = re.compile(
            "(" + "|".join(map(re.escape, names)) + r")(\d+|X)?(\([^()]*\))?", re.IGNORECASE
        )

    def last_step_name(self, text: str) -> str | None:
        """The name, as written, of the last step in ``text`` (for a lab's "E3+1")."""
        pos, name = 0, None
        while pos < len(text):
            m = self.step.match(text, pos)
            if m is None:
                return None
            name, pos = m[1], m.end()
        return name

    def is_step_name(self, text: str) -> bool:
        return self.tokens.find(text, lab=self.lab) is not None

    def passage_class(self, canonical: str) -> str:
        """The class (see ``class_of``) of a passage already written canonically. Readers
        call this on the text they store, so every lab's tables get the same answer from the
        same rules, whichever way the text was assembled."""
        classes = []
        for segment in canonical.split("/"):
            pos = 0
            while pos < len(segment):
                m = self.canonical_step.match(segment, pos)
                if m is None:
                    return "unknown"  # kept as written because it did not parse
                classes.append(self.canonical_classes[m[1].upper()])
                pos = m.end()
        return class_of(classes)

    def parse(self, raw: str) -> Passage:
        text = raw.strip()
        if not text:
            return Passage("")
        segments, classes = [], []
        for segment in text.split("/"):
            steps, pos = [], 0
            while pos < len(segment):
                m = self.step.match(segment, pos)
                if m is None:
                    return Passage(
                        text.upper(), problems=[f"passage {raw!r}: cannot read {segment[pos:]!r}"]
                    )
                rule = self.tokens.find(m[1], lab=self.lab)
                assert rule is not None  # the alternation is built from the same rules
                count = m[2] or ""
                # a note in brackets after a step (NIID "E2(Am1Al1)") stays with it
                note = (m[3] or "").upper()
                steps.append((rule["canonical"], ("?" if count.upper() == "X" else count) + note))
                classes.append(rule["class"])
                pos = m.end()
            if not steps:
                return Passage(text.upper(), problems=[f"passage {raw!r}: empty segment"])
            out = steps[0][0] + steps[0][1]
            for (prev, _), (name, count) in zip(steps, steps[1:], strict=False):
                out += ("/" if name == prev else "") + name + count
            segments.append(out)
        return Passage("/".join(segments), classes=classes)
