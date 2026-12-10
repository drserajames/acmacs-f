"""Vaccine marks as a shipped AD/ae map drew them, read from that map's styled chart (Track V, V2).

Why: a validation map (V: AD/ae's map files; V2: AD/ae's data through af) must mark the vaccines
the shipped map marked, and af's own selection marks more. ae tags every vaccine of the curated
list it finds in a chart, then each map's own vaccine table shrinks most of them: a row of size 0
is not drawn, a row of label size 0 and size 1 is a one-unit dot with no label. On the Feb 2026
H3 maps af's selection marked up to 20 vaccines where the shipped map labelled 6. Re-deriving
ae's choice from its config would also need ae's choice of preparation, which differs from af's
on several maps; the styled chart records the result, so it is read instead (Sarah, Q644,
10 Dec 2026: "rule B", for V and V2). A size-0 row is not drawn; a dot row is drawn as an
ordinary antigen point with no vaccine mark (Sarah, Q651 (ii), 10 Dec 2026).

What is read: every antigen carrying ae's vaccine attribute (``T.V``, e.g. ``202509cs``: year,
passage letter, ``s`` surrogate), and the per-point size and label size the map's vaccine style
gives it. The style is named after the map's clade scheme the way ae names it (``clades-v10`` ->
``-vaccines-v10``, ``clades`` -> ``-vaccines``), and a missing style is an error, never a guess.
Each tagged antigen must be found in af's chart (design rule 1); an outcome af cannot draw as
shipped (a full-size mark with no label) is an error rather than an approximation.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from af.chart.ace import read_json
from af.chart.model import Antigen
from af.map.vaccines import PassageClass, VaccineMark, VaccineReport, VaccineRow, strain_name

Outcome = Literal["marked", "hidden_size_0", "dot_unmarked"]
OUTCOMES: tuple[Outcome, ...] = ("marked", "hidden_size_0", "dot_unmarked")
# A point this small with no label is the shipped tables' unmarked vaccine (size 1 beside a
# vaccine's 40-60): af draws it as an ordinary antigen point (Sarah, Q651 (ii)).
DOT_SIZE = 1.0
_CODE = re.compile(r"^(?P<year>\d*)(?P<passage>[ cer]?)(?P<flags>[sC]*)$")
_PASSAGE_LETTERS: dict[str, PassageClass] = {"c": "cell", "e": "egg", "r": "reassortant"}


class ShippedVaccineError(ValueError):
    """The styled chart cannot say which vaccines the shipped map marked, or af lacks one."""


@dataclass(frozen=True)
class ShippedVaccine:
    """One antigen the shipped map tagged as a vaccine, and what its map did with it."""

    antigen: Antigen  # as the styled chart names it
    code: str  # ae's vaccine attribute, e.g. "202509cs"
    outcome: Outcome
    label: str | None
    size: float | None
    label_size: float | None

    @property
    def passage_class(self) -> PassageClass:
        m = _CODE.match(self.code)
        letter = m.group("passage") if m else ""
        if letter not in _PASSAGE_LETTERS:
            raise ShippedVaccineError(
                f"{self.antigen.designation()}: vaccine attribute {self.code!r} names no passage"
            )
        return _PASSAGE_LETTERS[letter]

    def row(self) -> VaccineRow:
        """The curated-list row this mark stands for, from ae's attribute."""
        m = _CODE.match(self.code)
        assert m is not None  # passage_class has checked the code
        return VaccineRow(
            strain_name(self.antigen.name), self.passage_class, m.group("year"), "s" in m["flags"]
        )

    def record(self, index: int | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "designation": self.antigen.designation(),
            "vaccine": self.code,
            "outcome": self.outcome,
        }
        for key in ("label", "size", "label_size"):
            if (v := getattr(self, key)) is not None:
                out[key] = v
        if index is not None:
            out["antigen"] = index
        return out


def style_for_scheme(clade_scheme: str) -> str:
    """ae's name for the vaccine style drawn with a clade scheme: ``clades-v10`` ->
    ``-vaccines-v10``, ``clades`` -> ``-vaccines`` (ae's own suffix rule)."""
    if clade_scheme == "clades" or clade_scheme.startswith("clades-"):
        return "-vaccines" + clade_scheme[len("clades") :]
    raise ShippedVaccineError(
        f"clade scheme {clade_scheme!r}: no ae vaccine style is named after it"
    )


def _number(v: Any) -> float | None:
    return None if v is None else float(v)


def read_shipped_vaccines(doc: dict[str, Any], style: str, where: str) -> list[ShippedVaccine]:
    """The tagged antigens of a styled chart's JSON and their outcome under ``style``."""
    c = doc.get("c")
    if not isinstance(c, dict):
        raise ShippedVaccineError(f"{where}: not a chart")
    styles = c.get("R") or {}
    if style not in styles:
        have = sorted(k for k in styles if "vaccine" in k)
        raise ShippedVaccineError(f"{where}: no style {style!r} (vaccine styles: {have})")
    mods: dict[int, dict[str, Any]] = {}
    for m in styles[style].get("A", ()):
        sel = m.get("T")
        if isinstance(sel, dict) and "!i" in sel:
            mods[int(sel["!i"])] = m
    found = []
    for i, a in enumerate(c.get("a", ())):
        code = (a.get("T") or {}).get("V")
        if not code:
            continue
        m = mods.get(i, {})
        label = m.get("l") or {}
        size, label_size = _number(m.get("s")), _number(label.get("s"))
        antigen = Antigen(
            name=a["N"],
            passage=a.get("P", ""),
            reassortant=a.get("R", ""),
            annotations=tuple(a.get("a", ())),
            date=a.get("D", ""),
        )
        if size == 0 or m.get("-") is True:
            outcome: Outcome = "hidden_size_0"
        elif label_size == 0 and size is not None and size <= DOT_SIZE:
            outcome = "dot_unmarked"
        elif label_size == 0:
            raise ShippedVaccineError(
                f"{where}: {antigen.designation()} is drawn at size {size} with no label, which af "
                "does not draw; say how it should be"
            )
        else:
            outcome = "marked"
        found.append(ShippedVaccine(antigen, str(code), outcome, label.get("t"), size, label_size))
    if not found:
        raise ShippedVaccineError(f"{where}: no antigen carries the vaccine attribute")
    return found


def load_shipped_vaccines(path: Path, clade_scheme: str) -> tuple[str, list[ShippedVaccine]]:
    """Read ``path`` (a styled .ace, any compression); return the style read and the marks."""
    style = style_for_scheme(clade_scheme)
    return style, read_shipped_vaccines(read_json(path), style, str(path))


def _annotation_words(annotations: Sequence[str]) -> list[str]:
    """Annotations as a sorted list of words, however they are split into strings."""
    return sorted(" ".join(annotations).split())


def match_shipped(antigens: Sequence[Antigen], shipped: Sequence[ShippedVaccine]) -> list[int]:
    """The index in ``antigens`` of each shipped vaccine, by name, passage and reassortant, then
    annotations and date if more than one antigen shares those. None found, or still more than
    one, is an error (design rule 1): never select by index (rule 2).

    Annotations are compared as words: a shipped chart may hold as one annotation what af's chart
    splits into two, and the preparations that carry only one of the two are different antigens."""
    by_key: dict[tuple[str, str, str], list[int]] = {}
    for i, a in enumerate(antigens):
        by_key.setdefault((a.name, a.passage, a.reassortant), []).append(i)
    out = []
    for s in shipped:
        a = s.antigen
        hits = by_key.get((a.name, a.passage, a.reassortant), [])
        if len(hits) > 1:
            words = _annotation_words(a.annotations)
            hits = [i for i in hits if _annotation_words(antigens[i].annotations) == words] or hits
        if len(hits) > 1:
            hits = [i for i in hits if antigens[i].date == a.date] or hits
        if len(hits) != 1:
            raise ShippedVaccineError(
                f"shipped vaccine {a.designation()!r} matches {len(hits)} antigens of the chart, "
                "need exactly 1"
            )
        out.append(hits[0])
    return out


@dataclass
class ShippedMarks:
    """What :func:`shipped_marks` gives the map build."""

    report: VaccineReport  # the marks, as af's own selection would report them
    hidden: dict[int, str]  # antigen -> why the shipped map did not draw it
    record: dict[str, Any]  # for the figure's provenance


def shipped_marks(
    antigens: Sequence[Antigen], shipped: Sequence[ShippedVaccine], style: str, path: Path
) -> ShippedMarks:
    """Marks and hides for one map: a ``marked`` vaccine is marked and labelled; a size-0 one is
    not drawn at all; a dot is left an ordinary antigen point, neither marked nor hidden (Q651).
    Counts per outcome are recorded (design rule 9)."""
    indices = match_shipped(antigens, shipped)
    report = VaccineReport()
    hidden: dict[int, str] = {}
    for s, i in zip(shipped, indices, strict=True):
        if s.outcome == "marked":
            report.marks.append(VaccineMark(s.row(), s.passage_class, i, 1, "shipped map"))
        elif s.outcome == "hidden_size_0":
            hidden[i] = f"shipped vaccine not drawn ({s.outcome}, Q644)"
    counts = {o: sum(s.outcome == o for s in shipped) for o in OUTCOMES}
    record = {
        "from": str(path),
        "style": style,
        "counts": counts,
        "vaccines": [s.record(i) for s, i in zip(shipped, indices, strict=True)],
    }
    return ShippedMarks(report, hidden, record)
