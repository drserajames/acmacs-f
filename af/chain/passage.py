"""The older pipeline's egg test: is the LAST passage step in eggs?

af's own egg test (`af.map.vaccines.passage_class`) asks whether ANY step was in eggs, so an
egg-then-cell passage such as E3/E2SIAT1 is egg (Sarah, 29 Sep 2026). The older pipeline asked
about the last step only, and called the same passage cell. A validation map that must hold
the points the older pipeline kept needs that second reading, so it lives here, named, and is
used only where a config asks for it by name (`passage = "egg-last-step"`).

This is a port of ae's passage reading (ae `cc/virus/passage.cc` grammar and
`cc/virus/passage.hh` `deconstructed_t::element_t::egg()`), not a new rule: a passage is read
as a list of steps (a name, a count, an optional parenthesised subtype, a separator), then an
optional parenthesised date. A string the grammar cannot read is kept whole as one unparsed
step, which is egg if it says EGG or EMBRYON anywhere, in any case.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# ae element_t::egg(): egg tokens of a parsed step
EGG_NAMES = frozenset({"E", "SPFCE", "SPE", "SPF", "D"})
# ae conversion::apply: names read under another spelling
_CONVERSIONS = {
    "C": "MDCK",
    "CELL": "MDCK",
    "MDKC": "MDCK",
    "S": "SIAT",
    "EGG": "E",
    "M": "MK",
    "PM": "PMK",
    "PRM": "PRMK",
    "ORIGINAL": "OR",
}
# ae is_compound_cell_name: the only names longer than five letters the grammar accepts
_COMPOUND = frozenset({"MDCK-MIX", "MDCK-SIAT", "MDCK-ATL", "MDCKMIX"})
_SEPARATORS = "/\\,+."
_SYMBOL = re.compile(r"[0-9Xx?]")


class _Unreadable(Exception):
    """The grammar does not read the string: ae keeps it whole as one unparsed step."""


@dataclass
class _Step:
    name: str
    count: str


class _Reader:
    def __init__(self, text: str) -> None:
        self.s, self.i = text, 0

    def peek(self, k: int = 0) -> str:
        j = self.i + k
        return self.s[j] if j < len(self.s) else ""

    def starts(self, word: str) -> bool:
        return self.s[self.i : self.i + len(word)].upper() == word

    def ws(self) -> None:
        while self.peek().isspace() and self.peek().isascii():
            self.i += 1

    def alpha(self, k: int = 0) -> bool:
        c = self.peek(k)
        return c.isascii() and c.isalpha()


def _number_follows(r: _Reader, digit_only: bool) -> bool:
    k = 0
    while r.peek(k) in ("-", "#") and r.peek(k):
        k += 1
    c = r.peek(k)
    return c.isascii() and c.isdigit() if digit_only else bool(c) and bool(_SYMBOL.match(c))


def _number(r: _Reader) -> str:
    while r.peek() in ("-", "#") and r.peek():
        r.i += 1
    start = r.i
    while r.peek() and _SYMBOL.match(r.peek()):
        r.i += 1
    num = r.s[start : r.i].upper()
    return "?" if num == "X" else num


def _subtype(r: _Reader) -> None:
    if r.peek() == "(" and r.alpha(1):
        j = r.i + 1
        while j < len(r.s) and r.s[j].isascii() and r.s[j].isalnum():
            j += 1
        if j >= len(r.s) or r.s[j] != ")":
            raise _Unreadable
        if j + 1 - r.i > 8:
            raise _Unreadable  # ae: "passage subtype too long"
        r.i = j + 1


def _separator(r: _Reader) -> None:
    while r.peek() and r.peek() in _SEPARATORS:
        r.i += 1


def _name(r: _Reader) -> str:
    if r.starts("MDCKMIX"):
        r.i += 7
        name = "MDCKMIX"
    else:
        start = r.i
        r.i += 1  # a letter, X included
        while r.alpha() and r.peek().upper() != "X":
            r.i += 1
        if r.peek() == "-" and r.alpha(1):
            r.i += 2
            while r.alpha() and r.peek().upper() != "X":
                r.i += 1
            if r.peek().upper() == "X":
                r.i += 1
        name = r.s[start : r.i].upper()
    if len(name) > 5 and name not in _COMPOUND:
        raise _Unreadable  # ae: "passage name too long"
    if name in _CONVERSIONS:
        return _CONVERSIONS[name]
    if name in _COMPOUND:
        return name
    if len(name) > 1 and name.endswith("X"):
        return name[:-1]
    return name


def _or_cs(r: _Reader) -> bool:
    """ae passage_or_cs: original / clinical / direct specimen, read as "OR". After ORI, ORG,
    CLI or DIR ae's grammar takes the rest of the string (lexy `dsl::any`), so "ORIGINAL/E1" is
    one step, OR, and not egg; a bare OR or CS takes only itself."""
    for word, rest in (("ORI", True), ("ORG", True), ("OR", False), ("CLI", True), ("CS", False)):
        if r.starts(word):
            r.i = len(r.s) if rest else r.i + len(word)
            return True
    if r.starts("DIR"):
        r.i = len(r.s)
        return True
    return False


def _prefix(r: _Reader) -> None:
    """ae passage_prefix: a leading "passage", "passage details" and a colon are skipped."""
    if not r.starts("PASSAGE"):
        return
    r.i += 7
    if r.peek() == "-":
        r.i += 1
    else:
        r.ws()
    if r.starts("DETAILS"):
        r.i += 7
        r.ws()
    if r.peek() == ":":
        r.i += 1
    r.ws()


def _steps(text: str) -> list[_Step]:
    r = _Reader(text)
    r.ws()
    steps: list[_Step] = []
    parts = 0
    while True:
        if r.alpha():
            _prefix(r)
            if _or_cs(r):
                steps.append(_Step("OR", ""))
            else:
                if not r.alpha():
                    raise _Unreadable
                name = _name(r)
                r.ws()
                count = _number(r) if _number_follows(r, digit_only=False) else ""
                r.ws()
                _subtype(r)
                r.ws()
                _separator(r)
                r.ws()
                steps.append(_Step(name, count or ("" if name in ("OR", "CS") else "?")))
        elif _number_follows(r, digit_only=True):
            count = _number(r)
            r.ws()
            _subtype(r)
            r.ws()
            _separator(r)
            r.ws()
            if steps:  # a bare count repeats the previous step's name
                steps.append(_Step(steps[-1].name, count))
        else:
            break
        parts += 1
    if parts == 0:
        raise _Unreadable
    if r.peek() == "(":
        r.i += 1
        while r.peek() and (r.peek().isdigit() or r.peek() in "-/"):
            r.i += 1
        if r.peek() == ")":
            r.i += 1
    if r.i != len(r.s):
        raise _Unreadable
    return steps


def _egg(step: _Step) -> bool:
    if step.name in EGG_NAMES:
        return True
    return not step.count and ("EGG" in step.name or "EMBRYON" in step.name)


# ae element_t::cell(): cell lines named exactly, and the tokens it accepts anywhere in
# unparsed text
_CELL_NAMES = frozenset({"MDCK", "SIAT", "HCK", "SPFCK", "MK", "QMC"}) | _COMPOUND
_CELL_TOKENS = ("MDCK", "SIAT", "HCK", "QMC", "SPFCK")
_DIGIT_OR_SPACE = frozenset("0123456789 \t\n\v\f\r")  # C isdigit/isspace in the "C" locale


def _cell(step: _Step) -> bool:
    if step.name in _CELL_NAMES:
        return True
    if step.count or not step.name or _egg(step):
        return False
    if any(token in step.name for token in _CELL_TOKENS):
        return True
    return all(c in _DIGIT_OR_SPACE for c in step.name)


def _step_good(step: _Step) -> bool:
    """ae element_t::good()."""
    return bool(step.name) and (step.name == "OR" or bool(step.count))


def _unrecognised(step: _Step) -> bool:
    known = _egg(step) or _cell(step) or step.name == "OR"  # ae element_t::known()
    return not _step_good(step) or (step.count.startswith("?") and not known)


def _good(steps: list[_Step]) -> bool:
    """ae deconstructed_t::good(): a good first step and fewer than two unrecognised steps.
    ae's parse() refuses a reading that is not good and keeps the string whole."""
    return bool(steps) and _step_good(steps[0]) and sum(map(_unrecognised, steps)) < 2


def last_step_is_egg(passage: str) -> bool:
    """Whether the last passage step is in eggs, as ae's `Passage::is_egg()` reads it."""
    if not passage:
        return False
    try:
        steps = _steps(passage)
        if not _good(steps):
            raise _Unreadable
    except _Unreadable:
        steps = [_Step(passage.upper(), "")]  # kept whole; ae compares it upper-cased
    return bool(steps) and _egg(steps[-1])
