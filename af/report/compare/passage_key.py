"""A passage in the spelling ae writes it in, for comparing af's rows with a shipped chart's.

ae parses every passage when it reads a chart and writes the parsed form back, so a shipped chart
holds ``MDCK-SIAT1/MDCK-SIAT2/HCK1`` where the lab's table, and so af, holds ``MDCK-SIAT1 2 +HCK1``.
They are one passage. This module is the comparison's key only: af's own passage text and every
identity in the stores are untouched (Q661). It is the harness's copy of the rules, written from
reading ae's grammar (``ae/cc/virus/passage.cc``), and shares no code with af's own passage readers
for the reason :func:`af.report.compare.maps.spelling_key` gives.

The rules, as ae applies them after its Sep 2026 grammar change:

1. any run of ``/ \\ , + .`` between steps is one ``/``;
2. a bare count after a step repeats the step before it (``SIAT2, 1`` is ``SIAT2/SIAT1``);
3. a leading ``-`` or ``#`` on a count is dropped; a lone ``X`` is ``?``; a step with no count has
   ``?``, except ``OR`` and ``CS``;
4. names are upper case; ``MDCK-MIX`` style compounds are one name; short forms expand
   (:data:`ALIASES`); a trailing ``X`` on a name is dropped;
5. a ``(date)`` suffix and a ``(note)`` after a count are kept;
6. text that does not parse is kept, upper-cased, so it still pairs with an identical string.

The grammar changed in Sep 2026; charts shipped before it keep older text. This key pairs both,
and the version is :data:`GRAMMAR`, recorded with a comparison's result.
"""

from __future__ import annotations

import re

GRAMMAR = "ae-2026-09"

ALIASES = {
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
_COMPOUND = re.compile(r"[A-Z]+-[A-Z]+")
_DATE = re.compile(r"\s*\(([0-9/\-]*)\)\s*$")
_NOTE = re.compile(r"\(([A-Za-z0-9]+)\)")
_NAME = re.compile(r"[A-Za-z][A-WYZa-wyz]*(?:-[A-Za-z][A-WYZa-wyz]*[xX]?)?")
_MIX = re.compile(r"MDCKMIX", re.IGNORECASE)
_SEPARATORS = "/\\,+."
_NO_COUNT = ("OR", "CS")


def passage_key(text: str) -> str:
    """The passage in ae's spelling, or the text upper-cased when it does not parse."""
    s = text.strip()
    date = ""
    m = _DATE.search(s)
    if m:
        date, s = m.group(1), s[: m.start()]
    s = re.sub(r"^PASSAGE[ \-]+", "", s, flags=re.IGNORECASE)
    steps = _steps(s)
    if steps is None:
        return text.strip().upper()
    out = "".join(
        st["name"] + st["count"] + st["note"] + ("/" if st["count"] and st["more"] else "")
        for st in steps
    )
    return out + (f" ({date})" if date else "")


def _steps(s: str) -> list[dict] | None:
    steps: list[dict] = []
    i, n = 0, len(s)

    def skip_space() -> None:
        nonlocal i
        while i < n and s[i].isspace():
            i += 1

    def count() -> str | None:
        nonlocal i
        j = i
        while j < n and s[j] in "-#":
            j += 1
        k = j
        while k < n and (s[k].isdigit() or s[k] in "xX?"):
            k += 1
        if k == j:
            return None
        i = k
        num = s[j:k].upper()
        return "?" if num == "X" else num

    def note() -> str:
        nonlocal i
        m = _NOTE.match(s, i)
        if m and len(m.group(0)) <= 8:
            i = m.end()
            return m.group(0).upper()
        return ""

    def separator() -> bool:
        nonlocal i
        if i < n and s[i] in _SEPARATORS:
            while i < n and s[i] in _SEPARATORS:
                i += 1
            return True
        return False

    while True:
        skip_space()
        if i >= n:
            break
        if s[i].isalpha():
            written = _name(s, i)
            i += len(written)
            name = _canonical(written)
            if name is None:
                return None
            skip_space()
            found = count()
            skip_space()
            nt = note()
            skip_space()
            sep = separator()
            skip_space()
            if steps and steps[-1]["name"] == name:
                steps[-1]["more"] = True
            shown = found if found is not None else ("" if name in _NO_COUNT else "?")
            steps.append({"name": name, "count": shown, "note": nt, "more": sep})
        else:
            c = count()
            if c is None:
                return None
            skip_space()
            nt = note()
            skip_space()
            sep = separator()
            skip_space()
            if steps:  # a count before any step has nothing to repeat: dropped, as ae does
                steps[-1]["more"] = True
                steps.append({"name": steps[-1]["name"], "count": c, "note": nt, "more": sep})
    return steps or None


def _name(s: str, i: int) -> str:
    if _MIX.match(s, i):
        return s[i : i + 7]
    m = _NAME.match(s, i)
    return m.group(0) if m else s[i]


def _canonical(name: str) -> str | None:
    name = name.upper()
    if name == "MDCKMIX" or _COMPOUND.fullmatch(name):
        return name
    if len(name) > 5:
        return None
    if name in ALIASES:
        return ALIASES[name]
    return name[:-1] if len(name) > 1 and name.endswith("X") else name
