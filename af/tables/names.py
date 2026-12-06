"""Strain-name normalisation for table antigens and sera.

The mechanical part is :func:`af.seq.names.normalise`, the one normaliser a sequence name also goes
through: a table name and a GISAID name for the same virus must come out as the same string, or the
two never meet. Two copies of these rules had drifted apart (an independent review, 5 Dec 2026):
this module stripped zeros from a whole alphanumeric isolate, which GISAID names keep.

What this module adds, because only a table knows it:

- **the table's subtype as the prefix** (``A(H3N2)/...`` where the lab wrote ``A/...``): the table
  says which subtype it measured. A name whose own type disagrees keeps it, reported, and is never
  relabelled (D-ingestion T40);
- **Cyrillic look-alikes in the type** (``А``, ``В``), read as Latin and reported: seen in names
  CNIC relays from Russian labs, and a sequence record never has them;
- **a two-digit year by the test year**: 20yy unless that is after the test, then 19yy, reported.
  :func:`af.seq.names.expand_year` needs a collection year within one year of the name's, which a
  serum never has and many antigens lack. Measured on the table store on 5 Dec 2026: 42 rows (39
  CDC sera) are read only by the test year;
- **an underscore in a location as a space.** A sequence name keeps it. Labs write the same place
  both ways on different tables ("HONG_KONG" on newer tables, "HONG KONG" on older ones; 4 places
  in the store), and keeping the underscore would give one virus two names across tables. The
  matcher's location form drops both, so the two still meet;
- **what follows the year** read as a reassortant or an annotation (:func:`split_extra`).

Location *spelling* (KYIV or KIEV, a CJK name, a GISAID alias) is curation, not mechanics. ae
rewrote it through locdb; af leaves the lab's spelling, so that names stay equal to the GISAID
names of the same viruses, until the shared location lookup (workstream 2, task 2.4) exists.

A name that is not type/location/isolate/year is kept as normalised, with the problem reported;
never reinterpreted (ae guesses silently, D-ingestion T22).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from af.seq import names as seq_names

from .rules import RuleTable

_SPACES = re.compile(r"\s+")
_AROUND_SLASH = re.compile(r"\s*/\s*")
_PAREN = re.compile(r"\((.*)\)")


@dataclass
class Name:
    name: str
    reassortant: str = ""
    annotations: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


_TYPE_HOMOGLYPHS = str.maketrans({"\u0410": "A", "\u0412": "B"})  # Cyrillic А, В
_TWO_DIGIT_YEAR = re.compile(r"(\d{2})(?:[\s-]+(.+))?")


def parse(
    raw: str, subtype: str, reassortants: RuleTable, lab: str, *, not_after: int | None = None
) -> Name:
    """``subtype`` is the table's: "A(H1N1)", "A(H3N2)" or "B".

    ``not_after`` (the table's test year) allows a two-digit year: 20yy unless that is later
    than the test, then 19yy. Without it a two-digit year is reported, never guessed from
    today's date.
    """
    text = _SPACES.sub(" ", raw.strip().upper())
    problems = []
    head, slash, rest = text.partition("/")
    if (latin := head.translate(_TYPE_HOMOGLYPHS)) != head:
        # Cyrillic letters that look like A or B (seen in names CNIC relays from Russian labs)
        problems.append(f"name {raw!r}: Cyrillic letter in the type read as {latin.strip()!r}")
        text = latin + slash + rest
    # The type is judged below, against the table; the year by the test year, not a collection date.
    normalised = seq_names.normalise(text)
    if seq_names.SHAPE in normalised.problems:
        return Name(
            normalised.name, problems=[f"name {raw!r}: expected type/location/isolate/year"]
        )
    flu_type, location, isolate, last = normalised.name.split("/")
    paren = normalised.paren
    extra = normalised.extra[: -len(f"({paren})")].strip() if paren else normalised.extra
    prefix = subtype
    if flu_type not in ("A", "B") and not flu_type.startswith("A("):
        problems.append(f"name {raw!r}: unknown type {flu_type!r}")
        prefix = flu_type
    elif flu_type[0] != subtype[0] or (flu_type.startswith("A(") and flu_type != subtype):
        problems.append(f"name {raw!r}: {flu_type} virus on a {subtype} table")
        prefix = flu_type  # keep what the lab wrote; never relabel (D-ingestion T40)
    year = last
    if seq_names.YEAR in normalised.problems:
        short = _TWO_DIGIT_YEAR.fullmatch(last) if not_after is not None else None
        if short is not None and not_after is not None:
            full = 2000 + int(short[1])
            year, extra = str(full if full <= not_after else full - 100), short[2] or ""
            problems.append(f"name {raw!r}: two-digit year {short[1]!r} read as {year}")
        else:
            problems.append(f"name {raw!r}: {last!r} does not start with a four-digit year")
    if seq_names.FIELDS in normalised.problems:
        problems.append(
            f"name {raw!r}: {_fields_between(text, paren)} fields between type and year"
        )
    location = " ".join(location.replace("_", " ").split())  # see the module docstring
    name = Name("/".join((prefix, location, isolate, year)), problems=problems)
    for part in (extra, paren):
        if part:
            reassortant, annotation = split_extra(part, reassortants, lab)
            if reassortant and name.reassortant:
                name.problems.append(
                    f"name {raw!r}: two reassortants {name.reassortant!r}, {reassortant!r}"
                )
            name.reassortant = name.reassortant or reassortant
            if annotation:
                name.annotations.append(annotation)
    return name


def _fields_between(text: str, paren: str) -> int:
    """How many /-separated parts lie between the type and the year, for the problem text."""
    body = _AROUND_SLASH.sub("/", text)
    if paren:
        body = body[: body.rindex("(")].rstrip()
    return len(body.split("/")) - 2


def split_extra(extra: str, reassortants: RuleTable, lab: str) -> tuple[str, str]:
    """Text after the year -> (reassortant, annotation). One of the two is empty."""
    text = extra.strip()
    if (m := _PAREN.fullmatch(text)) is not None:
        text = m[1].strip()
    rule = reassortants.find(text, lab=lab)
    if rule is None:
        return "", text
    regex = re.compile(rule["pattern"], re.IGNORECASE)
    return regex.sub(rule["canonical"], text).upper(), ""
