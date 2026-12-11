"""Strain-name normalisation, shared by the sequence store and the table parsers.

One implementation, because a sequence and a table antigen for the same virus must
produce the *same* string or the two never match. The table reader
(:func:`af.tables.names.parse`) calls :func:`normalise` for every name and adds only what a
table knows and a sequence record does not: the table's subtype as the prefix, Cyrillic look-alike
letters in the type, the table's test year for a two-digit year, an underscore in a location read as
a space, and the reassortant rules for what follows the year. Before 5 Dec 2026 the table reader had
its own copy of these rules, and the copies had drifted apart: it stripped zeros from a whole
alphanumeric isolate, which a GISAID name keeps, so some antigens never met their sequences.

What it does, and nothing more:

- write a Unicode hyphen (U+2010, U+2011) as ``-``;
- upper-case, collapse whitespace, drop spaces around ``/``;
- split into type / location / isolate / year;
- strip the isolate's leading zeros (``02`` -> ``2``);
- write a hyphen inside a location as a space;
- split off whatever follows the year, for the caller to interpret;
- write a two-digit year with its century, **only** when the caller gives the collection
  year and exactly one century puts the name within a year of it (:func:`expand_year`).

What it deliberately does not do:

- **Rewrite a location's spelling.** ae resolved every location through locdb, which
  meant two accepted aliases of one place produced two different strain names, and the
  name depended on a database that is hard to audit. af keeps what the submitter wrote,
  so a sequence name and a table name agree by construction. The location *lookup*
  (coordinates, country, region) is separate and lives in :mod:`af.seq.locations`.
- **Guess at a name it cannot parse.** A name of the wrong shape is returned as it
  came, with a problem recorded. ae reinterpreted such names silently, which turned an
  extra slash into a wrong isolate and, in one shape, read part of the isolate as the
  year. Reporting beats guessing: an unparsable name is usually a submitter's typo that
  someone should see.

Problem codes are stable identifiers, not prose, so a caller can count them per rule
and a store can report them per pull.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# Problem codes. Stable: they appear in counts, reports and provenance.
SHAPE = "name.shape"  # fewer than four /-separated parts
TYPE_UNKNOWN = "name.type"  # first part is not A, A(HxNy) or B
TYPE_MISMATCH = "name.type_mismatch"  # name's type disagrees with the source's
YEAR = "name.year"  # last part does not start with a four-digit year
FIELDS = "name.fields"  # more than two parts between type and year
EXTRA_SLASH_IN_PAREN = "name.extra_slash_in_paren"  # trailing "(...)" held a slash

_SPACES = re.compile(r"\s+")
_AROUND_SLASH = re.compile(r"\s*/\s*")
_YEAR_AND_EXTRA = re.compile(r"(\d{4})(?:[\s-]+(.+))?")
_TWO_DIGIT_YEAR_AND_EXTRA = re.compile(r"(\d{2})(?:[\s-]+(.+))?")
_PAREN_TAIL = re.compile(r"\s*\(([^()]*)\)\s*$")
_TYPE = re.compile(r"A\([^)]*\)|[ABCD]")
# Unicode hyphens (U+2010 HYPHEN, U+2011 NON-BREAKING HYPHEN) look like "-" and are typed by
# word processors, but compare unequal: one table's isolate written with U+2011 made one antigen
# two and met no sequence (Sarah, 11 Dec 2026). Dashes (en, em, minus) are not hyphens and stay.
_HYPHENS = str.maketrans({"‐": "-", "‑": "-"})


@dataclass
class Name:
    """A normalised name, what was left over, and what went wrong.

    ``extra`` is the text after the year, uninterpreted: the caller decides whether it
    is a reassortant or an annotation, because that needs a rule table this module does
    not own. ``problems`` holds :data:`SHAPE` and friends, in the order found.
    """

    name: str
    extra: str = ""
    problems: list[str] = field(default_factory=list)
    #: The two digits the name was written with, when :func:`expand_year` gave them a century.
    two_digit_year: str = ""
    #: The trailing parenthesised group, without its brackets. It is also the end of ``extra``;
    #: kept apart so a caller that reads the two parts differently need not re-parse ``extra``.
    paren: str = ""

    @property
    def ok(self) -> bool:
        return not self.problems


def normalise(raw: str, subtype: str | None = None, *, collected: int | None = None) -> Name:
    """Normalise one strain name.

    ``subtype`` is what the *source* says the virus is ("A(H1N1)", "A(H3N2)", "B"):
    the table it came from, or the GISAID query that returned it. When the name
    disagrees, the name wins and :data:`TYPE_MISMATCH` is recorded — relabelling a
    virus to match the file it arrived in loses the evidence that something is wrong.
    Pass ``None`` when the source does not say.

    ``collected`` is the record's collection year, when there is one: with it, a two-digit
    year is written in full where :func:`expand_year` can choose the century. Without it a
    two-digit year stays as written, flagged :data:`YEAR`, as before.
    """
    text = _AROUND_SLASH.sub("/", _SPACES.sub(" ", raw.strip().translate(_HYPHENS)).upper())
    problems: list[str] = []

    # A trailing "(...)" comes off BEFORE the split: it can itself contain a slash,
    # e.g. a name ending "(23/228)", and splitting first turns the year into part of
    # the isolate. Measured on real pulls: 38 names, of which 35 are repaired by this.
    paren = ""
    if (match := _PAREN_TAIL.search(text)) is not None:
        paren = match.group(1).strip()
        if "/" in paren:
            problems.append(EXTRA_SLASH_IN_PAREN)
        text = _PAREN_TAIL.sub("", text)

    parts = text.split("/")
    if len(parts) < 4:
        return Name(_rejoin(text, paren), problems=[SHAPE, *problems], paren=paren)

    flu_type, *middle, last = parts

    if _TYPE.fullmatch(flu_type) is None:
        problems.append(TYPE_UNKNOWN)
    elif subtype is not None and flu_type != subtype and flu_type != subtype[0]:
        problems.append(TYPE_MISMATCH)

    two_digit = ""
    if (match := _YEAR_AND_EXTRA.fullmatch(last)) is not None:
        year, extra = match.group(1), match.group(2) or ""
    elif (
        collected is not None
        and (short := _TWO_DIGIT_YEAR_AND_EXTRA.fullmatch(last)) is not None
        and (full := expand_year(short.group(1), collected)) is not None
    ):
        two_digit, year, extra = short.group(1), str(full), short.group(2) or ""
    else:
        problems.append(YEAR)
        year, extra = last, ""

    if len(middle) == 2:
        location, isolate = middle
    else:
        # A lab or centre code between the location and the isolate is the common
        # cause. Joining with "-" is what the old pipeline needed doing by hand.
        problems.append(FIELDS)
        location, isolate = middle[0], "-".join(middle[1:])

    # Collapse after replacing: "X - Y" must become "X Y", not "X  Y", or a second pass
    # would give a different answer (normalise must be idempotent).
    location = " ".join(location.replace("-", " ").split())
    isolate = strip_padding(isolate)

    if paren:
        extra = f"{extra} ({paren})".strip()
    return Name("/".join((flu_type, location, isolate, year)), extra, problems, two_digit, paren)


def expand_year(digits: str, collected: int) -> int | None:
    """The four-digit year a two-digit name year means, judged by the collection year.

    The century is the one that puts the name within one year of the collection: the year
    after covers the season convention (collected in December, named for the next year), the
    year before a name given at isolation. Centuries are a hundred years apart, so at most one
    fits. When none does, the digits are probably not a year at all (an isolate code or a
    serial where the year should be, a "-LIKE" lab name), and None is returned rather than a
    guess. Never by today's date (design rule 7): ae wrote 20yy, which reads a 1998 virus's
    "98" as 2098 and a serial "90" as 2090.
    """
    yy = int(digits)
    fits = [c + yy for c in (1900, 2000) if abs(c + yy - collected) <= 1]
    return fits[0] if len(fits) == 1 else None


def loose_key(text: str) -> str:
    """``text`` with only its letters and digits, upper case, accents dropped: one place however
    it is spaced or punctuated ("COTE D'IVOIRE" and "COTE DIVOIRE", "LA SERENA" and "LASERENA").

    Letters of every script are kept. Some CNIC places are known only by their Chinese name, and a
    key of ASCII letters alone makes every such name the empty string, so distinct places (or a
    place and nothing at all) compare equal. That once produced three fake CNIC duplicates.
    """
    decomposed = unicodedata.normalize("NFKD", text.upper())
    return "".join(c for c in decomposed if c.isalnum() and not unicodedata.combining(c))


def strip_padding(isolate: str) -> str:
    """Drop leading zeros from every all-digit part of an isolate.

    Labs pad isolate numbers, so ``02`` and ``2`` are one virus and must give one
    name. The padding can sit in the last part of a joined isolate as easily as in a
    plain one, and leaving it there would reintroduce exactly the duplicate the rule
    exists to prevent. A part that is not all digits is left alone: its zeros may be
    part of a code.

    Public because a table's abbreviated serum is matched to the table's antigens by isolate
    (:func:`af.tables.abbrev.match_readings`), and the antigen's isolate has been through this:
    the serum's must be too, or a padded inner part ("12-0034") never meets its antigen.
    """
    parts = [(part.lstrip("0") or "0") if part.isdigit() else part for part in isolate.split("-")]
    return "-".join(parts)


def _rejoin(text: str, paren: str) -> str:
    """Put a parenthesised tail back on a name that could not be parsed."""
    return f"{text} ({paren})" if paren else text
