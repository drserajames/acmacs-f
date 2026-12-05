"""One reader for a substitution token such as ``145R``, ``163-`` or ``nuc123A``.

Four files used to carry their own copy: the group definitions, the local clades, the
old-file importer and the tree trim rules. They accept one grammar and differ in three
things, each a parameter here and each used by the caller that needs it:

* ``nucleotide``: a ``nuc`` prefix makes the locus a nucleotide one (local clades).
* ``stop``: ``*`` is a legal residue (trim rules, which name a state on a tree branch). A
  group or a local clade never means a stop codon, and ``AlignedSequence`` writes an unread
  codon ``X``, so there ``*`` would match nothing and is better refused.
* ``ignore_case``: lower case is read as upper case (hand-written local clades).

The position is 1-based, with no sign and no leading zero, so ``0A`` and ``007A`` are not
positions. The residue is one letter or ``-`` (a deletion).
"""

from __future__ import annotations

import re
from functools import cache

from af.clades.coordinates import Position


@cache
def _pattern(nucleotide: bool, stop: bool, ignore_case: bool) -> re.Pattern[str]:
    prefix = "(?P<nuc>nuc)?" if nucleotide else ""
    residue = "[A-Z*-]" if stop else "[A-Z-]"
    return re.compile(
        rf"{prefix}(?P<position>[1-9][0-9]*)(?P<state>{residue})",
        re.IGNORECASE if ignore_case else 0,
    )


def parse_token(
    token: str, *, nucleotide: bool = False, stop: bool = False, ignore_case: bool = False
) -> Position | None:
    """The locus a whole token names, or None when it is not one.

    The residue comes back upper-cased only when ``ignore_case`` allowed it to be lower.
    """
    matched = _pattern(nucleotide, stop, ignore_case).fullmatch(token)
    if matched is None:
        return None
    state = matched["state"].upper() if ignore_case else matched["state"]
    if nucleotide and matched["nuc"]:
        return Position("nuc", int(matched["position"]), state)
    return Position("aa", int(matched["position"]), state)
