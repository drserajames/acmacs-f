"""When is an antigen or serum in one table the same as one in another?

One copy of the rule, used by the chain merge, the serology store (workstream 10) and map
matching (workstream 8). It is ae's strict matching (`ae/cc/chart/v3/common.cc:203-262`),
which reproduces today's chains exactly (notes/chains/STATUS.md).

A key of None means "never the same as anything": a DISTINCT point, an antigen with no
passage, a serum with no id. Such points become new points in every table that has them.
"""

from __future__ import annotations

AntigenKey = tuple[str, str, tuple[str, ...], str]
SerumKey = tuple[str, str, tuple[str, ...], str]


def spelling_key(name: str) -> str:
    """A name with punctuation and spacing dropped, upper case; letters of every script kept.

    The one copy of this reduction (`af.chain.bridge`, `af.chain.reference`). af keeps each lab's
    spelling of a location (DECISIONS 24 Sep 2026: no locdb rewrites), where the older pipeline
    rewrote names, so one virus is COTE D'IVOIRE on one side and COTE DIVOIRE on the other, or
    LASERENA and LA SERENA. `str.isalnum` keeps the letters and digits of ANY script, because some
    locations are known only by a name written in Chinese characters and an ASCII-only reduction
    (the former `[^A-Z0-9]`) deleted those names entirely, making one key of several places.

    It is deliberately looser than an identity: two strains differing only in punctuation collide.
    Every caller therefore uses it as a LATER stage than the exact key, and pairs only keys that
    are unique on both sides (`af.chain.reference.staged_pairs`) or counts the collision
    (`af.chain.bridge`). Measured over the four validation rounds before it replaced the ASCII-only
    form: 84 chart pairs, 308,470 points, 0 pairings changed; and in the chain bridge, 6,829 seed
    antigens and 15 sera of the dataset the collisions live in, 0 changed
    (notes/chains/DEDUP-PAIRING-SURVEY.md §6-7).
    """
    return "".join(ch for ch in name.upper() if ch.isalnum())


def place_respelled(name: str) -> str:
    """A strain name whose PLACE alone is reduced by `spelling_key`; other fields untouched.

    Only the place is respelled between labs, and reducing the whole name would merge an isolate
    number into it. A name with fewer than three `/` fields is returned unchanged: there is no
    place to reduce, and guessing one would key unrelated names together.
    """
    parts = name.split("/")
    if len(parts) < 3:
        return name
    return "/".join([parts[0], spelling_key(parts[1]), *parts[2:]])


def antigen_identity(
    name: str, reassortant: str, annotations: tuple[str, ...] | list[str], passage: str
) -> AntigenKey | None:
    """(name, reassortant, annotations, passage). The passage includes its date, as ae writes it
    ("MDCK2/SIAT1 (2016-05-12)"), so two harvests of one isolate are different antigens."""
    annotations = tuple(annotations)
    if "DISTINCT" in annotations or not passage:
        return None
    return (name, reassortant, annotations, passage)


def serum_identity(
    name: str, reassortant: str, annotations: tuple[str, ...] | list[str], serum_id: str
) -> SerumKey | None:
    """(name, reassortant, annotations, serum id). The serum's passage is not part of it."""
    annotations = tuple(annotations)
    if "DISTINCT" in annotations or not serum_id:
        return None
    return (name, reassortant, annotations, serum_id)
