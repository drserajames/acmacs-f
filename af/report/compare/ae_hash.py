"""ae's sequence hash, so af's tree leaves can be matched to an ae reference tree by sequence.

ae writes a tree leaf as ``<name>_<passage>_<hash>``, the hash being xxHash32 (seed 0) of the
aligned nucleotide sequence as 8 upper-case hex digits (ae ``cc/utils/hash.hh``,
``sequences/align.cc`` ``calculate_hash``). Computed over af's ``nuc_aligned`` it reproduces
ae's: measured on 2,000 random af H1 sequences against the Sep 2026 report tree, 1,450 hit, 526
were strains not in that tree, and 24 (1.2%) were in it under another hash (another passage or
accession of the strain; trimming gaps rescued none). Matching on it pairs the same sequence
whatever either side calls the strain, which a name join cannot: af keeps a leaf per isolate,
ae one per identical sequence, named by one of them.

ae compatibility only: nothing in af's own figures depends on it. Pure Python, measured at
1.4 s per 10,000 sequences of ~1,650 nt.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from af.seq.ae_hash import ae_hash as ae_hash  # moved to af.seq; re-exported here
from af.seq.ae_hash import xxh32 as xxh32
from af.store import Store, StoreRef

REFERENCE_HASH = re.compile(r"_([0-9A-F]{8})$")
"""The hash at the end of an ae leaf id (``<name>_<passage>_1A2B3C4D``)."""


def reference_hash(leaf_id: str) -> str | None:
    """The hash an ae leaf id ends in, or None."""
    m = REFERENCE_HASH.search(leaf_id)
    return m.group(1) if m else None


def leaf_key(leaf_id: str) -> tuple[str, str | None] | None:
    """(epi_isl, accession) of an af leaf id ``EPI_ISL_<n>|<accession>``, or None."""
    epi, sep, accession = leaf_id.partition("|")
    if not epi.startswith("EPI_ISL_"):
        return None
    return epi, (accession or None) if sep else None


def sequences_under(store: Store, ref: StoreRef) -> list[StoreRef]:
    """The sequences versions a store version was built from, followed upstream."""
    from af.report.provenance import upstream_refs

    found, queue, seen = [], [ref], set()
    while queue:
        current = queue.pop()
        if current in seen:
            continue
        seen.add(current)
        if current.kind == "sequences":
            found.append(current)
            continue
        queue.extend(upstream_refs(store, current))
    return sorted(set(found), key=str)


def nearest_sequences(store: Store, ref: StoreRef) -> StoreRef:
    """The sequences version nearest ``ref`` upstream (breadth first).

    A relabelled tree names a newer sequences version than its source build rests on, so a tree
    can rest on two (the Dec 2026 H3 report tree: the nearer one holds every leaf, the older one
    lacked 1,003, and no shared leaf's hash differed). The nearer is the one its leaves were last
    checked against. None, or two at the same distance, is an error. Kept apart from
    af.tree.draw.ae_weekly's copy on purpose: this harness must not share code with what it checks.
    """
    from af.report.provenance import upstream_refs

    level, seen = [ref], {ref}
    while level:
        found = sorted({r for r in level if r.kind == "sequences"}, key=str)
        if len(found) == 1:
            return found[0]
        if found:
            raise ValueError(f"{ref}: {len(found)} sequences versions at the same distance")
        level = [u for r in level for u in upstream_refs(store, r) if u not in seen]
        seen.update(level)
    raise ValueError(f"{ref} rests on no sequences version")


def leaf_hashes(
    store: Store, sequences: StoreRef, leaf_ids: Iterable[str]
) -> tuple[dict[str, str], int]:
    """ae hash per af leaf id from ``sequences``; also how many ids had no aligned sequence."""
    from af.seq.processed import read_table

    wanted = {key: leaf for leaf in leaf_ids if (key := leaf_key(leaf))}
    table = read_table(store, sequences, "sequences", ["epi_isl", "accession", "nuc_aligned"])
    out: dict[str, str] = {}
    for epi, accession, nuc in zip(
        *(table[c].to_pylist() for c in ("epi_isl", "accession", "nuc_aligned")), strict=True
    ):
        leaf = wanted.get((epi, accession))
        if leaf is not None and nuc:
            out[leaf] = ae_hash(nuc)
    return out, len(wanted) - len(out)


def figure_hashes(
    store: Store | None, doc: dict[str, Any]
) -> tuple[dict[str, str] | None, dict[str, Any]]:
    """ae hash per drawn leaf of an af tree figure, or None when its leaves are not EPI keyed.

    A tree whose leaf ids are ``EPI_ISL_<n>|<accession>`` is matched by sequence, so the store is
    then required (missing inputs are fatal): the sequences are the single sequences version the
    figure's tree version was built from (the nearest one: :func:`nearest_sequences`). Returns
    the hashes and what they came from.
    """
    ids = [str(leaf["id"]) for leaf in doc["tree"]["leaves"] if leaf["shown"]]
    if not any(leaf_key(i) for i in ids):
        return None, {}
    if store is None:
        raise ValueError(f"{doc.get('title')!r}: leaves are EPI_ISL keyed; --store is needed to "
                         "match them to the reference by sequence")  # fmt: skip
    trees = [StoreRef.from_json(r) for r in doc["provenance"].get("store_refs", [])
             if r.get("kind") == "trees"]  # fmt: skip
    if len(trees) != 1:
        raise ValueError(f"{doc.get('title')!r}: {len(trees)} tree store refs; exactly one needed")
    sequences = nearest_sequences(store, trees[0])
    hashes, without = leaf_hashes(store, sequences, ids)
    return hashes, {"sequences_version": str(sequences), "leaves_without_sequence": without}
