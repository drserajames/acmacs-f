"""A report tree drawn on AD/ae's own weekly tree, with af's clades and af's records.

Sarah, 10 Dec 2026 (Q635-Q638): the Dec 2026 TC1 report uses AD/ae's latest weekly tree output
instead of an af-built tree ("We can't match AD/ae performance with af"), with af's clades, and
with the extra records attached the way AD/ae attaches them. This module is that tree source: a
second :class:`~af.tree.draw.stage.TreeSource` beside the store version, so nothing in the figure
code changes.

What it reads:

- the ae tree file (``<subtype>.asr.after-2021.tjz``, ae's ``phylogenetic-tree-v3``: xz JSON),
  checked against the sha256 the round config names. It supplies the **topology**, the **branch
  lengths** and, for every node, the **ancestral amino acids** (``a``) and the amino-acid
  substitutions on the branch into it (``A``, the same full-HA numbering as af's ``aa``);
- an af tree version (the round's own report tree), which supplies each **record**: its leaf id,
  name, date, continent, flags and **af's clade**, and the clade hierarchy the brackets use.

How AD/ae's tree becomes af's records. ae builds one leaf per distinct sequence, then
``tree-to-json --populate`` (ae ``cc/tree/tree.cc`` ``Tree::populate_with_duplicates``) adds every
other record with that sequence as a **sibling under the original leaf's parent, with the
original's branch length**. So all the leaves of one sequence hash share a parent and an edge
(measured on 2026-1204 H3: 10,209 groups, all of them). Here the af records whose aligned sequence
has that hash (ae's hash, :func:`af.seq.ae_hash.ae_hash`) take the group's leaves' places, so the
rows keep AD's order (Q638, 00 10 Dec 2026: AD's rows were measured to move by up to 1,461 when a
whole group was put in its first leaf's place):

1. a record goes to the group leaf naming the same isolate (place/number/year): first a leaf spelled
   exactly as the record is, then, for the records left, a leaf whose spelling-reduced isolate is
   the record's (:func:`af.chart.identity.spelling_key`, a later stage than the exact key, as its
   other callers use it), preferring one no record has taken yet. AD's tree can hold two spellings
   of one isolate with one sequence (``P-1`` and ``P1``): reduced first, every record of both went
   to the first and the other was not drawn. Measured on the 2026-1204 trees with the Dec TC1
   records: rows out of AD's order 62 -> 13 over the three subtypes, 47 more AD leaves drawn;
2. the records left go one each, by date then leaf id, to the group's leaves left, in tree order;
3. records still left go after the group's last leaf.

An ae leaf given no record is not drawn, and an internal node left with no leaf is removed; both
are counted, and the leaves are listed. An af record whose sequence is not in the tree is not
drawn, and is counted.

What it refuses: a tree file whose sha256 or format is not the one named; a sequence hash whose
leaves sit under more than one parent (the populate shape above does not hold); a leaf name
without ae's hash; and a tree with no leaf matched (design rule 1).
"""

from __future__ import annotations

import collections
import json
import lzma
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from af.store import Store, StoreRef
from af.util.artefacts import sha256_path

from .cache import canonical
from .model import DrawTree
from .store import StoreTree, load_version

TJZ_VERSION = "phylogenetic-tree-v3"
HASH = re.compile(r"_([0-9A-F]{8})$")
"""ae ends every leaf name in ``_<hash>``, 8 upper-case hex digits (af.report.compare.ae_hash)."""
ISOLATE = re.compile(r"^(?:[AB](?:\([^)]*\))?/)?(.*/\d{4})(?=_|$)")
"""The isolate in either spelling: af's ``<type>/<place>/<number>/<year>`` and ae's
``<place>/<number>/<year>_<passage>_<hash>`` (the year is the last four digits before ``_``)."""


def spelled(name: str) -> str:
    """The isolate as written (upper case): the exact key, matched before :func:`isolate`."""
    m = ISOLATE.match(name.upper())
    return m.group(1) if m else name.upper()


def isolate(name: str) -> str:
    """An isolate key both sides' names reduce to; a name of neither shape keys as itself."""
    from af.chart.identity import spelling_key

    return spelling_key(spelled(name))


class AeWeeklyError(ValueError):
    """The tree file, or its fit to the af records, is not what the round config says."""


@dataclass(frozen=True)
class AeNode:
    """One node of the ae tree in pre-order. ``parent`` is -1 for the root."""

    parent: int
    edge: float
    aa: str | None
    aa_subs: tuple[str, ...]
    name: str | None  # leaves only


def read_tjz(path: Path, sha256: str) -> list[AeNode]:
    """The ae tree in pre-order, children in the file's (ladderized) order. Iterative: deep."""
    actual = sha256_path(path)
    if actual != sha256:
        raise AeWeeklyError(f"{path}: sha256 {actual}, the round config names {sha256}")
    raw = path.read_bytes()
    doc = json.loads(lzma.decompress(raw) if raw[:6] == b"\xfd7zXZ\x00" else raw)
    version = doc.get("  version")
    if version != TJZ_VERSION:
        raise AeWeeklyError(f"{path}: format {version!r}, not {TJZ_VERSION!r}")
    nodes: list[AeNode] = []
    stack: list[tuple[dict[str, Any], int]] = [(doc["tree"], -1)]
    while stack:
        node, parent = stack.pop()
        me = len(nodes)
        children = node.get("t") or []
        nodes.append(
            AeNode(
                parent=parent,
                edge=float(node.get("l") or 0.0),
                aa=node.get("a") or None,
                aa_subs=tuple(node.get("A") or ()),
                name=None if children else str(node["n"]),
            )
        )
        stack.extend((child, me) for child in reversed(children))
    return nodes


def leaf_hash(name: str) -> str:
    m = HASH.search(name)
    if not m:
        raise AeWeeklyError(f"ae leaf {name!r} does not end in ae's sequence hash")
    return m.group(1)


@dataclass
class Combined:
    """The drawn tree and what it took to make it (every number is reported, rule 1 and 9)."""

    tree: DrawTree
    counts: dict[str, int]
    dropped: list[str]  # ae leaf names given no af record, in tree order


def combine(
    nodes: list[AeNode], af: StoreTree, hashes: Mapping[str, str], subtype: str
) -> Combined:
    """AD/ae's topology with af's records in place of ae's, as ae itself attaches them."""
    t = af.tree
    index = {str(t.leaf_id[i]): i for i in t.leaves()}  # a leaf always has an id
    by_hash: dict[str, list[str]] = collections.defaultdict(list)
    for leaf, h in hashes.items():
        if leaf in index:
            by_hash[h].append(leaf)
    for leaves in by_hash.values():
        leaves.sort(key=lambda leaf: (t.date[index[leaf]] or "", leaf))

    parent_of_hash: dict[str, int] = {}
    group: dict[str, list[int]] = collections.defaultdict(list)  # hash -> its leaves, tree order
    ae_leaves = 0
    for i, node in enumerate(nodes):
        if node.name is None:
            continue
        ae_leaves += 1
        h = leaf_hash(node.name)
        seen = parent_of_hash.setdefault(h, node.parent)
        if seen != node.parent:
            raise AeWeeklyError(
                f"sequence {h} has leaves under two parents (nodes {seen} and {node.parent}): "
                "not the shape ae's populate_with_duplicates makes"
            )
        group[h].append(i)
    slot, placed = place(nodes, group, by_hash, {r: str(t.name[index[r]]) for r in index})
    dropped = [str(n.name) for i, n in enumerate(nodes) if n.name is not None and i not in slot]

    # keep[i]: node i holds a drawn leaf (pre-order: children come after their parent)
    keep = [False] * len(nodes)
    for i in reversed(range(len(nodes))):
        if i in slot:
            keep[i] = True
        if keep[i] and nodes[i].parent >= 0:
            keep[nodes[i].parent] = True
    if not keep[0]:
        raise AeWeeklyError("no ae leaf has an af record with its sequence: nothing to draw")

    children: list[list[int]] = [[] for _ in nodes]
    for i, node in enumerate(nodes):
        if node.parent >= 0 and keep[i]:
            children[node.parent].append(i)

    cols: dict[str, list[Any]] = {k: [] for k in ("parent", "edge", "leaf_id", "name", "date")}
    for k in ("date_precision", "continent", "clade", "aa", "aa_subs"):
        cols[k] = []
    aa_differs = 0

    def add(
        parent: int, edge: float, aa: str | None, subs: tuple[str, ...], leaf: str | None
    ) -> int:
        cols["parent"].append(parent)
        cols["edge"].append(edge)
        cols["aa"].append(aa)
        cols["aa_subs"].append(list(subs))
        j = index[leaf] if leaf is not None else None
        for k in ("leaf_id", "name", "date", "date_precision", "continent", "clade"):
            cols[k].append(None if j is None else getattr(t, k)[j])
        return len(cols["parent"]) - 1

    stack: list[tuple[int, int]] = [(0, -1)]
    while stack:
        i, new_parent = stack.pop()
        node = nodes[i]
        if node.name is None:
            me = add(new_parent, 0.0 if new_parent < 0 else node.edge, node.aa, node.aa_subs, None)
            stack.extend((c, me) for c in reversed(children[i]))
            continue
        for leaf in slot[i]:
            add(new_parent, node.edge, node.aa, node.aa_subs, leaf)
            if t.aa[index[leaf]] != node.aa:
                aa_differs += 1

    tree = DrawTree(subtype=subtype, **cols)
    drawn = len(tree.leaves())
    counts = {
        "ae_leaves": ae_leaves,
        "ae_sequences": len(parent_of_hash),
        "ae_leaves_not_drawn": len(dropped),
        "ae_leaves_without_af_record": sum(len(group[h]) for h in group if h not in by_hash),
        "ae_sequences_without_af_record": sum(1 for h in group if h not in by_hash),
        "ae_leaves_of_drawn_sequences_given_no_record": sum(
            1 for h in group if h in by_hash for i in group[h] if i not in slot
        ),
        **placed,
        "ae_internal_nodes": sum(1 for n in nodes if n.name is None),
        "internal_nodes_removed": sum(
            1 for i, n in enumerate(nodes) if n.name is None and not keep[i]
        ),
        "af_records": len(index),
        "af_records_without_sequence_hash": len(index) - sum(1 for leaf in index if leaf in hashes),
        "af_records_drawn": drawn,
        "af_records_not_in_ae_tree": len(index) - drawn,
        "af_records_aa_differs_from_ae": aa_differs,
    }
    return Combined(tree, counts, dropped)


def nearest_sequences(store: Store, ref: StoreRef) -> StoreRef:
    """The sequences version nearest ``ref`` upstream: the one the tree's records were last
    checked against. A relabelled tree names a newer version than its source build rests on
    (measured on a Dec 2026 H3 report tree: the nearer one held every record, the older one
    lacked 1,003, and no shared record's hash differed), so "every sequences version under it"
    is ambiguous where "the nearest" is not. Two at the same distance is an error."""
    from af.report.provenance import upstream_refs

    level, seen = [ref], {ref}
    while level:
        found = sorted({r for r in level if r.kind == "sequences"}, key=str)
        if len(found) == 1:
            return found[0]
        if found:
            raise AeWeeklyError(f"{ref}: {len(found)} sequences versions at the same distance")
        nxt = [u for r in level for u in upstream_refs(store, r) if u not in seen]
        seen.update(nxt)
        level = nxt
    raise AeWeeklyError(f"{ref} rests on no sequences version")


def place(
    nodes: list[AeNode],
    group: Mapping[str, list[int]],
    by_hash: Mapping[str, list[str]],
    name: Mapping[str, str],
) -> tuple[dict[int, list[str]], dict[str, int]]:
    """Which af records take which ae leaf's place (the three steps in the module docstring).

    Returns ae leaf index -> its records (leaves given none are absent) and the count per step.
    """
    slot: dict[int, list[str]] = {}
    counts = {"af_records_by_isolate": 0, "af_records_by_order": 0, "af_records_after_group": 0}
    for h, records in by_hash.items():
        leaves = group.get(h)
        if not leaves:
            continue
        rest = list(records)
        for key in (spelled, isolate):  # the exact spelling first, then the reduced one
            # key -> its leaves, tree order
            at: dict[str, list[int]] = collections.defaultdict(list)
            for i in leaves:
                at[key(str(nodes[i].name))].append(i)
            left = []
            for r in rest:
                mine = at.get(key(name[r]))
                if not mine:
                    left.append(r)
                    continue
                # a leaf of the isolate no record has taken yet, else its first
                i = next((i for i in mine if i not in slot), mine[0])
                slot.setdefault(i, []).append(r)
                counts["af_records_by_isolate"] += 1
            rest = left
        empty = [i for i in leaves if i not in slot]
        for i, r in zip(empty, rest, strict=False):
            slot[i] = [r]
            counts["af_records_by_order"] += 1
        extra = rest[len(empty) :]
        if extra:
            last = max(i for i in leaves if i in slot)
            slot[last].extend(extra)
            counts["af_records_after_group"] += len(extra)
    return slot, counts


def af_hashes(store: Store, ref: StoreRef, leaf_ids: list[str]) -> dict[str, str]:
    """ae's hash per af record, from the nearest sequences version under the af tree."""
    from af.report.compare.ae_hash import leaf_hashes

    hashes, _ = leaf_hashes(store, nearest_sequences(store, ref), leaf_ids)
    return hashes


@dataclass(frozen=True)
class AeWeeklyTree:
    """AD/ae's weekly tree with af's records and clades (a :class:`~af.tree.draw.stage.TreeSource`).

    ``clades`` is the af tree version that supplies the records and their clades; ``tjz`` and
    ``sha256`` the ae tree file. Both are recorded in the figure's provenance."""

    store: Path
    clades: StoreRef
    tjz: Path
    sha256: str

    def combined(self) -> tuple[Combined, StoreTree]:
        store = Store.open(self.store)
        af = load_version(store.resolve(self.clades, verify=True))
        ids = [str(af.tree.leaf_id[i]) for i in af.tree.leaves()]
        hashes = af_hashes(store, self.clades, ids)
        return combine(read_tjz(self.tjz, self.sha256), af, hashes, af.tree.subtype), af

    def load(self) -> StoreTree:
        c, af = self.combined()
        drawn = {str(c.tree.leaf_id[i]) for i in c.tree.leaves()}
        return StoreTree(
            tree=c.tree,
            parents=af.parents,
            clade_set_version=af.clade_set_version,
            titrated_by={k: v for k, v in af.titrated_by.items() if k in drawn},
            flags={k: v for k, v in af.flags.items() if k in drawn},
            inputs={**af.inputs, "ae_weekly_tree": "sha256:" + self.sha256},
            branch_scale="ml",  # CMAPLE's branch lengths: substitutions per site
        )

    def identity(self) -> dict[str, Any]:
        return {"ae_weekly_tree": "sha256:" + self.sha256, "clades": canonical(self.clades)}

    def refs(self) -> list[StoreRef]:
        return [self.clades]


def main(argv: list[str] | None = None) -> int:
    """Counts for the declarations: ``python -m af.tree.draw.ae_weekly <trees.toml> <store>``."""
    import argparse

    from af.util.config import load_config

    from .roundconfig import TreesConfig, ae_weekly_source

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("store", type=Path)
    parser.add_argument("--dropped", type=Path, help="write the dropped ae leaf names here")
    args = parser.parse_args(argv)
    config = load_config(args.config, TreesConfig)
    out: dict[str, Any] = {}
    dropped: dict[str, list[str]] = {}
    for subtype in config.subtypes:
        source = ae_weekly_source(config, subtype, args.store)
        if source is None:
            continue
        c, _ = source.combined()
        out[subtype] = {"tjz": str(source.tjz), "sha256": source.sha256,
                        "clades": str(source.clades), **c.counts}  # fmt: skip
        dropped[subtype] = c.dropped
    if not out:
        raise AeWeeklyError(f"{args.config}: no subtype sets ae_weekly")
    print(json.dumps(out, indent=1))
    if args.dropped is not None:
        args.dropped.write_text(json.dumps(dropped, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
