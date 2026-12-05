"""Cut a built tree down to a keep list, and prove the cut changed nothing else.

Why this exists: a tree can be built on a wider set of leaves than it is meant to show, so that the
extra leaves give the builder context, and then cut to the leaves it shows. This is the order of the
shipped (AD) weekly tree: CMAPLE re-optimises on everything, and only then is the tree cut to the
subtree the report draws. Building on the report's leaves alone is a different experiment, so a
fidelity run that wants AD's order cuts after the build, here.

The cut is :meth:`af.tree.model.Tree.prune`: leaves not on the list go, and a node left with one
child is spliced out with its branch length added to the child's. Nothing is re-estimated. The cut
tree is exactly the built tree *restricted* to the kept leaves, and :func:`check_restriction` checks
that on the trees as written, so a cut that moved anything fails the step rather than being
trusted.

Design rule 1 holds: every listed leaf must be in the built tree. A listed leaf the build did not
place (dropped before the build, or not in the alignment) is an error that names it, never a
silent shrink of the list. The outgroup must be on the list, so the cut tree stays rooted on it.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from af.tree.model import Node, Tree

MASK = (1 << 64) - 1


class KeepListError(ValueError):
    """The keep list is malformed, or names leaves the built tree does not hold."""


class RestrictionError(ValueError):
    """The cut tree is not the built tree restricted to the kept leaves."""


def read_keep_list(path: Path) -> list[str]:
    """Leaf keys, one per line. Blank lines and lines starting with ``#`` are ignored.

    A repeated key is an error: a list with duplicates was not made the way its author thinks.
    """
    keys: list[str] = []
    for line in path.read_text().splitlines():
        text = line.strip()
        if text and not text.startswith("#"):
            keys.append(text)
    if not keys:
        raise KeepListError(f"{path}: the keep list names no leaves")
    repeated = sorted(key for key, n in Counter(keys).items() if n > 1)
    if repeated:
        raise KeepListError(f"{path}: {len(repeated)} leaves listed twice, e.g. {repeated[:3]}")
    return keys


@dataclass(frozen=True)
class CutRecord:
    """What the cut did, for build.json and tree.json."""

    list_sha256: str
    leaves_before: int
    kept: int
    removed: int

    def to_json(self) -> dict[str, object]:
        return {
            "list_sha256": self.list_sha256,
            "leaves_before": self.leaves_before,
            "kept": self.kept,
            "removed": self.removed,
        }


def cut_to_keep_list(tree: Tree, keep: list[str], outgroup: str, list_sha256: str) -> CutRecord:
    """Cut ``tree`` in place to the leaves of ``keep``. Every one must be a leaf of the tree."""
    present = {leaf.name for leaf in tree.leaves() if leaf.name}
    missing = sorted(set(keep) - present)
    if missing:
        raise KeepListError(
            f"{len(missing)} of the {len(keep)} leaves to keep are not in the built tree, "
            f"e.g. {missing[:3]}; a cut cannot keep what the build did not place"
        )
    if outgroup not in keep:
        raise KeepListError(
            f"the outgroup {outgroup!r} is not on the keep list; the cut tree would lose its root"
        )
    before = len(present)
    removed = tree.prune(keep)
    return CutRecord(list_sha256=list_sha256, leaves_before=before, kept=len(keep), removed=removed)


def _leaf_hash(name: str) -> int:
    return int.from_bytes(hashlib.blake2b(name.encode(), digest_size=8).digest(), "big")


def _clade_hashes(tree: Tree, kept: dict[str, int]) -> dict[int, tuple[int, int]]:
    """For every node, (sum of its kept leaves' hashes mod 2**64, how many kept leaves).

    A clade is identified by the sum of 64-bit hashes of its leaves: a set comparison in O(n)
    rather than O(n * depth), which matters on 140,000 leaves.
    """
    out: dict[int, tuple[int, int]] = {}
    for node in tree.postorder():
        if node.is_leaf:
            h = kept.get(node.name or "")
            out[id(node)] = (h, 1) if h is not None else (0, 0)
        else:
            total, count = 0, 0
            for child in node.children:
                ch, cc = out[id(child)]
                total, count = (total + ch) & MASK, count + cc
            out[id(node)] = (total, count)
    return out


@dataclass(frozen=True)
class RestrictionCheck:
    """The evidence that a cut tree is its source restricted to the kept leaves."""

    leaves: int
    clades: int
    max_height_difference: float

    def to_json(self) -> dict[str, object]:
        return {
            "leaves": self.leaves,
            "clades": self.clades,
            "max_height_difference": self.max_height_difference,
        }


def check_restriction(
    full: Tree, cut: Tree, *, tolerance: float = 1e-9, use_lengths: bool = True
) -> RestrictionCheck:
    """Check ``cut`` is ``full`` restricted to ``cut``'s leaves: same clades, same node heights.

    Clades: the set of kept-leaf sets of ``full``'s nodes (each with at least one kept leaf) must
    equal the set of leaf sets of ``cut``'s nodes. Heights: each node of ``cut`` must sit as far
    below ``cut``'s root as the deepest ``full`` node with the same clade sits below the ``full``
    node matching ``cut``'s root. Equal clades and equal heights fix every branch length, so
    nothing was re-estimated. ``use_lengths=False`` checks the clades only (for a tree whose
    lengths were rescaled on purpose after the cut). Raises :class:`RestrictionError`.
    """
    names = [leaf.name or "" for leaf in cut.leaves()]
    if len(set(names)) != len(names):
        raise RestrictionError("a leaf name repeats in the cut tree")
    full_names = {leaf.name for leaf in full.leaves()}
    extra = sorted(set(names) - full_names)
    if extra:
        raise RestrictionError(
            f"{len(extra)} leaves of the cut tree are not in the full tree, e.g. {extra[:3]}"
        )
    kept = {name: _leaf_hash(name) for name in names}
    full_h = _clade_hashes(full, kept)
    cut_h = _clade_hashes(cut, kept)
    full_depth = full.cumulative_lengths()
    deepest: dict[int, Node] = {}
    for (
        node
    ) in full.postorder():  # children first, so the first node seen with a clade is the deepest
        h, count = full_h[id(node)]
        if count and h not in deepest:
            deepest[h] = node
    cut_clades = {cut_h[id(node)][0] for node in cut.preorder()}
    only_full = len(set(deepest) - cut_clades)
    only_cut = len(cut_clades - set(deepest))
    if only_full or only_cut:
        raise RestrictionError(
            f"the topologies differ: {only_full} clades of the full tree (restricted) are not in "
            f"the cut tree, {only_cut} clades of the cut tree are not in the full tree"
        )
    worst = 0.0
    if use_lengths:
        cut_depth = cut.cumulative_lengths()
        base = full_depth[id(deepest[cut_h[id(cut.root)][0]])]
        for node in cut.preorder():
            want = full_depth[id(deepest[cut_h[id(node)][0]])] - base
            diff = abs(cut_depth[id(node)] - want)
            worst = max(worst, diff)
            if diff > tolerance * max(1.0, abs(want)):
                raise RestrictionError(
                    f"a node of the cut tree sits {cut_depth[id(node)]!r} below the root, the full "
                    f"tree's {want!r}: a branch length changed"
                )
    return RestrictionCheck(leaves=len(names), clades=len(cut_clades), max_height_difference=worst)
