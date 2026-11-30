"""Same-science comparison of two phylogenetic trees: topology and clade agreement.

Leaves are matched by strain name. ae leaf names end in ``_<passage>_<hash>``, and ae keeps one
leaf per identical sequence where af keeps every isolate. So only leaves present on both sides
are compared, with each tree restricted to them.

Topology: normalised Robinson-Foulds distance and reference-split recovery over the
non-trivial splits of the restricted trees (unrooted, polytomies kept), reported by the size of
each split's smaller side (see :func:`split_agreement` for why). Each split is hashed as the
XOR of random 64-bit leaf keys, so a 100k-leaf tree needs no per-split leaf sets; a split and
its complement are one split (the smaller of ``h`` and ``h ^ total``).

Clades: the finest clade per leaf, compared by label and by adjusted Rand index.
"""

from __future__ import annotations

import json
import lzma
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from af.report.compare.maps import adjusted_rand

AE_HASH_SUFFIX = re.compile(r"_[A-Z0-9]*_?[0-9A-F]{8}$")


def strain_key(name: str) -> str:
    """Strain name without ae's ``_<passage>_<hash>`` suffix (unchanged if there is none)."""
    return AE_HASH_SUFFIX.sub("", name)


@dataclass
class Tree:
    """Minimal rooted tree. Invariant: a node's parent has a smaller index than the node."""

    parent: list[int] = field(default_factory=list)
    leaf_name: dict[int, str] = field(default_factory=dict)
    leaf_clades: dict[int, list[str]] = field(default_factory=dict)  # coarse -> fine
    length: list[float | None] = field(default_factory=list)  # branch to the parent; None unknown

    def add(self, parent: int, length: float | None = None) -> int:
        if parent >= len(self.parent):
            raise ValueError("a parent must be added before its children")
        self.parent.append(parent)
        self.length.append(length)
        return len(self.parent) - 1


def read_ae_tjz(path: Path) -> Tree:
    """Read an ae ``phylogenetic-tree-v3`` file (xz JSON). Iterative: trees are deep."""
    raw = path.read_bytes()
    doc = json.loads(lzma.decompress(raw) if raw[:6] == b"\xfd7zXZ\x00" else raw)
    tree = Tree()
    stack: list[tuple[dict[str, Any], int]] = [(doc["tree"], -1)]
    while stack:
        node, parent = stack.pop()
        length = node.get("l")
        me = tree.add(parent, None if length is None else float(length))
        children = node.get("t")
        if children:
            stack.extend((child, me) for child in children)
        else:
            tree.leaf_name[me] = node["n"]
            tree.leaf_clades[me] = list(node.get("L", []))
    return tree


def read_newick(path: Path, collapse_at_most: float | None = None) -> Tree:
    """Read a Newick tree. Iterative, so 100k-leaf ladder-shaped trees do not hit recursion limits.

    ``collapse_at_most``: internal branches with length <= this are collapsed (their children move
    up to the grandparent). A zero-length branch is an arbitrary resolution of a polytomy, so two
    runs that differ only by seed resolve it differently, and counting it would measure the seed.
    Leaf clades are not in Newick; they stay empty (compare clades from the annotation table).
    """
    text = path.read_text().strip()
    if not text.endswith(";"):
        raise ValueError(f"{path}: Newick does not end with ';'")
    parents: list[int] = []
    lengths: list[float | None] = []
    names: dict[int, str] = {}
    stack: list[int] = []
    current = -1
    i, n = 0, len(text) - 1

    def new_node(parent: int) -> int:
        parents.append(parent)
        lengths.append(None)
        return len(parents) - 1

    def read_label(i: int) -> tuple[str, int]:
        if text[i] == "'":
            end = text.index("'", i + 1)
            return text[i + 1 : end], end + 1
        j = i
        while j < n and text[j] not in ",():;[":
            j += 1
        return text[i:j].strip(), j

    while i < n:
        c = text[i]
        if c == "(":
            current = new_node(stack[-1] if stack else -1)
            stack.append(current)
            i += 1
        elif c == ",":
            i += 1
        elif c == ")":
            current = stack.pop()
            i += 1
            label, i = read_label(i)  # internal labels (support values) are ignored
        elif c == ":":
            j = i + 1
            while j < n and text[j] not in ",();[":
                j += 1
            lengths[current] = float(text[i + 1 : j])
            i = j
        elif c == "[":
            i = text.index("]", i) + 1  # comments
        else:
            current = new_node(stack[-1] if stack else -1)
            label, i = read_label(i)
            names[current] = label
    if stack:
        raise ValueError(f"{path}: unbalanced parentheses")
    return _build(parents, lengths, names, collapse_at_most)


def _build(
    parents: list[int], lengths: list[float | None], names: dict[int, str],
    collapse_at_most: float | None,
) -> Tree:  # fmt: skip
    """Renumber into a :class:`Tree`, skipping collapsed internal nodes (parents first)."""
    tree = Tree()
    new_index: dict[int, int] = {}
    for old, parent in enumerate(parents):  # a parent always precedes its children here
        target = -1 if parent < 0 else new_index[parent]
        length = lengths[old]
        collapse = (
            collapse_at_most is not None and old not in names and parent >= 0
            and length is not None and length <= collapse_at_most
        )  # fmt: skip
        if collapse:
            new_index[old] = target  # children attach to the grandparent
            continue
        new_index[old] = tree.add(target, length)
        if old in names:
            tree.leaf_name[new_index[old]] = names[old]
            tree.leaf_clades[new_index[old]] = []
    return tree


def _unique_keys(tree: Tree) -> tuple[dict[int, str], int]:
    counts = Counter(strain_key(v) for v in tree.leaf_name.values())
    keep = {n: strain_key(v) for n, v in tree.leaf_name.items() if counts[strain_key(v)] == 1}
    return keep, sum(k for k in counts.values() if k > 1)


def _splits(
    tree: Tree, keep: dict[int, str], leaf_hash: dict[str, int], total: int
) -> dict[int, int]:
    """Split hash -> size of its smaller side, for every non-trivial split."""
    n = len(tree.parent)
    count = [0] * n
    for node in keep:
        count[node] = 1
    for node in range(n - 1, 0, -1):  # children before parents
        count[tree.parent[node]] += count[node]
    n_leaves = count[0]
    h = _node_hashes(tree, keep, leaf_hash, total)
    return {
        h[node]: min(count[node], n_leaves - count[node])
        for node in range(1, n)
        if 2 <= count[node] <= n_leaves - 2
    }


def _node_hashes(
    tree: Tree, keep: dict[int, str], leaf_hash: dict[str, int], total: int
) -> list[int]:
    """Per node, the hash of the split above it; a split and its complement hash alike."""
    n = len(tree.parent)
    h = [0] * n
    for node, key in keep.items():
        h[node] = leaf_hash[key]
    for node in range(n - 1, 0, -1):  # children before parents
        h[tree.parent[node]] ^= h[node]
    return [min(x, x ^ total) for x in h]


SPLIT_SIZES = (2, 10, 100, 1000)


def split_agreement(rs: dict[int, int], ns: dict[int, int], min_size: int) -> dict[str, Any]:
    """RF and recovery over splits whose smaller side has at least ``min_size`` leaves.

    Why by size: two CMAPLE runs on identical input differ only by seed, yet disagree on 13-22%
    of all splits, while large clades are stable (WS5, 25 Sep 2026: B/Vic splits above 1,000
    leaves identical). Fine topology is not reproducible, so a threshold is only meaningful for
    large splits. ``ref_recovered`` is the fraction of the reference's splits present in the
    new tree. Unlike RF, it does not count against a new tree for resolving a polytomy the
    reference left collapsed (ae trees collapse many zero-length branches).
    """
    r = {h for h, size in rs.items() if size >= min_size}
    n = {h for h, size in ns.items() if size >= min_size}
    rf = len(r ^ n)
    return {
        "ref": len(r), "new": len(n), "shared": len(r & n), "rf": rf,
        "rf_normalised": rf / max(1, len(r) + len(n)),
        "ref_recovered": len(r & n) / len(r) if r else float("nan"),
    }  # fmt: skip


def _split_maps(ref: Tree, new: Tree, seed: int = 1) -> tuple[dict[int, int], dict[int, int]]:
    """Both trees' splits (hash -> smaller-side size) over the leaves they share."""
    rk, _ = _unique_keys(ref)
    nk, _ = _unique_keys(new)
    common = set(rk.values()) & set(nk.values())
    rng = random.Random(seed)
    leaf_hash = {k: rng.getrandbits(64) for k in sorted(common)}
    total = 0
    for value in leaf_hash.values():
        total ^= value
    rkeep = {n: k for n, k in rk.items() if k in common}
    nkeep = {n: k for n, k in nk.items() if k in common}
    return _splits(ref, rkeep, leaf_hash, total), _splits(new, nkeep, leaf_hash, total)


def compare(ref: Tree, new: Tree, seed: int = 1) -> dict[str, Any]:
    rk, rdup = _unique_keys(ref)
    nk, ndup = _unique_keys(new)
    common = set(rk.values()) & set(nk.values())
    rkeep = {n: k for n, k in rk.items() if k in common}
    nkeep = {n: k for n, k in nk.items() if k in common}
    rs, ns = _split_maps(ref, new, seed)
    by_size = {f">={m}": split_agreement(rs, ns, m) for m in SPLIT_SIZES}

    def finest(tree: Tree, node: int) -> str:
        clades = tree.leaf_clades.get(node) or [""]
        return clades[-1]

    rc = {k: finest(ref, n) for n, k in rkeep.items()}
    nc = {k: finest(new, n) for n, k in nkeep.items()}
    keys = sorted(common)
    lr, ln = [rc[k] for k in keys], [nc[k] for k in keys]
    disagree = Counter((a, b) for a, b in zip(lr, ln, strict=True) if a != b)
    return {
        "ref_leaves": len(ref.leaf_name), "new_leaves": len(new.leaf_name),
        "duplicate_names_dropped": {"ref": rdup, "new": ndup},
        "common_leaves": len(common),
        "tip_sets_identical": set(rk.values()) == set(nk.values()) and not rdup and not ndup,
        "splits_by_size": by_size,
        "rf_normalised": by_size[">=2"]["rf_normalised"],
        "clade": {
            "label_agreement": sum(a == b for a, b in zip(lr, ln, strict=True)) / max(1, len(keys)),
            "adjusted_rand": adjusted_rand(lr, ln),
            "top_disagreements": [f"{a} -> {b}: {n}" for (a, b), n in disagree.most_common(5)],
        },
    }  # fmt: skip


# ---- topology with a collapse rule ----------------------------------------------------------
#
# Raw RF between two builds measures the builder's seed: an unsupported (zero-length or
# one-mutation) branch is an arbitrary resolution of a polytomy, and two runs resolve it
# differently. Collapsed first, seed-only reruns agree exactly, and an incremental rebuild
# disagrees only on splits resting on branches of at most one mutation. So topology is compared
# after collapsing internal branches of at most ``k`` mutations, and the gated figure is the
# recovery of the reference's large splits at that ``k``. A ladder of tolerances is reported
# alongside it, because RF is not monotone in the collapse rule: the same clade on a 2-mutation
# branch in one tree and a 3-mutation branch in the other is removed from one side only.

GRID_MIN = 0.95  # share of internal branches that must be whole mutations
GRID_SLACK = 0.1  # a length within this many mutations of a whole number is a whole mutation
TOLERANCE_LADDER = (0, 1, 2, 3)
LARGE_SPLIT = 1000  # smaller side of a "large" split, in leaves


def _internal(tree: Tree) -> list[int]:
    """Internal nodes other than the root (the root has no branch to collapse)."""
    has_child = {p for p in tree.parent if p >= 0}
    return [n for n in range(1, len(tree.parent)) if n in has_child]


def mutation_unit(tree: Tree) -> dict[str, Any]:
    """The length of one mutation, measured as the commonest positive internal branch length.

    Measured, not assumed, because an ae tree records no alignment length, and guessing the
    unit from a few branches has been wrong before by a factor of five. Most internal branches
    are one mutation, so the mode is that length. A tolerance in mutations means nothing unless
    lengths are mutation counts, so fewer than ``GRID_MIN`` of internal branches within
    ``GRID_SLACK`` of a whole multiple is refused. Some ae trees carry a few fractional branches,
    which is why this is a share and not every branch.
    """
    lengths = [tree.length[n] for n in _internal(tree)]
    if not lengths:
        raise ValueError("tree has no internal branches")
    if any(length is None for length in lengths):
        raise ValueError("an internal branch has no length; cannot collapse by mutations")
    known = [float(length) for length in lengths if length is not None]
    positive = [length for length in known if length > 0]
    if not positive:
        raise ValueError("no internal branch has a positive length")
    unit = Counter(round(length, 12) for length in positive).most_common(1)[0][0]
    on_grid = sum(abs(x / unit - round(x / unit)) <= GRID_SLACK for x in known) / len(known)
    if on_grid < GRID_MIN:
        raise ValueError(
            f"branch lengths are not mutation counts: {on_grid:.3f} of {len(known)} internal "
            f"branches are whole multiples of the commonest length {unit:.6g} (need {GRID_MIN})"
        )
    return {"unit": unit, "on_grid": on_grid, "internal": len(known)}


def collapse(tree: Tree, below: float) -> tuple[Tree, int]:
    """A copy with every internal non-root branch shorter than ``below`` removed; and how many.

    Children of a removed node attach to its parent. Leaves are never removed. A branch with no
    length is kept: an unknown length is not evidence of no support.
    """
    has_child = {p for p in tree.parent if p >= 0}
    out = Tree()
    new_index: dict[int, int] = {}
    removed = 0
    for old, parent in enumerate(tree.parent):
        length = tree.length[old] if old < len(tree.length) else None
        if parent >= 0 and old in has_child and length is not None and length < below:
            new_index[old] = new_index[parent]
            removed += 1
            continue
        new_index[old] = out.add(-1 if parent < 0 else new_index[parent], length)
        if old in tree.leaf_name:
            out.leaf_name[new_index[old]] = tree.leaf_name[old]
            out.leaf_clades[new_index[old]] = list(tree.leaf_clades.get(old, []))
    return out, removed


def rekey(tree: Tree, key: dict[str, str]) -> tuple[Tree, dict[str, int]]:
    """Leaves renamed to ``key[name]``, in place of strain names, for cross-toolchain pairing.

    A leaf with no key is unnamed (so it counts in no split). Where several leaves share a key
    (af keeps every isolate of one sequence, ae one leaf per sequence) only the first in name
    order keeps it, so the key stays usable; the rest are unnamed and counted.
    """
    chosen: dict[str, int] = {}
    for node, name in sorted(tree.leaf_name.items(), key=lambda item: item[1]):
        k = key.get(name)
        if k is not None and k not in chosen:
            chosen[k] = node
    out = Tree(list(tree.parent), {}, {}, list(tree.length))
    for k, node in chosen.items():
        out.leaf_name[node] = k
        out.leaf_clades[node] = list(tree.leaf_clades.get(node, []))
    keyed = sum(1 for name in tree.leaf_name.values() if name in key)
    return out, {"leaves": len(tree.leaf_name), "without_key": len(tree.leaf_name) - keyed,
                 "same_key_dropped": keyed - len(chosen)}  # fmt: skip


def topology(
    ref: Tree, new: Tree, ref_unit: float, new_unit: float, mutations: int,
    ladder: tuple[int, ...] = TOLERANCE_LADDER, large: int = LARGE_SPLIT,
) -> dict[str, Any]:  # fmt: skip
    """Split agreement after collapsing internal branches of at most ``k`` mutations, per ``k``.

    ``k = 0`` removes zero-length branches (anything under half a mutation). Exact recovery
    and RF, both trees collapsed alike, are reported per ``k`` (the ladder).

    The gated figure is ``large_split_transfer_min``: the worst transfer support
    (:func:`transfer`) of the reference's large splits (at least ``LARGE_SPLIT`` leaves on the
    smaller side). The reference is collapsed at ``mutations`` and the new tree at zero length
    only, so the question is "does the new tree contradict a clade the reference supports by
    more than ``mutations`` mutations?". Collapsing both sides alike instead removes a clade the
    new tree holds on a one-mutation branch and reports it as missing: on the Sep 2026 pairs
    that turned four clades af has (worst 2 leaves moved) into supports of 0.05-0.73.
    """
    if mutations < 0:
        raise ValueError(f"collapse mutations must be >= 0, not {mutations}")
    levels: dict[str, Any] = {}
    common = 0
    for k in sorted({*ladder, mutations}):
        r, r_removed = collapse(ref, (k + 0.5) * ref_unit)
        n, n_removed = collapse(new, (k + 0.5) * new_unit)
        res = compare(r, n)
        common = res["common_leaves"]
        if common == 0:
            raise ValueError("the two trees share no leaves; nothing to compare")
        levels[str(k)] = {
            "collapsed": {"ref": r_removed, "new": n_removed},
            "large": split_agreement(*_split_maps(r, n), large),
            "all": res["splits_by_size"][">=2"],
        }
    gated = levels[str(mutations)]["large"]
    r, _ = collapse(ref, (mutations + 0.5) * ref_unit)
    n, _ = collapse(new, 0.5 * new_unit)  # zero-length only: any support counts as present
    moved = sorted(transfer(r, n, large), key=lambda s: (s["support"], -s["size"]))
    supports = [s["support"] for s in moved]
    for split in moved[:5]:
        split["clades_inside"] = _clades_under(r, split.pop("node"))
    return {
        "collapse_mutations": mutations,
        "common_leaves": common,
        "large_split_transfer_min": min(supports) if supports else float("nan"),
        "large_split_transfer_mean": float(np.mean(supports)) if supports else float("nan"),
        "large_split_worst": moved[:5],
        "large_split_recovery": gated["ref_recovered"],
        "large_splits_ref": gated["ref"],
        "rf_normalised": levels[str(mutations)]["all"]["rf_normalised"],
        "ladder": levels,
    }


def _preorder(tree: Tree) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Preorder position of each node and the end of its subtree: a subtree is a contiguous
    preorder range, so counting a leaf set under every node is one cumulative sum."""
    n = len(tree.parent)
    children: list[list[int]] = [[] for _ in range(n)]
    for node in range(1, n):
        children[tree.parent[node]].append(node)
    order = np.empty(n, dtype=np.int64)
    start = np.empty(n, dtype=np.int64)
    end = np.empty(n, dtype=np.int64)
    stack, pos = [(0, False)], 0
    while stack:
        node, done = stack.pop()
        if done:
            end[node] = pos
            continue
        start[node], order[pos] = pos, node
        pos += 1
        stack.append((node, True))
        stack.extend((child, False) for child in reversed(children[node]))
    return order, start, end


def transfer(ref: Tree, new: Tree, min_size: int) -> list[dict[str, Any]]:
    """For each reference split with at least ``min_size`` leaves on its smaller side, the
    fewest leaves that must move for the new tree to contain it (the transfer distance), over
    the leaves both trees carry.

    Why not exact recovery: across toolchains one leaf placed differently makes a 20,000-leaf
    split "absent", although the clade is otherwise identical. Transfer distance says how far
    from identical it is. ``support`` is ``1 - moved / (size - 1)``, the transfer support of
    Lemoine et al. (2018): 1 is identical, 0 is no better than chance.
    """
    common = sorted(set(ref.leaf_name.values()) & set(new.leaf_name.values()))
    if not common:
        raise ValueError("the two trees share no leaves; nothing to compare")
    index = {name: i for i, name in enumerate(common)}
    total = len(common)

    def leaf_rows(tree: Tree) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        order, start, end = _preorder(tree)
        at = np.full(len(order), -1, dtype=np.int64)  # common-leaf index at each preorder slot
        for node, name in tree.leaf_name.items():
            if name in index:
                at[start[node]] = index[name]
        return at, start, end

    r_at, r_start, r_end = leaf_rows(ref)
    n_at, n_start, n_end = leaf_rows(new)
    n_is_leaf = n_at >= 0
    n_size = np.concatenate(([0], np.cumsum(n_is_leaf)))
    size_new = n_size[n_end] - n_size[n_start]  # common leaves under each new node
    r_size = np.concatenate(([0], np.cumsum(r_at >= 0)))
    rng = random.Random(1)
    leaf_hash = {name: rng.getrandbits(64) for name in common}
    whole = 0
    for value in leaf_hash.values():
        whole ^= value
    keep = {node: name for node, name in ref.leaf_name.items() if name in index}
    split_of = _node_hashes(ref, keep, leaf_hash, whole)
    seen: set[int] = set()
    out = []
    for node in range(1, len(ref.parent)):
        inside = int(r_size[r_end[node]] - r_size[r_start[node]])
        size = min(inside, total - inside)
        if size < min_size or split_of[node] in seen:
            continue  # small, or the same split as a node already seen (a unary chain)
        seen.add(split_of[node])
        member = np.zeros(total, dtype=np.int64)
        rows = r_at[r_start[node] : r_end[node]]
        member[rows[rows >= 0]] = 1
        hits = np.concatenate(([0], np.cumsum(np.where(n_is_leaf, member[n_at], 0))))
        both = hits[n_end] - hits[n_start]  # leaves of the split under each new node
        same_side = (inside - both) + (size_new - both)
        other_side = both + (total - size_new) - (inside - both)
        moved = int(min(same_side[1:].min(), other_side[1:].min()))
        out.append({"node": node, "inside": inside, "size": size, "moved": moved,
                    "support": 1.0 - moved / (size - 1) if size > 1 else float("nan")})  # fmt: skip
    return out


def _clades_under(tree: Tree, top: int, most: int = 3) -> list[str]:
    """The commonest finest clade labels among named leaves under ``top``, to say which clade a
    disagreeing split is. Empty when the tree carries no clade labels (Newick)."""
    under = {top}
    for node in range(top + 1, len(tree.parent)):
        if tree.parent[node] in under:
            under.add(node)
    counts = Counter(
        clades[-1] for node, clades in tree.leaf_clades.items()
        if node in under and node in tree.leaf_name and clades
    )  # fmt: skip
    return [f"{clade}: {n}" for clade, n in counts.most_common(most)]


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_af_tree(version_dir: Path) -> tuple[Tree, float]:
    """An af tree version (``tree.nwk`` + ``tree.json``) and the length of one mutation.

    The unit is ``1 / alignment_length`` from tree.json, and is checked against the measured
    one so a tree whose lengths are not in mutations is refused rather than mis-collapsed.
    """
    meta = json.loads((version_dir / "tree.json").read_text())
    if meta.get("branch_scale") != "mutations":
        raise ValueError(f"{version_dir}: branch_scale {meta.get('branch_scale')!r}, not mutations")
    unit = 1.0 / float(meta["alignment_length"])
    tree = read_newick(version_dir / "tree.nwk")
    measured = mutation_unit(tree)["unit"]
    if abs(measured - unit) > 1e-6 * unit:
        raise ValueError(f"{version_dir}: commonest internal length {measured:.9g} is not "
                         f"1/alignment_length = {unit:.9g}")  # fmt: skip
    return tree, unit


# ---- tree figures (I7) ----------------------------------------------------------------------


def _figure_leaves(doc: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], int]:
    """Drawn leaves keyed by spelling-normalised strain name; ambiguous keys dropped, counted."""
    from af.report.compare.maps import spelling_key

    drawn = [leaf for leaf in doc["tree"]["leaves"] if leaf["shown"]]
    counts = Counter(spelling_key(strain_key(leaf["name"])) for leaf in drawn)
    unique = {
        spelling_key(strain_key(leaf["name"])): leaf
        for leaf in drawn
        if counts[spelling_key(strain_key(leaf["name"]))] == 1
    }
    return unique, sum(n for n in counts.values() if n > 1)


ISOLATE = re.compile(r"^(?:[AB](?:\([^)]*\))?/)?(.*/\d{4})(?=_|$)")


def isolate_key(name: str) -> str:
    """Type prefix and anything after the year dropped, spelling-normalised.

    ae's leaf names carry the passage after the year (``<place>/<number>/<year>_<passage>``);
    af's carry the type before the place. Both reduce to the isolate. The year is the LAST four
    digits before the passage (or the end): stopping at the first ``/dddd`` cut a longer isolate
    number short, so ``<place>/10241/2020`` and ``<place>/10240/2026`` shared one key and paired.
    """
    from af.report.compare.maps import spelling_key

    m = ISOLATE.match(name.upper())
    return spelling_key(m.group(1) if m else strain_key(name))


def _sequence_keyed(
    ref: dict[str, Any], new: dict[str, Any], new_hashes: dict[str, str]
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Drawn leaves of both figures keyed for pairing: by ae sequence hash, then by isolate name.

    Several leaves can carry one sequence on either side (isolates with identical sequences), in
    different numbers. Within a sequence, leaves pair by isolate name first, then the rest in tree
    order: identical sequences are interchangeable for order, clade and depth. Leaves left over,
    and leaves with no sequence, are paired by isolate name when it is unique on both sides.
    Counts say how each pair was made; ``sequences`` compares the distinct sequences drawn.
    """
    from af.report.compare.ae_hash import reference_hash

    rdrawn = [leaf for leaf in ref["tree"]["leaves"] if leaf["shown"]]
    ndrawn = [leaf for leaf in new["tree"]["leaves"] if leaf["shown"]]
    rgroups: dict[str, list[dict[str, Any]]] = {}
    ngroups: dict[str, list[dict[str, Any]]] = {}
    rest_ref = [leaf for leaf in rdrawn if not reference_hash(str(leaf["id"]))]
    rest_new = [leaf for leaf in ndrawn if str(leaf["id"]) not in new_hashes]
    for leaf in rdrawn:
        if h := reference_hash(str(leaf["id"])):
            rgroups.setdefault(h, []).append(leaf)
    for leaf in ndrawn:
        if h := new_hashes.get(str(leaf["id"])):
            ngroups.setdefault(h, []).append(leaf)
    counts = {"by_sequence": 0, "by_sequence_named": 0, "by_name": 0,
              "new_without_sequence": len(rest_new)}  # fmt: skip
    ri: dict[str, dict[str, Any]] = {}
    ni: dict[str, dict[str, Any]] = {}
    for h in sorted(rgroups):
        rs = sorted(rgroups[h], key=lambda leaf: leaf["order"])
        ns = sorted(ngroups.get(h, []), key=lambda leaf: leaf["order"])
        if not ns:
            rest_ref += rs
            continue
        pairs, left = [], []
        for r in rs:
            same = next((n for n in ns if isolate_key(n["name"]) == isolate_key(r["name"])), None)
            if same is None:
                left.append(r)
            else:
                ns.remove(same)
                pairs.append((r, same))
        counts["by_sequence_named"] += len(pairs)
        pairs += list(zip(left, ns, strict=False))
        rest_ref += left[len(ns) :]
        rest_new += ns[len(left) :]
        for i, (r, n) in enumerate(pairs):
            ri[f"#{h}:{i}"], ni[f"#{h}:{i}"] = r, n
        counts["by_sequence"] += len(pairs)
    rest_new += [leaf for h, group in sorted(ngroups.items()) if h not in rgroups for leaf in group]
    rnames = Counter(isolate_key(leaf["name"]) for leaf in rest_ref)
    nnames = Counter(isolate_key(leaf["name"]) for leaf in rest_new)
    by_name = {
        isolate_key(leaf["name"]): leaf
        for leaf in rest_ref
        if rnames[isolate_key(leaf["name"])] == 1
    }
    paired: set[int] = set()
    for leaf in rest_new:
        key = isolate_key(leaf["name"])
        if nnames[key] == 1 and key in by_name:
            r = by_name.pop(key)
            ri[f"n:{key}"], ni[f"n:{key}"] = r, leaf
            paired.update((id(r), id(leaf)))
            counts["by_name"] += 1
    ri.update({f"@r{i}": x for i, x in enumerate(x for x in rest_ref if id(x) not in paired)})
    ni.update({f"@n{i}": x for i, x in enumerate(x for x in rest_new if id(x) not in paired)})
    rh, nh = set(rgroups), set(ngroups)
    sequences = {"ref": len(rh), "new": len(nh), "common": len(rh & nh),
                 "jaccard": len(rh & nh) / max(1, len(rh | nh))}  # fmt: skip
    return ri, ni, {**counts, "sequences": sequences}


def _spearman(x: list[float], y: list[float]) -> float:
    """Rank correlation (no ties expected: positions are distinct)."""
    n = len(x)
    if n < 3:
        return float("nan")

    def ranks(v: list[float]) -> list[int]:
        order = sorted(range(n), key=lambda i: v[i])
        r = [0] * n
        for rank, i in enumerate(order):
            r[i] = rank
        return r

    rx, ry = ranks(x), ranks(y)
    d2 = sum((a - b) ** 2 for a, b in zip(rx, ry, strict=True))
    return 1 - 6 * d2 / (n * (n * n - 1))


def compare_figures(
    ref: dict[str, Any],
    new: dict[str, Any],
    clade_set: Any = None,
    new_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Same-science comparison of two tree-figure I7s: which leaves, their order, clades, sections.

    Order is the rank correlation of the drawn position of every leaf both figures draw: 1 means
    the same top-to-bottom order. Sections are matched by clade label; each is compared by the
    leaves (drawn on both sides) that fall inside it.

    With a ``clade_set`` (af.clades CladeSet), every clade label on both sides is first mapped to
    its upstream canonical name (af.clades.labels.canonical_labels, the one resolver), and a leaf
    takes the DEEPEST canonical clade among its labels (``clade_tags`` when the I7 has them). The
    reference's last ae tag is sometimes a legacy name coarser than an earlier canonical one, and
    local sub-groups fold into their upstream parent. Labels that map to nothing are kept as
    "unmapped:<label>" (their own group) and listed, never dropped. Without a clade set, labels
    are compared as written.

    With ``new_hashes`` (af leaf id -> ae sequence hash, :mod:`af.report.compare.ae_hash`),
    leaves are paired by sequence first and by name second (:func:`_sequence_keyed`); the counts
    are in ``matching``. Without them, by spelling-normalised strain name only.
    """
    if new_hashes is None:
        ri, rdup = _figure_leaves(ref)
        ni, ndup = _figure_leaves(new)
        matching: dict[str, Any] = {"how": "name"}
    else:
        ri, ni, counts = _sequence_keyed(ref, new, new_hashes)
        rdup = ndup = 0
        matching = {"how": "sequence, then name", **counts}
    common = sorted(ri.keys() & ni.keys())
    out: dict[str, Any] = {
        "ref_drawn": len(ri), "new_drawn": len(ni), "common": len(common),
        "matching": matching,
        "ambiguous_dropped": {"ref": rdup, "new": ndup},
        "jaccard": len(common) / max(1, len(ri.keys() | ni.keys())),
        "only_ref_keys": sorted(ri[k]["name"] for k in ri.keys() - ni.keys()),
        "only_new_keys": sorted(ni[k]["name"] for k in ni.keys() - ri.keys()),
        "order_spearman": _spearman(
            [float(ri[k]["order"]) for k in common], [float(ni[k]["order"]) for k in common]
        ),
    }  # fmt: skip
    canon = _Canonical(ref, new, clade_set) if clade_set is not None else None
    leaf_clade = canon.leaf if canon else (lambda leaf: str(leaf["clade"]))
    lr = [leaf_clade(ri[k]) for k in common]
    ln = [leaf_clade(ni[k]) for k in common]
    out["clade"] = {
        "label_agreement": sum(a == b for a, b in zip(lr, ln, strict=True)) / max(1, len(common)),
        "adjusted_rand": adjusted_rand(lr, ln),
        "canonical": canon.summary() if canon else None,
    }
    section_label = canon.label if canon else (lambda label: label)
    out["sections"] = _compare_sections(ref, new, ri, ni, set(common), section_label)
    rts, nts = ref["tree"]["time_series"], new["tree"]["time_series"]
    out["time_series"] = {"ref": rts, "new": nts, "same": rts == nts}
    out["depth"] = compare_depths([ri[k] for k in common], [ni[k] for k in common])
    # The unit is recorded, never converted: ML branch lengths and mutation counts differ by a
    # scale the fit absorbs, but a reader must know the scale factor compares two units.
    out["depth"]["unit"] = {
        "ref": ref["tree"].get("depth_unit"),
        "new": new["tree"].get("depth_unit"),
    }
    return out


DEPTH_MOVERS = 10  # how many of the largest depth changes to list
# Below this a leaf's depth counts as the same. Depths are sums of branch lengths written to ~10
# significant digits, so the same depth computed two ways differs by rounding: up to 1e-9 on real
# trees (Sep 2026: H3 102 leaves, B/Vic 21,113 leaves between 1e-12 and 1e-9). A real difference is
# at least one change over the alignment length, ~6e-4 (smallest seen 5.8e-4); nothing fell between.
DEPTH_SAME = 1e-6


def compare_depths(ref: list[dict[str, Any]], new: list[dict[str, Any]]) -> dict[str, Any]:
    """Root-to-tip distance (the optional leaf "depth") of the same leaves in two figures.

    Raw |difference|, and the residual after one scale factor mapping new onto ref: the MEDIAN of
    the per-leaf ratios ref/new. **The scale is reference / new, so a scale BELOW 1 means the new
    tree is deeper**; it is printed with that direction in words
    (:func:`af.report.compare.run.depth_scale_text`), because a bare 0.449 was read as af being
    half as deep when it is 2.2x as deep. A uniform rescale of the tree (another substitution model,
    another alignment length) leaves the fitted residual near zero; a change to some edges (a
    reroot moving where leaves attach, a different topology) does not. The median, not least
    squares, because least squares absorbs part of a local change into the scale: on a real tree
    where 30% of leaves differ it moved the scale 2% and spread a residual over every leaf that
    had not changed. The median keeps the scale at 1 until most leaves agree on another one.
    Reported, never gated here. Not tested unless every compared leaf carries a depth on both
    sides.
    """
    missing = sum(1 for r, n in zip(ref, new, strict=True) if "depth" not in r or "depth" not in n)
    if not ref or missing:
        return {"tested": False, "reason": f"{missing} of {len(ref)} common leaves lack a depth"}
    r = np.array([float(x["depth"]) for x in ref])
    n = np.array([float(x["depth"]) for x in new])
    positive = n > 0  # a leaf at the root (depth 0) carries no ratio
    scale = float(np.median(r[positive] / n[positive])) if positive.any() else float("nan")
    raw, fitted = np.abs(r - n), np.abs(r - scale * n)
    top = np.argsort(-fitted, kind="stable")[:DEPTH_MOVERS]
    return {
        "tested": True,
        "raw_median": float(np.median(raw)), "raw_p95": float(np.percentile(raw, 95)),
        "raw_max": float(raw.max()),
        "scale": scale,
        "fitted_median": float(np.median(fitted)), "fitted_p95": float(np.percentile(fitted, 95)),
        "fitted_max": float(fitted.max()),
        "ref_max_depth": float(r.max()),
        "n_differ": int((raw > DEPTH_SAME).sum()), "n_leaves": len(ref),
        "movers": [  # a leaf whose depth did not change is never listed as a mover
            {"name": ref[i]["name"], "ref": float(r[i]), "new": float(n[i]),
             "fitted_residual": float(fitted[i])}
            for i in top if fitted[i] > DEPTH_SAME
        ],
    }  # fmt: skip


def _section_bounds(
    section: dict[str, Any], by_name: dict[str, list[int]]
) -> tuple[int | None, int | None]:
    """A section's first and last drawn position.

    Recorded positions (``first_order``/``last_order``) are used when the I7 has them. Otherwise
    the bound names are looked up; a strain drawn more than once is resolved by the pair of
    positions whose span best matches the section's ``n_leaves``, never by whichever came last.
    """
    from af.report.compare.maps import spelling_key

    if section.get("first_order") is not None and section.get("last_order") is not None:
        return int(section["first_order"]), int(section["last_order"])
    firsts = by_name.get(spelling_key(strain_key(section["first_leaf"])), [])
    lasts = by_name.get(spelling_key(strain_key(section["last_leaf"])), [])
    if not firsts or not lasts:
        return None, None
    want = section.get("n_leaves")
    pairs = [(f, la) for f in firsts for la in lasts]
    if want:
        pairs.sort(key=lambda p: abs(abs(p[1] - p[0]) + 1 - int(want)))
    return pairs[0]


def _section_members(
    doc: dict[str, Any], index: dict[str, dict[str, Any]], common: set[str],
    label: Any = None,
) -> tuple[dict[str, set[str]], list[str]]:  # fmt: skip
    """Clade label -> the common leaves drawn between the section's first and last leaf.

    Section bounds are matched like leaves (ae hash suffix removed, spelling-normalised). A
    section whose bounds are not drawn leaves is returned as unresolved, never skipped silently.
    """
    from af.report.compare.maps import spelling_key

    position = {k: leaf["order"] for k, leaf in index.items() if k in common}
    by_name: dict[str, list[int]] = {}
    for leaf in doc["tree"]["leaves"]:
        if leaf["shown"]:
            by_name.setdefault(spelling_key(strain_key(leaf["name"])), []).append(leaf["order"])
    out: dict[str, set[str]] = {}
    unresolved: list[str] = []
    for section in doc["tree"]["sections"]:
        first, last = _section_bounds(section, by_name)
        if first is None or last is None:
            unresolved.append(
                f"{section['clade']} ({section['first_leaf']} .. {section['last_leaf']})"
            )
            continue
        lo, hi = min(first, last), max(first, last)
        members = {k for k, p in position.items() if lo <= p <= hi}
        name = label(section["clade"]) if label else section["clade"]
        out.setdefault(name, set()).update(members)  # a split clade: union of parts
    return out, unresolved


def _compare_sections(
    ref: dict[str, Any], new: dict[str, Any], ri: dict[str, dict[str, Any]],
    ni: dict[str, dict[str, Any]], common: set[str], label: Any = None,
) -> dict[str, Any]:  # fmt: skip
    (rs, r_unresolved), (ns, n_unresolved) = (
        _section_members(ref, ri, common, label),
        _section_members(new, ni, common, label),
    )
    matched = {}
    for label in sorted(rs.keys() & ns.keys()):
        a, b = rs[label], ns[label]
        matched[label] = {"ref": len(a), "new": len(b),
                          "jaccard": len(a & b) / max(1, len(a | b))}  # fmt: skip
    worst = min((v["jaccard"] for v in matched.values()), default=float("nan"))
    return {"matched": matched, "only_ref": sorted(rs.keys() - ns.keys()),
            "only_new": sorted(ns.keys() - rs.keys()), "min_jaccard": worst,
            "unresolved": {"ref": r_unresolved, "new": n_unresolved}}  # fmt: skip


class _Canonical:
    """One canonical mapping of every clade label in two tree figures, via af.clades.labels."""

    def __init__(self, ref: dict[str, Any], new: dict[str, Any], clade_set: Any) -> None:
        from af.clades.labels import canonical_labels

        labels: set[str | None] = set()
        for doc in (ref, new):
            for leaf in doc["tree"]["leaves"]:
                labels.update(leaf.get("clade_tags") or [leaf["clade"]])
            labels.update(section["clade"] for section in doc["tree"]["sections"])
        self.map = canonical_labels(sorted(labels, key=str), clade_set, allow_unmapped=True)
        self.clade_set = clade_set
        self.ambiguous: dict[str, int] = {}  # "a|b" -> leaves whose labels disagree on the lineage

    def _one(self, label: str | None) -> str | None:
        """Canonical name, or None: unnamed (outside every clade) or unmapped (listed apart)."""
        if label is None or label in self.map.unmapped:
            return None
        return self.map.clade(label)

    def leaf(self, leaf: dict[str, Any]) -> str:
        """The leaf's deepest canonical clade, when all its labels agree on one lineage.

        A leaf whose labels do not lie on one lineage (e.g. ae tags that name both H.2 and a group
        under J.2, siblings at equal depth) has no single answer: it becomes
        "ambiguous:<a|b>" (its own group), is counted, and is never resolved by picking one.
        """
        tags = leaf.get("clade_tags") or [leaf["clade"]]
        mapped = {c for c in (self._one(t) for t in tags) if c}
        if mapped:
            deepest = max(self.clade_set.depth(c) for c in mapped)
            tips = {c for c in mapped if self.clade_set.depth(c) == deepest}
            tip = next(iter(tips))
            lineage = len(tips) == 1 and all(self.clade_set.is_within(tip, c) for c in mapped)
            if lineage:
                return str(tip)
            heads = sorted(c for c in mapped if not any(
                d != c and self.clade_set.is_within(d, c) for d in mapped))  # fmt: skip
            key = "|".join(heads)
            self.ambiguous[key] = self.ambiguous.get(key, 0) + 1
            return f"ambiguous:{key}"
        raw = [t for t in tags if t is not None and t in self.map.unmapped]
        return f"unmapped:{raw[-1]}" if raw else "unnamed"

    def label(self, label: str) -> str:
        return self._one(label) or f"unmapped:{label}"

    def summary(self) -> dict[str, Any]:
        return {
            "counts": self.map.counts(),
            "unmapped": dict(self.map.unmapped),
            # Leaf counts over both sides' mapped leaves (each leaf is mapped once per side).
            "ambiguous_leaves": sum(self.ambiguous.values()),
            "ambiguous": dict(sorted(self.ambiguous.items(), key=lambda x: -x[1])),
        }
