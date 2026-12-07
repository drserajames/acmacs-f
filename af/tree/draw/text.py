"""The report tree as text: AD's ``-*- Tal-Text-Tree -*-`` export, one line per drawn node.

Why: the report figure fits ~100,000 leaves on one page, so no name can be read there. AD
and ae wrote the same tree as a text file beside the figure (AD ``tal -s <tal> <tree>.tjz
<tree>.txt``, acmacs-tal ``html-export.cc`` ``text_export``; ae ``cc/tree/export.cc``): it can be
searched for a name and read in any editor, and it costs seconds where a multi-page PDF of the
tree costs minutes. The rows are the figure's (:func:`~af.tree.draw.figure.arrange`), so a
row number ``v:`` here is the figure's row.

Format, as AD writes it:

- inode: ``{prefix}{'=' x edge}\\ >>>> leaves: N [subs] node_id: V.H edge: E  cumul: C``
- leaf: ``{prefix}{'-' x edge} "name" [subs] ids edge: E  cumul: C  v:ROW``

The edge is drawn as ``int(edge x 200 / largest cumulative length)`` characters. ``N`` counts
drawn leaves. ``V.H`` is AD's node id: V is a leaf's row, and an inode's is the mean of its
first and last drawn children's, rounded down; H is the height in nodes above the leaves.
``[subs]`` are the substitutions on the branch into the node (af's ASR). ``ids`` is the leaf
id, in the place where AD wrote the GISAID isolate ids. Numbers are written as AD's fmt
writes a double: the shortest form that reads back exactly, and integral values without
".0". A child is drawn with a closing ``\\`` only when it is the last child of all its
parent's children, drawn or not, as in AD.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .figure import FigureConfig, arrange
from .layout import Layout
from .model import DrawTree

HEADER = "-*- Tal-Text-Tree -*-"
EDGE_WIDTH = 200.0  # characters for the longest root-to-leaf path, as AD


def number(x: float) -> str:
    """A double as fmt's ``{}`` writes it: shortest exact form, no ".0" on integral values."""
    text = repr(float(x))
    return text[:-2] if text.endswith(".0") else text


def node_ids(tree: DrawTree, layout: Layout) -> tuple[list[int], list[int]]:
    """AD's (vertical, horizontal) per drawn node; -1 for nodes not drawn."""
    n = len(tree)
    vertical, height = [-1] * n, [-1] * n
    for row, i in enumerate(layout.leaf_nodes.tolist()):
        vertical[i], height[i] = row, 0
    for i in range(n - 1, -1, -1):  # reverse pre-order: children first
        drawn = [c for c in tree.children[i] if vertical[c] >= 0]
        if drawn:
            vertical[i] = (vertical[drawn[0]] + vertical[drawn[-1]]) // 2
            height[i] = 1 + max(height[c] for c in drawn)
    return vertical, height


def text_tree(tree: DrawTree, layout: Layout) -> str:
    """The drawn tree as AD's text export (module docstring)."""
    rows = layout.leaf_nodes
    longest = float(layout.node_x[rows].max())
    step = EDGE_WIDTH / longest if longest > 0 else 0.0
    vertical, height = node_ids(tree, layout)
    cumul = layout.node_x
    lines = [HEADER]

    def subs(i: int) -> str:
        return " ".join(tree.aa_subs[i])

    def inode_line(i: int, prefix: list[list[str]]) -> int:
        size = int(tree.edge[i] * step)
        aa = subs(i)
        lines.append(
            "".join(s + c for s, c in prefix)
            + "=" * size
            + f"\\ >>>> leaves: {layout.rows_of(i)}"
            + (f" [{aa}]" if aa else "")
            + f" node_id: {vertical[i]}.{height[i]} edge: {number(tree.edge[i])}"
            + f"  cumul: {number(cumul[i])}"
        )
        return size

    def leaf_line(i: int, prefix: list[list[str]]) -> None:
        aa = subs(i)
        lines.append(
            "".join(s + c for s, c in prefix)
            + "-" * int(tree.edge[i] * step)
            + f' "{tree.name[i]}" '
            + (f"[{aa}] " if aa else "")
            + f"{tree.leaf_id[i]} edge: {number(tree.edge[i])}"
            + f"  cumul: {number(cumul[i])}  v:{vertical[i]}"
        )

    def open_inode(i: int, prefix: list[list[str]], stack: list[list[int]]) -> None:
        size = inode_line(i, prefix)
        if prefix:
            if prefix[-1][1] == "\\":
                prefix[-1][1] = " "
            elif prefix[-1][1] == "+":
                prefix[-1][1] = "|"
        prefix.append([" " * size, "+"])
        stack.append([i, 0])

    prefix: list[list[str]] = []  # per open inode: its indent and its connector character
    stack: list[list[int]] = []  # per open inode: [node, next child]
    open_inode(0, prefix, stack)
    while stack:
        node, k = stack[-1]
        kids = tree.children[node]
        if k == len(kids):
            stack.pop()
            prefix.pop()
            if prefix and prefix[-1][1] == "|":
                prefix[-1][1] = "+"
            continue
        stack[-1][1] += 1
        child = kids[k]
        if vertical[child] < 0:  # nothing drawn under it
            continue
        if k == len(kids) - 1:
            prefix[-1][1] = "\\"
        if tree.is_leaf(child):
            leaf_line(child, prefix)
        else:
            open_inode(child, prefix, stack)
    return "\n".join(lines) + "\n"


def text_counts(text: str) -> dict[str, int]:
    """Leaf rows and inode lines of a text tree, read back from it (the stage's check)."""
    rows = inodes = 0
    for line in text.splitlines():
        if ">>>> leaves:" in line:
            inodes += 1
        elif " v:" in line and '"' in line:
            rows += 1
    return {"rows": rows, "inodes": inodes}


def make_text_tree(
    tree: DrawTree,
    parents: Mapping[str, str | None],
    config: FigureConfig,
    path: Path,
    flags: Mapping[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Write the text tree of the figure's rows to ``path``; return its summary."""
    started = time.monotonic()
    layout, _ts, _selection, _hz = arrange(tree, parents, config, flags)
    text = text_tree(tree, layout)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return {**text_counts(text), "seconds": round(time.monotonic() - started, 1)}


def leaf_names(text: str) -> Sequence[str]:
    """The quoted leaf names of a text tree, top to bottom (for checks and comparisons)."""
    return [line.split('"')[1] for line in text.splitlines() if '"' in line and " v:" in line]
