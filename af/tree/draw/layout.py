"""Which leaves are drawn, and where: the layout other figures reuse.

The tree arrives ladderized, so the layout is a pre-order walk over the drawn leaves. Rows are
consecutive integers over drawn leaves only; an inode sits midway between its first and last
drawn child; x is cumulative branch length. Signature pages reuse the same :class:`Layout`, so
it is a plain result with no drawing in it.

Hiding rules are counted and a named hide that matches no leaf is an error (design rule 1),
because a stale name otherwise silently leaves the leaf drawn.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np

from .model import DrawTree


class HideRuleError(ValueError):
    """A hide override names a leaf that is not in the tree."""


@dataclass
class HideRules:
    """What is not drawn. Everything here is counted in :class:`Layout.hidden`.

    ``year_only``: hide every leaf whose ``date_precision`` is ``"year"``. OFF by default, and
    deliberately so: the same code draws the Track V and V2 pages, which must keep matching the
    shipped pages, and those draw year-only leaves. Track N switches it on (Q522 (c), Sarah,
    9 Dec 2026), because af expands a year-only date to 1 January, which lands the leaf in a month
    it was not collected in — on Feb N's h1 page, 426 of them in January 2025 alone. Where the
    switch is off the older behaviour stands: the leaf is drawn and only its month-matrix bar is
    left out (:mod:`.timeseries`), for the same reason. Month-precision leaves are a separate and
    larger set and are never hidden by this rule.
    ``keep_ids``: when given, only these leaves (by leaf id) are drawn; every other leaf is hidden
    and counted. For a page that must draw another tree's leaf set from a larger tree (a Track V
    page drawing the shipped page's leaves). Checked first, so its count is every leaf outside the
    set; an id that is no leaf of the tree is an error.
    ``min_edge``: a node whose branch is at least this long is hidden with its whole subtree
    (long-branch outliers, as ae's ``"edge >="`` node rule); ``None`` switches the rule off. A
    threshold that hides no leaf is an error.
    ``names``: hand overrides by leaf name, each must match a leaf.
    ``flag_reasons``: tree-store flags (e.g. ``clock_outlier``) whose leaves a round chooses not
    to draw. Off by default: flagged leaves are drawn and counted, and exclusion is a per-round
    decision (Sarah, 25 Sep 2026). A reason that matches no leaf is an error.
    """

    min_edge: float | None = None
    names: frozenset[str] = frozenset()
    flag_reasons: frozenset[str] = frozenset()
    keep_ids: frozenset[str] | None = None
    year_only: bool = False


@dataclass
class Layout:
    leaf_nodes: np.ndarray  # node index per row, top to bottom
    node_y: np.ndarray  # row coordinate per node (float), NaN when not drawn
    node_x: np.ndarray  # cumulative branch length per node
    first_row: np.ndarray  # first drawn row under each node, -1 when none
    last_row: np.ndarray  # last drawn row under each node, -1 when none
    hidden: dict[str, int] = field(default_factory=dict)  # rule -> leaves hidden by it

    @property
    def n_rows(self) -> int:
        return len(self.leaf_nodes)

    def rows_of(self, node: int) -> int:
        """Number of drawn rows under ``node`` (0 when none)."""
        f = int(self.first_row[node])
        return 0 if f < 0 else int(self.last_row[node]) - f + 1

    def row_ids(self, tree: DrawTree) -> list[str]:
        """Leaf ids in row order: the reusable part (signature pages, the I7 JSON)."""
        return [str(tree.leaf_id[i]) for i in self.leaf_nodes]


def shown_leaves(
    tree: DrawTree, rules: HideRules, flags: Mapping[str, list[str]] | None = None
) -> tuple[np.ndarray, dict[str, int]]:
    """Per node, whether it is a drawn leaf; plus counts per rule (first matching rule wins)."""
    n = len(tree)
    leaf = np.array([tree.is_leaf(i) for i in range(n)])
    counts = {"not in keep list": 0} if rules.keep_ids is not None else {}
    counts.update({"long branch": 0, "named override": 0})
    if rules.year_only:
        counts["year-only date"] = 0
    counts.update({f"flag: {r}": 0 for r in sorted(rules.flag_reasons)})
    flags = flags or {}
    names = {tree.name[i] for i in range(n) if leaf[i]}
    missing = sorted(set(rules.names) - names)
    if missing:
        raise HideRuleError(f"{len(missing)} hide override(s) match no leaf: {missing[:5]}")
    if rules.keep_ids is not None:
        ids = {str(tree.leaf_id[i]) for i in range(n) if leaf[i]}
        absent = sorted(rules.keep_ids - ids)
        if absent:
            raise HideRuleError(
                f"{len(absent)} keep-list id(s) are no leaf of the tree: {absent[:5]}"
            )
    under_long = np.zeros(n, bool)
    if rules.min_edge is not None:
        for i in range(1, n):
            under_long[i] = under_long[tree.parent[i]] or tree.edge[i] >= rules.min_edge
    shown = leaf.copy()
    for i in np.flatnonzero(leaf).tolist():
        if rules.keep_ids is not None and str(tree.leaf_id[i]) not in rules.keep_ids:
            counts["not in keep list"] += 1
        elif under_long[i]:
            counts["long branch"] += 1
        elif rules.year_only and tree.date_precision[i] == "year":
            counts["year-only date"] += 1
        elif tree.name[i] in rules.names:
            counts["named override"] += 1
        elif hit := sorted(rules.flag_reasons & set(flags.get(str(tree.leaf_id[i]), []))):
            counts[f"flag: {hit[0]}"] += 1
        else:
            continue
        shown[i] = False
    if rules.year_only and not counts["year-only date"]:
        raise HideRuleError("year-only hide rule matches no leaf")
    if rules.min_edge is not None and not under_long[leaf].any():
        raise HideRuleError(f"long-branch rule (edge >= {rules.min_edge}) matches no leaf")
    all_reasons = {r for reasons in flags.values() for r in reasons}
    unmatched = sorted(rules.flag_reasons - all_reasons)
    if unmatched:
        raise HideRuleError(f"flag hide rule(s) match no leaf: {unmatched}")
    return shown, counts


def compute_layout(
    tree: DrawTree, rules: HideRules | None = None, flags: Mapping[str, list[str]] | None = None
) -> Layout:
    shown, counts = shown_leaves(tree, rules or HideRules(), flags)
    n = len(tree)
    x = np.zeros(n)
    for i in range(1, n):  # pre-order: the parent is already placed
        x[i] = x[tree.parent[i]] + tree.edge[i]
    first = np.full(n, -1, dtype=np.int64)
    last = np.full(n, -1, dtype=np.int64)
    y = np.full(n, np.nan)
    rows: list[int] = []
    for i in range(n):
        if shown[i]:
            first[i] = last[i] = len(rows)
            y[i] = len(rows)
            rows.append(i)
    for i in range(n - 1, -1, -1):  # reverse pre-order: children before parents
        drawn = [c for c in tree.children[i] if first[c] >= 0]
        if drawn:
            first[i], last[i] = first[drawn[0]], last[drawn[-1]]
            y[i] = (y[drawn[0]] + y[drawn[-1]]) / 2
    if not rows:
        raise ValueError("no leaf left to draw after the hide rules")
    return Layout(np.array(rows, dtype=np.int64), y, x, first, last, counts)


def rows_matching(tree: DrawTree, layout: Layout, names: Iterable[str]) -> np.ndarray:
    """Bool per row: the leaf's id or name is in ``names`` (e.g. a centre's antigens)."""
    wanted = set(names)
    return np.array(
        [tree.leaf_id[i] in wanted or tree.name[i] in wanted for i in layout.leaf_nodes], bool
    )
