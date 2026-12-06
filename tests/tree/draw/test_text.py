"""The text tree: AD's Tal-Text-Tree export of the figure's rows. Synthetic only."""

from __future__ import annotations

from dataclasses import dataclass, replace

import pytest

pytest.importorskip("numpy", reason="numpy not installed: af.tree.draw needs it")

from af.tree.draw.defaults import load_defaults  # noqa: E402
from af.tree.draw.figure import FigureConfig  # noqa: E402
from af.tree.draw.layout import HideRules, compute_layout  # noqa: E402
from af.tree.draw.stage import TreeJob, draw_trees  # noqa: E402
from af.tree.draw.store import StoreTree  # noqa: E402
from af.tree.draw.text import HEADER, number, text_counts, text_tree  # noqa: E402

from .synthetic import PARENTS, build, inner, leaf, standard_tree  # noqa: E402

CODE: dict[str, object] = {"commit": "c0ffee", "release": None, "python": "3.12", "libraries": {}}


def small_tree():
    """Root (edge 0) -> leaf 1; A [K2E] -> (leaf 2 [N3S], leaf 3); B -> (leaf 4, leaf 5).
    The longest drawn path is 400, so an edge of e is e / 2 characters."""
    return build(
        inner(
            leaf(1, "C", edge=100.0),
            inner(
                leaf(2, "C", edge=350.0, subs=["N3S"]),
                leaf(3, "C", edge=0.0),
                edge=50.0,
                subs=("K2E",),
            ),
            inner(leaf(4, "C", edge=50.0), leaf(5, "C", edge=20.0), edge=100.0),
            edge=0.0,
        )
    )


def test_the_text_is_ads_format_line_for_line():
    tree = small_tree()
    layout = compute_layout(tree, HideRules(names=frozenset({"leaf-005"})))
    expected = [
        HEADER,
        "\\ >>>> leaves: 4 node_id: 1.2 edge: 0  cumul: 0",
        "+" + "-" * 50 + ' "leaf-001" EPI_ISL_0000001 edge: 100  cumul: 100  v:0',
        "+" + "=" * 25 + "\\ >>>> leaves: 2 [K2E] node_id: 1.1 edge: 50  cumul: 50",
        "|"
        + " " * 25
        + "+"
        + "-" * 175
        + ' "leaf-002" [N3S] EPI_ISL_0000002 edge: 350  cumul: 400  v:1',
        "|" + " " * 25 + '\\ "leaf-003" EPI_ISL_0000003 edge: 0  cumul: 50  v:2',
        "\\" + "=" * 50 + "\\ >>>> leaves: 1 node_id: 3.1 edge: 100  cumul: 100",
        # leaf 4 is B's last DRAWN child but not its last child (leaf 5 is hidden): as AD, it
        # keeps "+", not "\"
        " " + " " * 50 + "+" + "-" * 25 + ' "leaf-004" EPI_ISL_0000004 edge: 50  cumul: 150  v:3',
    ]
    assert text_tree(tree, layout).splitlines() == expected
    assert text_counts(text_tree(tree, layout)) == {"rows": 4, "inodes": 3}


@pytest.mark.parametrize(
    ("value", "text"),
    [(0.0, "0"), (100.0, "100"), (0.1 + 0.2, "0.30000000000000004"), (1e-05, "1e-05")],
)
def test_numbers_are_written_as_fmt_writes_a_double(value, text):
    assert number(value) == text


def test_rows_are_the_layouts_and_every_drawn_leaf_appears_once():
    tree = standard_tree()
    layout = compute_layout(tree)
    text = text_tree(tree, layout)
    rows = [int(line.rsplit("v:", 1)[1]) for line in text.splitlines() if " v:" in line]
    assert rows == list(range(layout.n_rows))
    assert text.count('"') == 2 * layout.n_rows


@dataclass(frozen=True)
class Standard:
    """The standard synthetic tree as a job's source."""

    def load(self) -> StoreTree:
        return StoreTree(standard_tree(), dict(PARENTS), "v1", {}, {}, {"tree": "x"})

    def identity(self):
        return {"invented": "standard"}

    def refs(self):
        return []


def text_job(root):
    config = FigureConfig(
        title="TEST",
        window_start="2024-10",
        window_end="2026-10",
        select=replace(load_defaults().clades, min_share=0.1, min_window_leaves=10**9),
    )
    return TreeJob("one", Standard(), config, root / "figure.pdf", text=root / "tree.txt")


def test_the_stage_writes_checks_and_caches_the_text_tree(tmp_path):
    first = draw_trees([text_job(tmp_path / "a")], cache=tmp_path / "c", code=CODE)
    report = first["one"].report
    assert report["text"]["rows"] == report["rows"] == 50
    assert (tmp_path / "a" / "tree.txt").read_text().startswith(HEADER + "\n")
    again = draw_trees([text_job(tmp_path / "b")], cache=tmp_path / "c", code=CODE)
    assert again["one"].cache["text"].hit
    assert (tmp_path / "a" / "tree.txt").read_bytes() == (tmp_path / "b" / "tree.txt").read_bytes()
