"""Tree topology after a collapse rule: units, collapse, transfer support, and the run.py gate.

Synthetic trees with invented leaf names. Lengths are in mutations of a 100-site alignment
(one mutation = 0.01), the same convention as af's tree.json and ae's tree files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from af.report.compare import run, trees
from af.util.config import ConfigError, load_config

U = 0.01  # one mutation


def build(spec: Any, length: float = 0.0) -> trees.Tree:
    """A tree from nested specs: a leaf is a name, an internal node is ``(mutations, [kids])``."""
    tree = trees.Tree()
    stack: list[tuple[Any, int, float]] = [(spec, -1, length)]
    while stack:
        node, parent, branch = stack.pop()
        if isinstance(node, str):
            me = tree.add(parent, 0.0)
            tree.leaf_name[me] = node
            tree.leaf_clades[me] = []
            continue
        mutations, kids = node
        me = tree.add(parent, None if parent < 0 else mutations * U)
        stack.extend((kid, me, 0.0) for kid in reversed(kids))
    return tree


def names(prefix: str, n: int) -> list[str]:
    return [f"{prefix}{i:03d}" for i in range(n)]


# ---- mutation_unit ------------------------------------------------------------------------


def test_mutation_unit_is_the_commonest_internal_length() -> None:
    tree = build((0, [(1, ["a", "b"]), (1, ["c", "d"]), (3, ["e", (2, ["f", "g"])])]))
    unit = trees.mutation_unit(tree)
    assert unit["unit"] == pytest.approx(U)
    assert unit["on_grid"] == 1.0


def test_mutation_unit_refuses_lengths_that_are_not_mutation_counts() -> None:
    tree = build((0, [(1, ["a", "b"]), (1, ["c", "d"]), (1, ["e", "f"])]))
    for node in trees._internal(tree)[1:]:
        tree.length[node] = 0.0137  # not a whole multiple of the commonest length
    tree.length[trees._internal(tree)[0]] = 0.0137 * 1.43
    with pytest.raises(ValueError, match="not mutation counts"):
        trees.mutation_unit(tree)


def test_mutation_unit_refuses_an_unknown_internal_length() -> None:
    tree = build((0, [(1, ["a", "b"]), (1, ["c", "d"])]))
    tree.length[trees._internal(tree)[0]] = None
    with pytest.raises(ValueError, match="no length"):
        trees.mutation_unit(tree)


# ---- collapse -----------------------------------------------------------------------------


def test_collapse_removes_short_internal_branches_and_keeps_every_leaf() -> None:
    tree = build((0, [(0, ["a", "b"]), (1, ["c", (2, ["d", "e"])])]))
    out, removed = trees.collapse(tree, 1.5 * U)  # at most one mutation
    assert removed == 2  # the zero-length and the one-mutation branch
    assert sorted(out.leaf_name.values()) == ["a", "b", "c", "d", "e"]
    leaves = {name: node for node, name in out.leaf_name.items()}
    assert out.parent[leaves["a"]] == 0 and out.parent[leaves["c"]] == 0
    assert out.parent[leaves["d"]] == out.parent[leaves["e"]] != 0  # the 2-mutation clade stays


def test_seed_style_resolutions_agree_once_zero_length_is_collapsed() -> None:
    """Two builders resolving one polytomy differently: raw RF sees a difference, k=0 does not."""
    one = build((0, [(0, [(0, ["a", "b"]), "c"]), "d", (2, ["e", "f"]), "g"]))
    two = build((0, [(0, [(0, ["a", "c"]), "b"]), "d", (2, ["e", "f"]), "g"]))
    assert trees.compare(one, two)["rf_normalised"] > 0
    res = trees.topology(one, two, U, U, 0, ladder=(0,), large=2)
    assert res["ladder"]["0"]["all"]["rf"] == 0
    assert res["large_split_transfer_min"] == 1.0


# ---- transfer -----------------------------------------------------------------------------


def test_transfer_counts_the_leaves_to_move() -> None:
    ref = build((0, [(3, ["a", "b", "c", "d"]), (3, ["e", "f", "g", "h"])]))
    new = build((0, [(3, [(3, ["a", "b", "c"]), "e"]), (3, ["d", "f", "g", "h"])]))
    [split] = trees.transfer(ref, new, 4)
    assert split["size"] == 4
    assert split["moved"] == 1  # d leaves {a,b,c,d}; {a,b,c} is in the new tree
    assert split["support"] == pytest.approx(1 - 1 / 3)


def test_transfer_reads_a_split_and_its_complement_as_one() -> None:
    ref = build((0, [(3, ["a", "b"]), (3, ["c", "d", "e", "f"])]))
    new = build((0, [(3, ["c", "d", "e", "f"]), "a", "b"]))  # rooted elsewhere, same split
    assert [s["moved"] for s in trees.transfer(ref, new, 2)] == [0]


def test_transfer_refuses_trees_with_no_common_leaves() -> None:
    with pytest.raises(ValueError, match="share no leaves"):
        trees.transfer(build((0, ["a", "b", "c"])), build((0, ["x", "y", "z"])), 1)


def _clades(prefix: str, n_clades: int, size: int, mutations: int) -> list[Any]:
    leaves = names(prefix, n_clades * size)
    return [(mutations, leaves[i * size : (i + 1) * size]) for i in range(n_clades)]


def test_a_moved_large_clade_fails_and_weak_support_alone_does_not() -> None:
    """The asymmetry: the reference is collapsed at k, the new tree at zero length only."""
    a, b, c, d = _clades("s", 4, 30, 1)
    ref = build((0, [(4, [a, b]), (4, [c, d])]))  # {a,b}|{c,d} rests on four mutations
    weak = build((0, [(1, [a, b]), (1, [c, d])]))  # the same split on one mutation: weaker
    moved = build((0, [(4, [a, c]), (4, [b, d])]))  # b and c swapped: a real disagreement
    held = trees.topology(ref, weak, U, U, 1, ladder=(1,), large=40)
    assert held["large_split_transfer_min"] == 1.0
    assert held["ladder"]["1"]["large"]["ref_recovered"] == 0.0  # collapsed alike, it is "lost"
    lost = trees.topology(ref, moved, U, U, 1, ladder=(1,), large=40)
    [worst] = lost["large_split_worst"]
    assert (worst["size"], worst["moved"]) == (60, 30)  # one 30-leaf clade must move
    assert lost["large_split_transfer_min"] == pytest.approx(1 - 30 / 59)


def test_topology_refuses_a_negative_tolerance() -> None:
    tree = build((0, [(1, ["a", "b"]), "c", "d"]))
    with pytest.raises(ValueError, match=">= 0"):
        trees.topology(tree, tree, U, U, -1)


# ---- rekey --------------------------------------------------------------------------------


def test_rekey_keeps_one_leaf_per_key_and_counts_the_rest() -> None:
    tree = build((0, [(0, ["p2", "p1"]), "q", "r"]))
    out, stats = trees.rekey(tree, {"p1": "K1", "p2": "K1", "q": "K2"})
    assert sorted(out.leaf_name.values()) == ["K1", "K2"]
    kept = next(node for node, name in out.leaf_name.items() if name == "K1")
    assert tree.leaf_name[kept] == "p1"  # first in name order, whatever the tree order
    assert stats == {"leaves": 4, "without_key": 1, "same_key_dropped": 1}


# ---- read_af_tree -------------------------------------------------------------------------


def _af_version(tmp_path: Path, scale: str = "mutations", alignment: int = 100) -> Path:
    (tmp_path / "tree.nwk").write_text("((a:0,b:0):0.01,(c:0,d:0):0.01,(e:0,f:0):0.03);\n")
    (tmp_path / "tree.json").write_text(
        json.dumps({"branch_scale": scale, "alignment_length": alignment})
    )
    return tmp_path


def test_read_af_tree_takes_the_unit_from_the_alignment_length(tmp_path: Path) -> None:
    tree, unit = trees.read_af_tree(_af_version(tmp_path))
    assert unit == pytest.approx(U)
    assert len(tree.leaf_name) == 6


def test_read_af_tree_refuses_a_unit_the_lengths_contradict(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not\\s+1/alignment_length"):
        trees.read_af_tree(_af_version(tmp_path, alignment=120))
    with pytest.raises(ValueError, match="not mutations"):
        trees.read_af_tree(_af_version(tmp_path, scale="substitutions per site"))


# ---- run.py -------------------------------------------------------------------------------


def test_the_withdrawn_raw_rf_limit_is_refused_at_load(tmp_path: Path) -> None:
    path = tmp_path / "limits.toml"
    path.write_text("rf_normalised_max = 0.1\n")
    with pytest.raises(ConfigError, match="rf_normalised_max"):
        load_config(path, run.TreeLimits)


def test_an_untested_topology_fails_only_when_a_limit_is_set() -> None:
    untested = {"tested": False, "why": "no --store"}
    gated = run._topology_checks(untested, run.TreeLimits(large_split_transfer_min=0.99))
    assert gated[0]["ok"] is False and gated[0]["not_tested"] == "no --store"
    reported = run._topology_checks(untested, run.TreeLimits())
    assert reported[0]["ok"] is None


def test_topology_checks_gate_on_the_worst_large_split() -> None:
    topo = {"tested": True, "large_split_transfer_min": 0.95, "large_split_recovery": 0.4}
    [gate, exact] = run._topology_checks(topo, run.TreeLimits(large_split_transfer_min=0.99))
    assert gate["ok"] is False
    assert exact["ok"] is None  # reported, never gated


def test_tree_topology_without_a_reference_tree_is_not_tested() -> None:
    res = run.tree_topology({"provenance": {}}, {"provenance": {}}, None, 1)
    assert res == {"tested": False, "why": "reference figure records no tree file and sha256"}


def test_tree_topology_refuses_a_reference_file_that_changed(tmp_path: Path) -> None:
    tjz = tmp_path / "ref.tjz"
    tjz.write_text("{}")
    ref = {"provenance": {"tree": str(tjz), "tree_sha256": "0" * 64}}
    with pytest.raises(ValueError, match="not the recorded"):
        run.tree_topology(ref, {"provenance": {}}, None, 1)


def test_an_imported_ae_tree_is_keyed_by_the_names_in_nodes_parquet(tmp_path: Path) -> None:
    """Imported trees have synthetic leaf ids; the ae name (ending in its hash) is in nodes."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(
        pa.table({"leaf_id": [None, "L1|x", "L2|x"], "is_leaf": [False, True, True],
                  "name": [None, "leaf-one_OR_0A1B2C3D", "leaf-two_OR_4E5F6A7B"]}),
        tmp_path / "nodes.parquet",
    )  # fmt: skip

    class OneVersion:
        def version_dir(self, ref: Any) -> Path:
            return tmp_path

    tree = build((0, ["L1|x", "L2|x"]))
    keys, source = run._af_keys(OneVersion(), None, tree)  # type: ignore[arg-type]
    assert keys == {"L1|x": "0A1B2C3D", "L2|x": "4E5F6A7B"}
    assert source == {"keyed_by": "ae leaf name (nodes.parquet)"}
