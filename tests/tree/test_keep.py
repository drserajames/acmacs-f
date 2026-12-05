"""Cutting a built tree to a keep list (af.tree.keep). Synthetic data only; names are invented."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from af.run.job import JobFailed
from af.store import Store
from af.tree import keep, stages
from af.tree.io import i6, newick
from af.tree.io.fasta import read_alignment
from af.tree.model import Node, Tree

from .test_stages import FIXTURE_PURPOSE, TREE_STEPS, make_project, statuses
from .tree_fixtures import KEYS

#     root ─┬─ o:0.1
#           └─ x:0.02 ─┬─ y:0.05 ─┬─ a:0.2
#                      │          └─ b:0.3
#                      └─ z:0.01 ─┬─ c:0.1
#                                 └─ d:0.4
SMALL = "(o:0.1,((a:0.2,b:0.3):0.05,(c:0.1,d:0.4):0.01):0.02);"


def small() -> Tree:
    return newick.loads(SMALL)


def cut_copy(tree: Tree, names: list[str]) -> Tree:
    twin, _ = tree.copy()
    keep.cut_to_keep_list(twin, names, "o", "0" * 64)
    return twin


def test_the_list_skips_blanks_and_comments(tmp_path: Path) -> None:
    path = tmp_path / "keep.txt"
    path.write_text("# kept for the report\no\n\n a \n")
    assert keep.read_keep_list(path) == ["o", "a"]


def test_a_repeated_leaf_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "keep.txt"
    path.write_text("o\na\na\n")
    with pytest.raises(keep.KeepListError, match="1 leaves listed twice"):
        keep.read_keep_list(path)


def test_an_empty_list_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "keep.txt"
    path.write_text("# nothing\n")
    with pytest.raises(keep.KeepListError, match="names no leaves"):
        keep.read_keep_list(path)


def test_the_cut_splices_and_sums_lengths() -> None:
    tree = small()
    record = keep.cut_to_keep_list(tree, ["o", "a", "c", "d"], "o", "f" * 64)
    assert record.to_json() == {
        "list_sha256": "f" * 64,
        "leaves_before": 5,
        "kept": 4,
        "removed": 1,
    }
    lengths = {leaf.name or "": leaf.branch_length for leaf in tree.leaves()}
    assert lengths["a"] == pytest.approx(0.25)  # y spliced out: 0.05 + 0.2
    assert sorted(lengths) == ["a", "c", "d", "o"]
    assert len(list(tree.preorder())) == 7  # root, o, x, a, z, c, d


def test_a_listed_leaf_the_build_did_not_place_is_an_error() -> None:
    with pytest.raises(keep.KeepListError, match="1 of the 3 leaves to keep are not in the built"):
        keep.cut_to_keep_list(small(), ["o", "a", "q"], "o", "0" * 64)


def test_the_outgroup_must_be_listed() -> None:
    with pytest.raises(keep.KeepListError, match="outgroup 'o' is not on the keep list"):
        keep.cut_to_keep_list(small(), ["a", "b"], "o", "0" * 64)


def test_a_cut_passes_the_restriction_check() -> None:
    full = small()
    check = keep.check_restriction(full, cut_copy(full, ["o", "a", "c", "d"]))
    assert check.leaves == 4 and check.clades == 7
    assert check.max_height_difference < 1e-12


def test_a_moved_leaf_fails_the_restriction_check() -> None:
    moved = newick.loads("(o:0.1,((a:0.2,c:0.3):0.05,(b:0.1,d:0.4):0.01):0.02);")
    with pytest.raises(keep.RestrictionError, match="the topologies differ"):
        keep.check_restriction(small(), moved)


def test_a_changed_branch_length_fails_the_restriction_check() -> None:
    longer = newick.loads("(o:0.1,((a:0.2,b:0.3):0.05,(c:0.1,d:0.45):0.01):0.02);")
    with pytest.raises(keep.RestrictionError, match="a branch length changed"):
        keep.check_restriction(small(), longer)
    assert keep.check_restriction(small(), longer, use_lengths=False).clades == 9


def test_a_resolved_polytomy_fails_the_restriction_check() -> None:
    full = newick.loads("(o:0.1,(a:0.2,b:0.3,c:0.1):0.02);")
    resolved = newick.loads("(o:0.1,((a:0.2,b:0.3):0.0,c:0.1):0.02);")
    with pytest.raises(keep.RestrictionError, match="the topologies differ"):
        keep.check_restriction(full, resolved)


def random_tree(leaves: int, rng: random.Random) -> Tree:
    """A random rooted binary tree over invented names, the outgroup first under the root."""
    nodes = [Node(name=f"leaf{n:04d}", branch_length=rng.uniform(0.0, 0.01)) for n in range(leaves)]
    while len(nodes) > 1:
        left, right = nodes.pop(rng.randrange(len(nodes))), nodes.pop(rng.randrange(len(nodes)))
        parent = Node(branch_length=rng.uniform(0.0, 0.01), children=[left, right])
        left.parent = right.parent = parent
        nodes.append(parent)
    outgroup = Node(name="o", branch_length=0.05)
    root = Node(children=[outgroup, nodes[0]])
    outgroup.parent = nodes[0].parent = root
    return Tree(root)


def test_a_random_cut_through_newick_passes_the_restriction_check(tmp_path: Path) -> None:
    rng = random.Random(20261205)
    full = random_tree(400, rng)
    names = ["o", *rng.sample([f"leaf{n:04d}" for n in range(400)], 150)]
    newick.dump(full, tmp_path / "full.nwk", precision=12)
    cut = newick.load(tmp_path / "full.nwk")
    record = keep.cut_to_keep_list(cut, names, "o", "0" * 64)
    assert (record.kept, record.removed) == (151, 250)
    newick.dump(cut, tmp_path / "cut.nwk", precision=12)
    check = keep.check_restriction(
        newick.load(tmp_path / "full.nwk"), newick.load(tmp_path / "cut.nwk")
    )
    assert check.leaves == 151 and check.clades == 2 * 151 - 1


def with_keep_list(config: Path, names: str) -> Path:
    """Add keep_after_build to the fixture project, listing the fixture leaves ``names``."""
    path = config.parent / "keep.txt"
    path.write_text("".join(f"{KEYS[n]}\n" for n in names))
    text = config.read_text().replace(
        'placement_limits = "placement.tsv"',
        'placement_limits = "placement.tsv"\nkeep_after_build = "keep.txt"',
    )
    config.write_text(text)
    return path


def test_the_build_cuts_and_the_published_tree_holds_the_list(tmp_path: Path) -> None:
    config = make_project(tmp_path / "p")
    with_keep_list(config, "oacd")
    assert statuses(config) == dict.fromkeys(TREE_STEPS, "ran")
    build = tmp_path / "p/work/trees/h3/build"
    meta = json.loads((build / "build.json").read_text())
    cut = meta["cut_after_build"]
    assert (cut["leaves_before"], cut["kept"], cut["removed"]) == (5, 4, 1)
    assert cut["restriction_check"]["leaves"] == 4
    assert len(list(newick.load(build / stages.FULL_TREE).leaves())) == 5
    store = Store.open(tmp_path / "p" / "store")
    version = store.version_dir(store.current("trees", f"h3/{FIXTURE_PURPOSE}"))
    meta6 = i6.read_metadata(version)
    assert meta6["leaves"] == 4
    assert meta6["build"]["cut_after_build"]["removed"] == 1


def test_a_changed_keep_list_re_runs_the_build(tmp_path: Path) -> None:
    config = make_project(tmp_path / "p")
    path = with_keep_list(config, "oacd")
    statuses(config)
    assert statuses(config) == dict.fromkeys(TREE_STEPS, "skipped")
    path.write_text("".join(f"{KEYS[n]}\n" for n in "oab"))
    assert statuses(config)["build"] == "ran"


def test_a_build_without_a_list_records_no_cut(tmp_path: Path) -> None:
    config = make_project(tmp_path / "p")
    statuses(config)
    meta = json.loads((tmp_path / "p/work/trees/h3/build/build.json").read_text())
    assert "cut_after_build" not in meta
    assert not (tmp_path / "p/work/trees/h3/build" / stages.FULL_TREE).exists()


def test_a_listed_leaf_missing_from_the_build_stops_the_run(tmp_path: Path) -> None:
    config = make_project(tmp_path / "p")
    path = with_keep_list(config, "oa")
    path.write_text(path.read_text() + "EPI_ISL_999999|EPI999999\n")
    with pytest.raises(JobFailed, match="1 of the 3 leaves to keep are not in the built tree"):
        stages.run(config)


def test_a_lost_full_tree_re_runs_the_build(tmp_path: Path) -> None:
    """built-full.nwk is a declared build output: populate's cut_away and the check read it."""
    config = make_project(tmp_path / "p")
    with_keep_list(config, "oacd")
    statuses(config)
    full = tmp_path / "p/work/trees/h3/build" / stages.FULL_TREE
    full.unlink()
    assert statuses(config)["build"] == "ran"
    assert full.exists()


def leaf_rows(root: Path, drop: str, double: str | None = None) -> Path:
    table = pq.read_table(root / "leaves.parquet")
    rows = table.to_pylist()
    extra = [dict(r) for r in rows if double is not None and r["leaf_id"] == KEYS[double]]
    rows = [r for r in rows if r["leaf_id"] != KEYS[drop]] + extra
    path = root / "bad.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
    return path


def test_a_cut_leaf_twice_cannot_hide_one_without_a_record(tmp_path: Path) -> None:
    root = tmp_path / "p"
    make_project(root)
    path = leaf_rows(root, drop="d", double="b")
    with pytest.raises(stages.StageError, match="appears twice"):
        stages.read_leaves(
            path, read_alignment(root / "alignment.fasta"), frozenset({KEYS["b"], KEYS["d"]})
        )


def test_a_cut_leaf_without_a_record_is_named(tmp_path: Path) -> None:
    root = tmp_path / "p"
    make_project(root)
    path = leaf_rows(root, drop="d")
    with pytest.raises(stages.StageError, match=r"1 of the 2 leaves cut after the build"):
        stages.read_leaves(
            path, read_alignment(root / "alignment.fasta"), frozenset({KEYS["b"], KEYS["d"]})
        )
