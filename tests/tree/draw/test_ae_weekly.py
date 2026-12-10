"""AD/ae's weekly tree drawn with af's records and clades (af.tree.draw.ae_weekly). Synthetic only:
invented names, invented 8-hex sequence hashes, invented sequences."""

from __future__ import annotations

import datetime
import json
import lzma
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("numpy", reason="numpy not installed: af.tree.draw needs it")

from af.store import StoreRef  # noqa: E402
from af.tree.draw import ae_weekly as aw  # noqa: E402
from af.tree.draw import roundconfig as rc  # noqa: E402
from af.tree.draw.store import StoreTree  # noqa: E402
from af.util.artefacts import sha256_path  # noqa: E402
from af.util.config import load_config  # noqa: E402

from ..tree_fixtures import built, records, states_for  # noqa: E402
from .synthetic import BASE, PARENTS, build, inner, leaf, mutate  # noqa: E402
from .test_roundconfig import overrides, write_config  # noqa: E402

MOMENT = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)


@pytest.fixture
def published(tmp_path: Path) -> tuple[Path, StoreRef]:
    """A store holding one small populated tree version (test_roundconfig's own shape)."""
    from af.store import Provenance, Store
    from af.tree.io import i6
    from af.tree.populate import populate

    tree, ids = built()
    populated = populate(tree, "h3", records(), states_for(ids), branch_scale="mutations")
    store = Store.create(tmp_path / "store")
    provenance = Provenance("trees.populate", (), {"backend": "stub"}, MOMENT, MOMENT)
    return store.root, i6.publish(store, populated, "report", provenance)


A2N = mutate(BASE, "K2N")


def ae_leaf(name: str, edge: float | None, aa: str = A2N, subs: tuple[str, ...] = ()) -> dict:
    node: dict[str, Any] = {"n": name, "a": aa, "A": list(subs)}
    if edge is not None:
        node["l"] = edge
    return node


def ae_inner(*children: dict, edge: float | None = None, aa: str = BASE, subs=()) -> dict:
    node: dict[str, Any] = {"t": list(children), "a": aa, "A": list(subs)}
    if edge is not None:
        node["l"] = edge
    return node


def ae_tree() -> dict:
    """ae's shape: S3 is a copy of S1 (same hash), a sibling with S1's edge.

    root
     +- P (edge .002, K2N)  -> S1 #AAAAAAA1 (.001), S2 #AAAAAAA2, S3 #AAAAAAA1 (.001)
     +- S4 #BBBBBBB1 (.003)                    af has no record: dropped
     +- Q (edge .004) -> S5 #CCCCCCC1          af has no record: Q goes too
    """
    return ae_inner(
        ae_inner(
            ae_leaf("S1_X_AAAAAAA1", 0.001),
            ae_leaf("S2_X_AAAAAAA2", None, subs=("I5V",)),
            ae_leaf("S3_X_AAAAAAA1", 0.001),
            edge=0.002,
            aa=A2N,
            subs=("K2N",),
        ),
        ae_leaf("S4_X_BBBBBBB1", 0.003, aa=BASE),
        ae_inner(ae_leaf("S5_X_CCCCCCC1", 0.001, aa=BASE), edge=0.004),
    )


def write_tjz(tmp_path: Path, tree: dict, version: str = aw.TJZ_VERSION) -> tuple[Path, str]:
    path = tmp_path / "weekly.tjz"
    doc = {"  version": version, "v": "TEST", "tree": tree}
    path.write_bytes(lzma.compress(json.dumps(doc).encode()))
    return path, sha256_path(path)


def af_side() -> tuple[StoreTree, dict[str, str]]:
    """Four af records: two share AAAAAAA1, one is AAAAAAA2, one is a sequence ae lacks."""
    tree = build(
        inner(
            leaf(1, "X.1", date="2025-05-01", aa=A2N),
            leaf(2, "X.1", date="2025-04-01", aa=A2N),
            leaf(3, "X.2", date="2025-03-01", aa=BASE),  # differs from ae's leaf aa
            leaf(4, "X.2"),
        )
    )
    flags = {"EPI_ISL_0000001": ["clock outlier"], "EPI_ISL_0000004": ["long branch"]}
    st = StoreTree(tree, dict(PARENTS), "set@v1", {}, flags, {"tree_nodes": "sha256:x"})
    hashes = {
        "EPI_ISL_0000001": "AAAAAAA1",
        "EPI_ISL_0000002": "AAAAAAA1",
        "EPI_ISL_0000003": "AAAAAAA2",
        "EPI_ISL_0000004": "DDDDDDD1",
    }
    return st, hashes


def combined(tmp_path: Path) -> aw.Combined:
    path, sha = write_tjz(tmp_path, ae_tree())
    af, hashes = af_side()
    return aw.combine(aw.read_tjz(path, sha), af, hashes, "TEST")


def test_each_sequence_group_becomes_the_af_records_with_that_sequence(tmp_path):
    t = combined(tmp_path).tree
    ids = [t.leaf_id[i] for i in t.leaves()]
    # the AAAAAAA1 group (S1 + its copy S3) is af records 2 and 1, by date, in S1's slot
    assert ids == ["EPI_ISL_0000002", "EPI_ISL_0000001", "EPI_ISL_0000003"]
    two, one, three = t.leaves()
    assert t.parent[two] == t.parent[one] == t.parent[three] == 1  # all under P, as in ae
    assert (t.edge[two], t.edge[one], t.edge[three]) == (0.001, 0.001, 0.0)  # S1's edge; S2 none
    assert t.clade[two] == "X.1" and t.clade[three] == "X.2"  # af's clades
    assert t.aa_subs[1] == ["K2N"] and t.aa_subs[three] == ["I5V"]  # ae's substitutions
    assert t.aa[1] == A2N and t.aa[three] == A2N  # ae's ancestral and leaf amino acids
    assert len(t) == 5  # root, P, three leaves: S4 dropped, Q removed with S5


def test_the_counts_say_what_was_dropped_and_what_was_not_drawn(tmp_path):
    c = combined(tmp_path)
    assert c.counts == {
        "ae_leaves": 5,
        "ae_sequences": 4,
        "ae_leaves_without_af_record": 2,
        "ae_sequences_without_af_record": 2,
        "ae_internal_nodes": 3,
        "internal_nodes_removed": 1,
        "af_records": 4,
        "af_records_without_sequence_hash": 0,
        "af_records_drawn": 3,
        "af_records_not_in_ae_tree": 1,
        "af_records_aa_differs_from_ae": 1,
    }
    assert c.dropped == ["S4_X_BBBBBBB1", "S5_X_CCCCCCC1"]


def test_a_sequence_under_two_parents_is_refused(tmp_path):
    tree = ae_inner(
        ae_inner(ae_leaf("S1_X_AAAAAAA1", 0.001), edge=0.001),
        ae_leaf("S9_X_AAAAAAA1", 0.002),
    )
    path, sha = write_tjz(tmp_path, tree)
    af, hashes = af_side()
    with pytest.raises(aw.AeWeeklyError, match="two parents"):
        aw.combine(aw.read_tjz(path, sha), af, hashes, "TEST")


def test_a_tree_with_no_af_record_is_refused(tmp_path):
    path, sha = write_tjz(tmp_path, ae_inner(ae_leaf("S1_X_EEEEEEE1", 0.001)))
    af, hashes = af_side()
    with pytest.raises(aw.AeWeeklyError, match="nothing to draw"):
        aw.combine(aw.read_tjz(path, sha), af, hashes, "TEST")


def test_a_leaf_without_ae_hash_is_refused(tmp_path):
    path, sha = write_tjz(tmp_path, ae_inner(ae_leaf("S1_NOHASH", 0.001)))
    af, hashes = af_side()
    with pytest.raises(aw.AeWeeklyError, match="sequence hash"):
        aw.combine(aw.read_tjz(path, sha), af, hashes, "TEST")


def test_a_tree_file_other_than_the_one_named_is_refused(tmp_path):
    path, _ = write_tjz(tmp_path, ae_tree())
    with pytest.raises(aw.AeWeeklyError, match="sha256"):
        aw.read_tjz(path, "0" * 64)


def test_a_tree_file_of_another_format_is_refused(tmp_path):
    path, sha = write_tjz(tmp_path, ae_tree(), version="phylogenetic-tree-v2")
    with pytest.raises(aw.AeWeeklyError, match="format"):
        aw.read_tjz(path, sha)


def test_read_keeps_the_files_child_order_in_pre_order(tmp_path):
    path, sha = write_tjz(tmp_path, ae_tree())
    nodes = aw.read_tjz(path, sha)
    assert [n.name for n in nodes] == [
        None, None, "S1_X_AAAAAAA1", "S2_X_AAAAAAA2", "S3_X_AAAAAAA1",
        "S4_X_BBBBBBB1", None, "S5_X_CCCCCCC1",
    ]  # fmt: skip
    assert [n.parent for n in nodes] == [-1, 0, 1, 1, 1, 0, 0, 6]


def test_the_source_records_the_tree_file_and_keeps_flags_of_drawn_records_only(
    tmp_path, monkeypatch
):
    path, sha = write_tjz(tmp_path, ae_tree())
    af, hashes = af_side()
    source = aw.AeWeeklyTree(tmp_path, StoreRef("trees", "h3/x", "0" * 16, "0" * 64), path, sha)
    monkeypatch.setattr(aw.AeWeeklyTree, "combined", lambda self: (
        aw.combine(aw.read_tjz(path, sha), af, hashes, "TEST"), af))  # fmt: skip
    s = source.load()
    assert s.inputs["ae_weekly_tree"] == "sha256:" + sha
    assert s.inputs["tree_nodes"] == "sha256:x"
    assert s.flags == {"EPI_ISL_0000001": ["clock outlier"]}  # record 4 is not drawn
    assert s.parents == PARENTS and s.clade_set_version == "set@v1"
    assert source.identity()["ae_weekly_tree"] == "sha256:" + sha
    assert source.refs() == [source.clades]


def weekly_rows(path: Path, sha: str, reason: str = "test") -> str:
    return (
        f'ae_weekly = {{ tjz = "{path}", sha256 = "{sha}", run = "test-run", '
        f'reason = "{reason}" }}\n'
    )


def test_a_round_names_the_weekly_tree_with_a_run_and_a_reason(tmp_path, published):
    path, sha = write_tjz(tmp_path, ae_tree())
    root, ref = published
    config = load_config(write_config(tmp_path, ref, weekly_rows(path, sha, " ")), rc.TreesConfig)
    with pytest.raises(rc.RoundTreesError, match="a run and a reason"):
        rc.ae_weekly_source(config, "h3", root)


def test_a_round_without_ae_weekly_draws_its_own_tree(tmp_path, published):
    root, ref = published
    config = load_config(write_config(tmp_path, ref), rc.TreesConfig)
    assert rc.ae_weekly_source(config, "h3", root) is None


def test_the_job_draws_from_the_weekly_tree_when_named(tmp_path, published, monkeypatch):
    root, ref = published
    from af.store import Store
    from af.tree.draw.store import load_version

    af = load_version(Store.open(root).resolve(ref, verify=True))
    first, second = (str(af.tree.leaf_id[i]) for i in af.tree.leaves()[:2])
    tree = ae_inner(ae_leaf("S1_X_AAAAAAA1", 0.001), ae_leaf("S2_X_AAAAAAA2", 0.002))
    path, sha = write_tjz(tmp_path, tree)
    monkeypatch.setattr(aw, "af_hashes", lambda store, r, ids: {
        first: "AAAAAAA1", second: "AAAAAAA2"})  # fmt: skip
    config = load_config(write_config(tmp_path, ref, weekly_rows(path, sha)), rc.TreesConfig)
    job = rc.job(config, overrides(tmp_path), "h3", Store.open(root), tmp_path / "out")
    assert isinstance(job.source, aw.AeWeeklyTree)
    s = job.source.load()
    assert [s.tree.leaf_id[i] for i in s.tree.leaves()] == [first, second]
    assert job.source.refs() == [ref]
