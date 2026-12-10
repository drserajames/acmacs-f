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
    # no name matches, so the AAAAAAA1 records go by date to S1 and its copy S3, in their places
    assert ids == ["EPI_ISL_0000002", "EPI_ISL_0000003", "EPI_ISL_0000001"]
    two, three, one = t.leaves()
    assert t.parent[two] == t.parent[one] == t.parent[three] == 1  # all under P, as in ae
    assert (t.edge[two], t.edge[one], t.edge[three]) == (0.001, 0.001, 0.0)  # ae's own edges
    assert t.clade[two] == "X.1" and t.clade[three] == "X.2"  # af's clades
    assert t.aa_subs[1] == ["K2N"] and t.aa_subs[three] == ["I5V"]  # ae's substitutions
    assert t.aa[1] == A2N and t.aa[three] == A2N  # ae's ancestral and leaf amino acids
    assert len(t) == 5  # root, P, three leaves: S4 dropped, Q removed with S5


def test_the_counts_say_what_was_dropped_and_what_was_not_drawn(tmp_path):
    c = combined(tmp_path)
    assert c.counts == {
        "ae_leaves": 5,
        "ae_sequences": 4,
        "ae_leaves_not_drawn": 2,
        "ae_leaves_without_af_record": 2,
        "ae_sequences_without_af_record": 2,
        "ae_leaves_of_drawn_sequences_given_no_record": 0,
        "af_records_by_isolate": 0,
        "af_records_by_order": 3,
        "af_records_after_group": 0,
        "ae_internal_nodes": 3,
        "internal_nodes_removed": 1,
        "af_records": 4,
        "af_records_without_sequence_hash": 0,
        "af_records_drawn": 3,
        "af_records_not_in_ae_tree": 1,
        "af_records_aa_differs_from_ae": 1,
    }
    assert c.dropped == ["S4_X_BBBBBBB1", "S5_X_CCCCCCC1"]


def placed(tmp_path: Path, ae: list[tuple[str, str]], af: list[tuple[int, str, str, str]]):
    """ae leaves (isolate, hash) under one parent; af records (n, name, date, hash)."""
    path, sha = write_tjz(tmp_path, ae_inner(*(ae_leaf(f"{n}_{h}", 0.001) for n, h in ae)))
    tree = build(inner(*(leaf(n, "X.1", date=d, name=name, aa=A2N) for n, name, d, _ in af)))
    st = StoreTree(tree, dict(PARENTS), "set@v1", {}, {}, {})
    hashes = {f"EPI_ISL_{n:07d}": h for n, _, _, h in af}
    c = aw.combine(aw.read_tjz(path, sha), st, hashes, "TEST")
    return c, [str(c.tree.name[i]) for i in c.tree.leaves()]


def isolate_parts(place: str, n: int) -> list[str]:
    """An invented isolate, joined at run time so no strain-shaped literal sits in the source."""
    return ["PLACE" + place, str(n), "2025"]


def af_name(place: str, n: int) -> str:
    return "/".join(["A", *isolate_parts(place, n)])


def ae_name(place: str, n: int, suffix: str = "") -> str:
    return "/".join(isolate_parts(place, n)) + suffix


def test_one_record_per_copy_is_drawn_in_aes_attach_order(tmp_path):
    """Each record takes the place of the ae leaf naming its isolate, wherever that leaf sits:
    the drawn rows are ae's rows, however the records' dates run."""
    ae = [(ae_name("A", 3, "_MDCK1"), "AAAAAAA1"), (ae_name("B", 5), "BBBBBBB1"),
          (ae_name("A", 1, "_E3"), "AAAAAAA1"), (ae_name("A", 2), "AAAAAAA1")]  # fmt: skip
    af = [(1, af_name("A", 1), "2025-01-01", "AAAAAAA1"),
          (2, af_name("A", 2), "2025-02-01", "AAAAAAA1"),
          (3, af_name("A", 3), "2025-03-01", "AAAAAAA1"),
          (4, af_name("B", 5), "2025-04-01", "BBBBBBB1")]  # fmt: skip
    c, rows = placed(tmp_path, ae, af)
    assert rows == [af_name("A", 3), af_name("B", 5), af_name("A", 1), af_name("A", 2)]
    assert c.counts["af_records_by_isolate"] == 4 and c.counts["af_records_by_order"] == 0


def test_records_without_their_isolate_fill_the_rest_in_order_then_follow_the_group(tmp_path):
    ae = [(ae_name("A", 1), "AAAAAAA1"), (ae_name("B", 5), "BBBBBBB1"),
          (ae_name("A", 2), "AAAAAAA1"), (ae_name("A", 3), "AAAAAAA1"),
          (ae_name("C", 7), "BBBBBBB1")]  # fmt: skip
    af = [(1, af_name("A", 3), "2025-01-01", "AAAAAAA1"),  # named: isolate A-3's place
          (2, af_name("A", 1), "2025-02-01", "AAAAAAA1"),  # named: isolate A-1's place
          (3, af_name("A", 9), "2025-03-01", "AAAAAAA1"),  # unnamed: the free A-2 place
          (4, af_name("A", 8), "2025-04-01", "AAAAAAA1"),  # unnamed, no place left: after
          (5, af_name("B", 5), "2025-04-01", "BBBBBBB1")]  # fmt: skip
    c, rows = placed(tmp_path, ae, af)
    assert rows == [af_name("A", 1), af_name("B", 5), af_name("A", 9),
                    af_name("A", 3), af_name("A", 8)]  # fmt: skip
    assert (c.counts["af_records_by_isolate"], c.counts["af_records_by_order"],
            c.counts["af_records_after_group"]) == (3, 1, 1)  # fmt: skip
    # isolate C-7 shares a drawn sequence but no record was left for it: listed, not drawn
    assert c.dropped == [ae_name("C", 7, "_BBBBBBB1")]
    assert c.counts["ae_leaves_of_drawn_sequences_given_no_record"] == 1
    assert c.counts["ae_leaves_without_af_record"] == 0


def test_exact_spelling_matches_first_and_each_copy_takes_its_own_leaf(tmp_path):
    """AD's tree can name one isolate in two spellings with one sequence. A record takes the leaf
    spelled as it is; a record matching only once reduced still finds its isolate; and two
    records of one isolate take one copy each, rather than both going to the first."""
    hyphened, plain = "/".join(["PLACEA", "X-1", "2025"]), "/".join(["PLACEA", "X1", "2025"])
    second = "/".join(["PLACEA", "X2", "2025"])
    reduced_ae = "/".join(["PLACEB", "Y3", "2025"])
    reduced_af = "/".join(["A", "PLACEB", "Y-3", "2025"])
    ae = [(hyphened, "AAAAAAA1"), (plain, "AAAAAAA1"), (second + "_MDCK1", "AAAAAAA1"),
          (second + "_E1", "AAAAAAA1"), (reduced_ae, "AAAAAAA1")]  # fmt: skip
    af = [(1, "A/" + plain, "2025-01-01", "AAAAAAA1"),
          (2, "A/" + second, "2025-02-01", "AAAAAAA1"),
          (3, "A/" + second, "2025-03-01", "AAAAAAA1"),
          (4, reduced_af, "2025-04-01", "AAAAAAA1")]  # fmt: skip
    c, rows = placed(tmp_path, ae, af)
    assert rows == ["A/" + plain, "A/" + second, "A/" + second, reduced_af]
    assert c.counts["af_records_by_isolate"] == 4 and c.counts["af_records_by_order"] == 0
    assert c.dropped == [hyphened + "_AAAAAAA1"]  # the spelling no record has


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
