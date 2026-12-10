"""compare on a tree figure drawn on an AD/ae tree file (af.tree.draw.ae_weekly). Synthetic only.

The positive control (00, 10 Dec 2026): AD/ae's tree and the af tree that gave the records have
different topologies, so a comparison that reads the af tree reports a difference that is not on
the page. compare must read the drawn one.
"""

from __future__ import annotations

import datetime as dt
import json
import lzma
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from af.report.compare import ae_hash, run
from af.store import Provenance, Store, StoreRef
from af.util.artefacts import sha256_path

T0 = dt.datetime(2026, 12, 10, tzinfo=dt.UTC)
N = 8
SEQ = {i: "ACGT" * (i + 5) for i in range(N)}
HASH = {i: ae_hash.ae_hash(SEQ[i]) for i in range(N)}


def epi(i: int) -> str:
    return f"EPI_ISL_{900000 + i}|EPI{900000 + i}"


def sequences(store: Store, dataset: str, rows: range) -> StoreRef:
    with store.build("sequences", dataset) as build:
        part = build.path / "sequences" / "pull=test"
        part.mkdir(parents=True)
        ids = [epi(i).split("|") for i in rows]
        table = {"epi_isl": [e for e, _ in ids], "accession": [a for _, a in ids],
                 "nuc_aligned": [SEQ[i] for i in rows]}  # fmt: skip
        pq.write_table(pa.table(table), part / "part-0.parquet")
        return build.publish(Provenance("test", (), {}, T0, T0))


def af_tree(store: Store, upstream: tuple[StoreRef, ...], newick: str) -> StoreRef:
    with store.build("trees", "h3/test") as build:
        (build.path / "tree.json").write_text(
            json.dumps({"branch_scale": "mutations", "alignment_length": 100})
        )
        (build.path / "tree.nwk").write_text(newick)
        return build.publish(Provenance("test", upstream, {}, T0, T0))


def leaf(i: int) -> dict[str, Any]:
    return {"n": f"SOMEPLACE/{i}/2025_{HASH[i]}", "l": 0.0}


def pair(a: int, b: int) -> dict[str, Any]:
    return {"t": [leaf(a), leaf(b)], "l": 0.01}


def write_tjz(path: Path) -> str:
    """AD/ae's topology: ((0,1),(2,3)),((4,5),(6,7)), one mutation on every internal branch."""
    tree = {"t": [{"t": [pair(0, 1), pair(2, 3)], "l": 0.01},
                  {"t": [pair(4, 5), pair(6, 7)], "l": 0.01}]}  # fmt: skip
    doc = {"  version": "phylogenetic-tree-v3", "tree": tree}
    path.write_bytes(lzma.compress(json.dumps(doc).encode()))
    return sha256_path(path)


def cherry(a: int, b: int) -> str:
    return f"('{epi(a)}':0,'{epi(b)}':0):0.01"


# af's own topology, which the figure did NOT draw: ((0,4),(2,6)),((1,5),(3,7))
AF_NEWICK = f"(({cherry(0, 4)},{cherry(2, 6)}):0.01,({cherry(1, 5)},{cherry(3, 7)}):0.01);"


@pytest.fixture
def setup(tmp_path: Path) -> tuple[Store, dict[str, Any], dict[str, Any]]:
    store = Store.create(tmp_path / "store")
    seqs = sequences(store, "h3", range(N))
    tree = af_tree(store, (seqs,), AF_NEWICK)
    tjz = tmp_path / "h3.asr.after-2021.tjz"
    sha = write_tjz(tjz)
    ref = {"provenance": {"tree": str(tjz), "tree_sha256": sha}}
    shown = [{"id": epi(i), "name": f"A/SOMEPLACE/{i}/2025", "shown": i != 7, "order": i,
              "clade": "X", "depth": 0.0} for i in range(N)]  # fmt: skip
    new = {"title": "t", "tree": {"leaves": shown, "sections": [], "time_series": []},
           "provenance": {"store_refs": [tree.to_json()], "inputs": {}}}  # fmt: skip
    return store, ref, new


def test_an_af_drawn_figure_still_compares_af_topology(setup) -> None:
    store, ref, new = setup
    res = run.tree_topology(ref, new, store, 0)
    assert res["tested"] and res["rf_normalised"] > 0  # af's tree differs from AD's, as built


def test_a_figure_drawn_on_the_reference_file_compares_the_drawn_topology(setup) -> None:
    store, ref, new = setup
    new["provenance"]["inputs"]["ae_weekly_tree"] = "sha256:" + ref["provenance"]["tree_sha256"]
    res = run.tree_topology(ref, new, store, 0)
    assert res["tested"] and res["rf_normalised"] == 0  # the topology on the page is AD's
    assert res["common_leaves"] == N - 1  # only what the figure draws (leaf 7 is not shown)
    assert res["new_tree"].startswith("AD/ae sha256:")


def test_a_figure_drawn_on_another_ae_file_is_not_tested(setup) -> None:
    store, ref, new = setup
    new["provenance"]["inputs"]["ae_weekly_tree"] = "sha256:" + "0" * 64
    res = run.tree_topology(ref, new, store, 0)
    assert res["tested"] is False and "not named" in res["why"]


def test_a_relabelled_tree_hashes_from_its_nearest_sequences_version(tmp_path: Path) -> None:
    """Source build on an older pull; the relabel names the newer one, which alone has leaf 7."""
    store = Store.create(tmp_path / "store")
    old = sequences(store, "h3", range(N - 1))
    new_seqs = sequences(store, "h3", range(N))
    source = af_tree(store, (old,), AF_NEWICK)
    relabel = af_tree(store, (source, new_seqs), AF_NEWICK + " ")
    assert ae_hash.nearest_sequences(store, relabel) == new_seqs
    doc = {"title": "t", "provenance": {"store_refs": [relabel.to_json()]},
           "tree": {"leaves": [{"id": epi(7), "name": "n", "shown": True}]}}  # fmt: skip
    hashes, used = ae_hash.figure_hashes(store, doc)
    assert hashes == {epi(7): HASH[7]} and used["sequences_version"] == str(new_seqs)


def test_two_sequences_versions_at_one_distance_are_refused(tmp_path: Path) -> None:
    store = Store.create(tmp_path / "store")
    a, b = sequences(store, "h3", range(2)), sequences(store, "h3", range(3))
    tree = af_tree(store, (a, b), AF_NEWICK)
    with pytest.raises(ValueError, match="same distance"):
        ae_hash.nearest_sequences(store, tree)
