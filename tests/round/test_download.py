"""af.round.walk, af.store.roundcopy and af.round.download (Q709: a round reads the server)."""

from __future__ import annotations

import datetime
import json
from pathlib import Path

import pytest

from af.ops.line import Site
from af.round import download, walk
from af.store import Provenance, Store, StoreError, StoreRef
from af.store.roundcopy import ROUND_COPY

from ..helpers import make_round_copy

T0 = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
CHAIN = "labx/h9-hi-x/main"


def _publish(store: Store, kind: str, dataset: str, files: dict[str, str], inputs=()) -> StoreRef:
    with store.build(kind, dataset) as build:
        for rel, text in files.items():
            (build.path / rel).parent.mkdir(parents=True, exist_ok=True)
            (build.path / rel).write_text(text)
        provenance = Provenance(
            step="t", inputs=tuple(inputs), parameters={}, started=T0, finished=T0
        )
        return build.publish(provenance, parent=store.head(kind, dataset))


def _chain_files(n: int) -> dict[str, str]:
    steps = [{"table_id": f"t{i}", "directory": f"steps/{i:04d}", "chosen_file": "chosen.ace"}
             for i in range(n)]  # fmt: skip
    files = {"chain.json": json.dumps({"mode": "chain", "steps": steps})}
    for i in range(n):
        files[f"steps/{i:04d}/step.json"] = json.dumps({"i": i})
        files[f"steps/{i:04d}/chosen.ace"] = f"chart {i}"
        files[f"steps/{i:04d}/merge.ace"] = f"merge {i}"
    return files


@pytest.fixture
def server(tmp_path: Path) -> tuple[Store, StoreRef, StoreRef]:
    """A server store: a tables version, and a chain of three steps made from it."""
    store = Store.create(tmp_path / "server")
    tables = _publish(store, "tables", "labx/h9-hi-x", {"index.json": "{}", "tables/a.json": "a"})
    chain = _publish(store, "chains", CHAIN, _chain_files(3), inputs=[tables])
    return store, chain, tables


def _pin(ref: StoreRef, until: str | None = None) -> dict:
    return {"kind": ref.kind, "dataset": ref.dataset, "version": ref.version, "until_table": until}


def test_the_walk_wants_the_drawn_and_last_steps_and_every_upstream_record(server, tmp_path):
    store, chain, tables = server
    w = walk.walk(store.root, [_pin(chain, until="t0")])
    c = w.held[walk.key("chains", CHAIN, chain.version)]["fetch"]
    assert set(c) == {
        "MANIFEST.json",
        "PROVENANCE.json",
        "chain.json",
        "steps/0000/step.json",
        "steps/0000/chosen.ace",
        "steps/0002/step.json",
        "steps/0002/chosen.ace",
    }
    t = w.held[walk.key("tables", tables.dataset, tables.version)]["fetch"]
    assert set(t) == {"MANIFEST.json", "PROVENANCE.json"}  # a record, not the tables
    assert not w.not_held


def test_a_manifest_that_does_not_hash_to_its_id_stops_the_walk(server):
    store, chain, tables = server
    manifest = store.version_dir(tables) / "MANIFEST.json"
    manifest.chmod(0o644)
    manifest.write_bytes(manifest.read_bytes().replace(b"}", b" }", 1))
    with pytest.raises(walk.WalkError, match="hashes to"):
        walk.walk(store.root, [_pin(chain)])


def test_a_round_copy_verifies_with_its_absent_files_listed(server, tmp_path):
    store, chain, tables = server
    copy = make_round_copy(store.root, tmp_path / "round" / "store", [_pin(chain)])
    held = Store.open(copy)
    held.verify(chain)  # steps/0000..0001 are absent, and listed
    held.verify(tables)
    assert not (held.version_dir(chain) / "steps" / "0001").exists()
    assert not (held.dataset_dir("chains", CHAIN) / "CURRENT").exists()
    doc = json.loads((copy / ROUND_COPY).read_text())
    assert "steps/0001/chosen.ace" in doc["versions"][f"chains/{CHAIN}@{chain.version}"]["absent"]


def test_a_round_copy_still_fails_a_changed_present_file(server, tmp_path):
    """NEGATIVE CONTROL (00-v55): the subset mode excuses absent files only."""
    store, chain, _ = server
    copy = make_round_copy(store.root, tmp_path / "round" / "store", [_pin(chain)])
    held = Store.open(copy)
    drawn = held.version_dir(chain) / "steps" / "0002" / "chosen.ace"
    held.version_dir(chain).joinpath("steps", "0002").chmod(0o755)
    drawn.chmod(0o644)
    drawn.write_text("chart X")  # same size, one byte changed
    with pytest.raises(StoreError, match="content changed: steps/0002/chosen.ace"):
        held.verify(chain)


def test_an_absent_file_not_listed_fails(server, tmp_path):
    store, chain, _ = server
    copy = make_round_copy(store.root, tmp_path / "round" / "store", [_pin(chain)])
    path = copy / ROUND_COPY
    doc = json.loads(path.read_text())
    doc["versions"][f"chains/{CHAIN}@{chain.version}"]["absent"].remove("steps/0001/merge.ace")
    path.write_text(json.dumps(doc))
    with pytest.raises(StoreError, match="missing: steps/0001/merge.ace"):
        Store.open(copy).verify(chain)


def test_a_full_store_is_unchanged(server):
    store, chain, _ = server
    (store.version_dir(chain) / "steps" / "0001").chmod(0o755)
    (store.version_dir(chain) / "steps" / "0001" / "merge.ace").chmod(0o644)
    (store.version_dir(chain) / "steps" / "0001" / "merge.ace").unlink()
    with pytest.raises(StoreError, match="missing: steps/0001/merge.ace"):
        store.verify(chain)


def _download(store: Store, pins: list[dict], out: Path) -> Path:
    """What the line leaves on the laptop: out/walk.json, out/files.txt, staging/<files>."""
    walked = out / "out"
    walk.write(walk.walk(store.root, pins), walked)
    for line in (walked / "files.txt").read_text().splitlines():
        (out / "staging" / line).parent.mkdir(parents=True, exist_ok=True)
        (out / "staging" / line).write_bytes((store.root / line).read_bytes())
    return out


def test_place_checks_every_copied_file_and_writes_nothing_on_a_mismatch(server, tmp_path):
    store, chain, _ = server
    got = _download(store, [_pin(chain)], tmp_path / "dl")
    (
        got / "staging" / "chains" / CHAIN / "versions" / chain.version / "PROVENANCE.json"
    ).write_text("{}")
    with pytest.raises(download.DownloadError, match="PROVENANCE.json differs"):
        download.place(got, tmp_path / "round" / "store", [])
    assert not (tmp_path / "round" / "store").exists()


def test_place_takes_laptop_kinds_from_a_laptop_store_but_never_a_chain(server, tmp_path):
    store, chain, tables = server
    server_only = Store.create(tmp_path / "server-chains")
    _publish(server_only, "chains", CHAIN, _chain_files(3), inputs=[tables])  # same version
    got = _download(server_only, [_pin(chain)], tmp_path / "dl")
    assert json.loads((got / "out" / "walk.json").read_text())["not_held"]  # the tables
    with pytest.raises(download.DownloadError, match="neither by the server nor"):
        download.place(got, tmp_path / "r1" / "store", [])
    download.place(got, tmp_path / "r2" / "store", [store.root])
    Store.open(tmp_path / "r2" / "store").verify(tables)
    lonely = Store.create(tmp_path / "server-empty")
    _publish(lonely, "tables", tables.dataset, {"index.json": "{}", "tables/a.json": "a"})
    got = _download(lonely, [_pin(chain)], tmp_path / "dl2")
    with pytest.raises(download.DownloadError, match="Q713"):
        download.place(got, tmp_path / "r3" / "store", [store.root])


def _site(store: str | None) -> Site:
    return Site(host="hpc", root="/site/af", release="0123456789ab", partition="p",
                exclude=["n1", "n2"], jobs={}, store=store)  # fmt: skip


def test_the_line_walks_on_a_compute_node_and_copies_the_listed_files(server, tmp_path):
    _, chain, _ = server
    line = download.write_line([_pin(chain)], _site("/site/store"), tmp_path / "dl", "r1")
    text = line.read_text()
    assert (
        "srun -p p -N1 -n1 -c1 --exclude=n1,n2 /site/af/releases/0123456789ab/bin/python -I" in text
    )
    assert "--files-from=out/files.txt hpc:/site/store/ staging/" in text
    assert (tmp_path / "dl" / "walk.py").read_bytes() == Path(walk.__file__).read_bytes()
    with pytest.raises(download.DownloadError, match="names no store"):
        download.write_line([_pin(chain)], _site(None), tmp_path / "dl2", "r1")


def test_round_pins_draw_each_chain_at_the_until_table_a_map_names(tmp_path):
    from ..map.test_chain_until import UNTIL
    from ..map.test_roundconfig import GOOD, write

    text = GOOD.replace('layout_stand_in = "charts/example.ace"', 'chain = "lab/a/main"' + UNTIL)
    maps = write(tmp_path, text)
    pins = {"chains/lab/a/main": "0" * 16, "trees/h3/report": "1" * 16}
    got = download.round_pins(pins, [maps])
    assert [(p["kind"], p["dataset"], p["until_table"]) for p in got] == [
        ("chains", "lab/a/main", "lab-a-20260825"),
        ("trees", "h3/report", None),
    ]
