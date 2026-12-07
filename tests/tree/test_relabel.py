"""af.tree.relabel: a published tree relabelled at another clade set, never rebuilt. Synthetic."""

from __future__ import annotations

import datetime
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pyarrow.parquet as pq
import pytest

from af.clades.from_tree import check_tree_identities
from af.store import Provenance, Store, StoreRef
from af.tree import relabel as R
from af.tree.io import i6
from af.tree.populate import CladeCall, CladeResult, PopulatedTree, populate
from af.tree.report_stage import source_clock_settings

from ..clades.test_from_tree import leaf_sequences
from .tree_fixtures import KEYS, LEAF_SEQ, built, records, states_for

ALIGNMENT = {KEYS[n]: LEAF_SEQ[n] for n in "oabcd"}
NOW = datetime.datetime(2026, 12, 7, tzinfo=datetime.UTC)


def engine(version: str, inner: str):
    """Leaves J, internal nodes ``inner`` (a child of J). Two versions differ only by name."""

    def assign(nodes):
        calls = {n.node_id: CladeCall("J" if n.is_leaf else inner, support=2) for n in nodes}
        return CladeResult(version, calls, {"J": None, inner: "J"})

    return assign


def labelled(assigner):
    tree, ids = built()
    return populate(
        tree,
        "h3",
        records(),
        states_for(ids),
        branch_scale="mutations",
        assign_clades=assigner,
        continent_of=lambda record: "EUROPE" if record.region == "Europe" else None,
        outgroup=KEYS["o"],
    )


def written(populated, directory: Path) -> Path:
    directory.mkdir()
    i6.write(populated, directory, "weekly", {"sequences": {}, "leaves": 5})
    return directory


def relabelled(source: Path, assigner) -> PopulatedTree:
    return R.relabel(i6.read(source, ALIGNMENT), assigner, None)


def clades(directory: Path) -> list[str | None]:
    return pq.read_table(directory / i6.NODES_FILE, columns=["clade"])["clade"].to_pylist()


def test_a_rename_changes_the_clade_fields_and_nothing_else(tmp_path: Path) -> None:
    parent = written(labelled(engine("nom@1", "J.1")), tmp_path / "parent")
    child = written(relabelled(parent, engine("nom@2", "K")), tmp_path / "child")
    assert R.relabel_only(parent, child) == []
    assert "K" in clades(child) and "J.1" not in clades(child)
    meta = i6.read_metadata(child)
    assert meta["clade_set_version"] == meta["counts"]["clade_set_version"] == "nom@2"
    assert meta["clade_parents"] == {"J": None, "K": "J"}
    before = i6.read_metadata(parent)["counts"]
    assert {k: v for k, v in meta["counts"].items() if k != "clade_set_version"} == {
        k: v for k, v in before.items() if k != "clade_set_version"
    }


def test_relabelling_writes_what_populate_would_have_written(tmp_path: Path) -> None:
    """One copy of the clade step: relabel at B of a tree labelled at A = populate at B."""
    direct = written(labelled(engine("nom@2", "K")), tmp_path / "direct")
    parent = written(labelled(engine("nom@1", "J.1")), tmp_path / "parent")
    child = written(relabelled(parent, engine("nom@2", "K")), tmp_path / "child")
    for name in (i6.NODES_FILE, i6.TREE_FILE, i6.ANCESTRAL_FILE):
        assert (direct / name).read_bytes() == (child / name).read_bytes(), name
    assert i6.read_metadata(direct) == i6.read_metadata(child)


def test_an_old_count_of_the_clade_step_does_not_survive_a_relabel(tmp_path: Path) -> None:
    source = labelled(engine("nom@1", "J.1"))
    source.counts["clade_review"] = {"topmost": 3}
    parent = written(source, tmp_path / "parent")
    child = written(relabelled(parent, engine("nom@2", "K")), tmp_path / "child")
    assert "clade_review" not in i6.read_metadata(child)["counts"]
    assert R.relabel_only(parent, child) == []


def test_the_relabel_only_check_catches_anything_else_that_moved(tmp_path: Path) -> None:
    parent = written(labelled(engine("nom@1", "J.1")), tmp_path / "parent")
    moved = relabelled(parent, engine("nom@2", "K"))
    leaf = next(iter(moved.tree.leaves()))
    leaf.branch_length += 0.5
    moved.ml_lengths[leaf.node_id] += 0.5
    moved.counts["leaves"] += 1
    found = R.relabel_only(parent, written(moved, tmp_path / "child"))
    assert any(line.startswith(i6.TREE_FILE) for line in found)
    assert any("'edge'" in line for line in found)
    assert any("'counts'" in line for line in found)


def test_a_missing_file_is_caught(tmp_path: Path) -> None:
    parent = written(labelled(engine("nom@1", "J.1")), tmp_path / "parent")
    child = written(relabelled(parent, engine("nom@2", "K")), tmp_path / "child")
    (child / i6.ANCESTRAL_FILE).unlink()
    assert R.relabel_only(parent, child) == [
        f"{i6.ANCESTRAL_FILE}: in only one of the two versions"
    ]


CLOCK = {"z_threshold": 4.0, "branch_threshold": None, "earliest": "1977-01-01", "min_leaves": 20}


def provenance(step: str, *inputs: StoreRef, **parameters: object) -> Provenance:
    return Provenance(step=step, inputs=inputs, parameters=parameters, started=NOW, finished=NOW)


def populate_record(directory: Path, name: str) -> None:
    """The populate step's record beside ``name``, the shape af.tree.stages writes."""
    record = {"step": "h3.populate", "parameters": {"purpose": "weekly", "clock": CLOCK}}
    (directory / (name + ".provenance.json")).write_text(json.dumps(record))


def publish_source(store: Store, assigner, *, cite: bool = True) -> StoreRef:
    """A weekly tree as af.tree.stages publishes one: citing the sequences its leaves came
    from (also in tree.json's source), with a populate record beside each file."""
    sequences = leaf_sequences(store)
    with store.build("trees", "h3/weekly") as build:
        source = {"sequences": sequences.to_json(), "leaves": 5}
        i6.write(labelled(assigner), build.path, "weekly", source)
        for name in (i6.TREE_FILE, i6.NODES_FILE, i6.META_FILE):
            populate_record(build.path, name)
        inputs = (sequences,) if cite else ()
        return build.publish(provenance("h3.publish", *inputs))


def publish_child(store: Store, ref: StoreRef, check, inner: str = "K") -> StoreRef:
    version = store.version_dir(ref)
    meta = i6.read_metadata(version)
    result = R.relabel(i6.read(version, ALIGNMENT), engine(f"nom@{inner}", inner), None)
    parameters = {"relabelled_from": ref.to_json(), "reused": R.REUSED}
    sequences = R.parent_sequences(version, meta)
    return R.publish(store, result, ref, meta, [sequences], parameters, NOW, None, check, version)


def test_only_the_current_version_is_relabelled(tmp_path: Path) -> None:
    store = Store.create(tmp_path / "store")
    first = publish_source(store, engine("nom@1", "J.1"))
    second = publish_source(store, engine("nom@0", "J.0"))
    assert R.check_source(store, f"h3/weekly@{second.version}") == (second, None)
    with pytest.raises(R.RelabelError, match="not the dataset's CURRENT"):
        R.check_source(store, f"h3/weekly@{first.version}")
    with pytest.raises(ValueError, match="never CURRENT"):
        R.check_source(store, "h3/weekly")


def test_a_relabel_of_the_source_is_superseded_and_nothing_else(tmp_path: Path) -> None:
    store = Store.create(tmp_path / "store")
    first = publish_source(store, engine("nom@1", "J.1"))
    second = publish_source(store, engine("nom@0", "J.0"))
    child = publish_child(store, second, lambda directory: None)
    # CURRENT is a relabel of `second`: relabelling `second` again supersedes it
    assert R.check_source(store, f"h3/weekly@{second.version}") == (second, child)
    # ...but not a relabel of another version
    with pytest.raises(R.RelabelError, match="not a relabel of it"):
        R.check_source(store, f"h3/weekly@{first.version}")
    # and a CURRENT published by anything else is never superseded
    publish_source(store, engine("nom@3", "J.3"))
    with pytest.raises(R.RelabelError, match="not a relabel of it"):
        R.check_source(store, f"h3/weekly@{second.version}")


def test_the_superseding_child_follows_the_one_it_supersedes(tmp_path: Path) -> None:
    store = Store.create(tmp_path / "store")
    ref = publish_source(store, engine("nom@1", "J.1"))
    child = publish_child(store, ref, lambda directory: None, inner="K")
    again = publish_child(store, ref, lambda directory: None, inner="L")
    assert store.current("trees", "h3/weekly") == again != child
    history = (store.dataset_dir("trees", "h3/weekly") / "HISTORY.jsonl").read_text()
    assert json.loads(history.splitlines()[-1])["parent"] == child.version
    assert R.relabel_only(store.version_dir(ref), store.version_dir(again)) == []


def test_the_relabelled_tree_is_published_as_the_child_of_its_source(tmp_path: Path) -> None:
    store = Store.create(tmp_path / "store")
    ref = publish_source(store, engine("nom@1", "J.1"))
    child = publish_child(store, ref, lambda directory: None)
    assert store.current("trees", "h3/weekly") == child != ref
    history = (store.dataset_dir("trees", "h3/weekly") / "HISTORY.jsonl").read_text()
    last = json.loads(history.splitlines()[-1])
    assert last["parent"] == ref.version and last["step"] == R.STEP
    recorded = json.loads((store.resolve(child) / "PROVENANCE.json").read_text())
    assert recorded["parameters"]["reused"] == R.REUSED
    assert R.relabel_only(store.version_dir(ref), store.version_dir(child)) == []


def test_a_relabelled_child_passes_the_clade_stage_identity_check(tmp_path: Path) -> None:
    """04, 7 Dec 2026: a relabelled tree must name its sequences, as any tree does."""
    store = Store.create(tmp_path / "store")
    ref = publish_source(store, engine("nom@1", "J.1"))
    child = publish_child(store, ref, lambda directory: None)
    rows = [
        SimpleNamespace(epi_isl=k.split("|")[0], accession=k.split("|")[1]) for k in KEYS.values()
    ]
    named = check_tree_identities(store, child, cast(Any, rows))
    assert named == R.parent_sequences(
        store.version_dir(ref), i6.read_metadata(store.version_dir(ref))
    )


def test_a_source_naming_no_sequences_is_refused(tmp_path: Path) -> None:
    store = Store.create(tmp_path / "store")
    ref = publish_source(store, engine("nom@1", "J.1"), cite=False)
    version = store.version_dir(ref)
    with pytest.raises(R.RelabelError, match="0 sequences inputs"):
        R.parent_sequences(version, i6.read_metadata(version))


def test_a_sequences_input_that_is_not_the_export_s_is_refused(tmp_path: Path) -> None:
    store = Store.create(tmp_path / "store")
    ref = publish_source(store, engine("nom@1", "J.1"))
    version = store.version_dir(ref)
    meta = i6.read_metadata(version)
    meta["source"]["sequences"] = {**meta["source"]["sequences"], "version": "0" * 16}
    with pytest.raises(R.RelabelError, match="is not the export's"):
        R.parent_sequences(version, meta)


def test_only_the_unchanged_file_s_step_record_is_carried(tmp_path: Path) -> None:
    """The report stage reads its clock thresholds from the populate record; tree.nwk is
    unchanged by a relabel, so its record is still true and goes with it. The others are not."""
    store = Store.create(tmp_path / "store")
    ref = publish_source(store, engine("nom@1", "J.1"))
    child = publish_child(store, ref, lambda directory: None)
    records = sorted(p.name for p in store.version_dir(child).glob("*.provenance.json"))
    assert records == [i6.TREE_FILE + ".provenance.json"]
    assert source_clock_settings(store.version_dir(child)) == source_clock_settings(
        store.version_dir(ref)
    )


def test_a_failed_gate_publishes_nothing(tmp_path: Path) -> None:
    store = Store.create(tmp_path / "store")
    ref = publish_source(store, engine("nom@1", "J.1"))

    def refuse(directory: Path) -> None:
        raise R.RelabelError("gate failed")

    with pytest.raises(R.RelabelError, match="gate failed"):
        publish_child(store, ref, refuse)
    assert store.current("trees", "h3/weekly") == ref
    versions = store.dataset_dir("trees", "h3/weekly") / "versions"
    assert [p.name for p in versions.iterdir()] == [ref.version]


def git(clone: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(clone), *args], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_the_clone_must_be_at_the_pin_and_clean(tmp_path: Path) -> None:
    clone = tmp_path / "nomenclature"
    clone.mkdir()
    git(clone, "init", "-q")
    (clone / "J.yml").write_text("name: J\n")
    git(clone, "add", ".")
    git(clone, "-c", "user.name=t", "-c", "user.email=t@example.org", "commit", "-qm", "one")
    pin = git(clone, "rev-parse", "HEAD")
    assert R.check_clone(clone, pin) == []
    assert R.check_clone(clone, "0" * 40) == [f"{clone} is at {pin}, not the clade pin {'0' * 40}"]
    (clone / "J.yml").write_text("name: K\n")
    assert R.check_clone(clone, pin) == [f"{clone} has local changes"]


def test_a_spec_must_name_the_full_pin(tmp_path: Path) -> None:
    spec = tmp_path / "relabel.toml"
    lines = [
        'store = "s"',
        'source = "h3/weekly@0"',
        'export = "e"',
        'nomenclature = "n"',
        'clade_set = "A(H3N2)"',
        'clade_pin = "abc123"',
        'clade_conflicts = "c"',
        'placement_limits = "p"',
    ]
    spec.write_text("\n".join(lines) + "\n")
    with pytest.raises(R.RelabelError, match="full commit"):
        R.load_spec(spec)


def test_the_label_changes_are_counted_rename_by_rename(tmp_path: Path) -> None:
    parent = written(labelled(engine("nom@1", "J.1")), tmp_path / "parent")
    source = i6.read(parent, ALIGNMENT)
    before = R.leaf_clades(source)
    after = R.leaf_clades(R.relabel(source, engine("nom@2", "K"), None))
    assert R.label_changes(before, after) == {("J", "J"): 5}
    renamed = {key: "K" for key in after}
    assert R.label_changes(before, renamed) == {("J", "K"): 5}
    with pytest.raises(R.RelabelError, match="same leaves"):
        R.label_changes(before, {})
