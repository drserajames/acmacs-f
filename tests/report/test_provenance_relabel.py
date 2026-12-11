"""A relabelled tree's source is its lineage, not a second version (Q527; 05's spec, 8 Dec 2026).

af.tree.relabel publishes a relabel into its source's own dataset and cites the source among its
inputs. The report must not count that as two versions of one tree, but must still walk the
source (the real tree build), check it, and refuse every other way two versions meet.
"""

from __future__ import annotations

import datetime as dt
import json
import stat
from pathlib import Path
from typing import Any

import pytest

from af.report import build, provenance
from af.report.config import load
from af.report.provenance import ProvenanceError
from af.store import Provenance, Store, StoreRef
from af.tree.relabel import STEP as RELABEL_STEP

from .rounds import cited_pins
from .test_build import T0, _publish, _real_figure, _setup

STARTED = dt.datetime(2026, 9, 1, tzinfo=dt.UTC)
LATER = T0 + dt.timedelta(hours=1)
MAPS = ("map/m1/all", "map/m2/all")


def _relabel(
    store: Store, dataset: str, source: StoreRef, inputs: tuple[StoreRef, ...],
    record: dict[str, Any] | None = None, step: str = RELABEL_STEP, text: str = "",
) -> StoreRef:  # fmt: skip
    """A relabel of ``source`` published into ``dataset``, as af.tree.relabel records it
    (``text`` tells apart two relabels of one source: versions are content addressed)."""
    parameters = record if record is not None else {"relabelled_from": source.to_json()}
    with store.build("trees", dataset) as version:
        (version.path / "data.txt").write_text(f"relabel of {source.version}{text}")
        return version.publish(Provenance(step, inputs, parameters, STARTED, STARTED))


def _check(cfg: Path, root: Path, store: Store, tmp: Path, deep: bool = False) -> Any:
    try:
        pins = cited_pins(cfg, root)
    except ValueError:  # two versions cited: the one-version refusal under test comes first
        pins = {}
    return build.check_provenance(
        load(cfg), build.resolve_all(load(cfg), root), store.root, tmp / "m.json", deep=deep,
        round_pins=pins,
    )  # fmt: skip


def _report_on(root: Path, tree: StoreRef, maps: dict[str, list[StoreRef]]) -> None:
    _real_figure(root, "tree/a/x", [tree], LATER, "v1")
    for slot, refs in maps.items():
        _real_figure(root, slot, refs, LATER, "v1")


def _h1_shape(tmp: Path) -> tuple[Path, Path, Store, StoreRef, StoreRef, StoreRef]:
    """Dataset a/tree: publish P, relabel R of P (CURRENT); a clade set cites R; both maps use
    the clades, the tree slot draws R."""
    cfg, root = _setup(tmp, allow=False)
    store = Store.create(tmp / "store")
    source = _publish(store, "trees", "a/tree", "tree build")
    relabel = _relabel(store, "a/tree", source, (source,))
    clades = _publish(store, "clades", "a", "clade table", (relabel,))
    _report_on(root, relabel, {slot: [clades] for slot in MAPS})
    return cfg, root, store, source, relabel, clades


def test_relabel_step_is_the_tree_pipelines() -> None:
    from af.tree import relabel

    assert provenance.RELABEL_STEP == relabel.STEP


def test_a_relabels_source_is_lineage_not_a_second_version(tmp_path: Path) -> None:
    """(a) the Dec h1 shape: it passed nothing before (two versions of a/tree); now the source
    is listed apart and the report's version is the relabel."""
    cfg, root, store, source, relabel, clades = _h1_shape(tmp_path)
    use = _check(cfg, root, store, tmp_path)
    assert use.relabels == {source: (relabel, ["map/m1/all", "map/m2/all", "tree/a/x"])}
    assert relabel in use.refs and clades in use.refs
    assert source not in use.all_refs() and use.pinned_versions == {}
    assert use.to_json()["relabels"] == {
        str(source): {"into": str(relabel), "slots": ["map/m1/all", "map/m2/all", "tree/a/x"]}
    }
    document = json.loads(
        provenance.write_report_manifest(tmp_path / "m.json", use, "test").read_text()
    )
    assert document["relabelled"] == [
        {
            "store": source.to_json(),
            "into": relabel.to_json(),
            "slots": ["map/m1/all", "map/m2/all", "tree/a/x"],
        }
    ]
    assert source.to_json() not in document["refs"]


def test_a_superseded_relabel_is_nowhere(tmp_path: Path) -> None:
    """(b) R1 of P, then R2 of P superseding R1 (CURRENT): R1 is a parameter, never walked."""
    cfg, root = _setup(tmp_path, allow=False)
    store = Store.create(tmp_path / "store")
    source = _publish(store, "trees", "a/tree", "tree build")
    first = _relabel(store, "a/tree", source, (source,), text=" (first)")
    second = _relabel(
        store, "a/tree", source, (source,),
        {"relabelled_from": source.to_json(), "supersedes": first.to_json()}, text=" (second)",
    )  # fmt: skip
    assert first != second
    clades = _publish(store, "clades", "a", "clade table", (second,))
    _report_on(root, second, {slot: [clades] for slot in MAPS})
    use = _check(cfg, root, store, tmp_path)
    assert set(use.relabels) == {source} and use.relabels[source][0] == second
    document = provenance.write_report_manifest(tmp_path / "m.json", use, "test").read_text()
    assert first.version not in document and first.version not in json.dumps(use.to_json())


def test_two_relabelled_trees_are_both_listed(tmp_path: Path) -> None:
    """(c) the Dec h1 and h3 shapes in one report."""
    cfg, root = _setup(tmp_path, allow=False)
    store = Store.create(tmp_path / "store")
    pairs = []
    for dataset in ("a/tree", "b/tree"):
        source = _publish(store, "trees", dataset, f"{dataset} build")
        pairs.append((source, _relabel(store, dataset, source, (source,))))
    clades_a = _publish(store, "clades", "a", "a clades", (pairs[0][1],))
    clades_b = _publish(store, "clades", "b", "b clades", (pairs[1][1],))
    _report_on(root, pairs[0][1], {"map/m1/all": [clades_a], "map/m2/all": [clades_b]})
    use = _check(cfg, root, store, tmp_path)
    assert use.relabels == {
        pairs[0][0]: (pairs[0][1], ["map/m1/all", "tree/a/x"]),
        pairs[1][0]: (pairs[1][1], ["map/m2/all"]),
    }


def test_a_source_in_another_dataset_is_not_lineage(tmp_path: Path) -> None:
    """(d) the record names a version of ANOTHER dataset, and the tree also cites an older
    version of its own: that older version is an input, refused under the one-version rule."""
    cfg, root = _setup(tmp_path, allow=False)
    store = Store.create(tmp_path / "store")
    older = _publish(store, "trees", "a/tree", "older a/tree")
    elsewhere = _publish(store, "trees", "b/tree", "b/tree build")
    relabel = _relabel(store, "a/tree", elsewhere, (elsewhere, older))
    clades = _publish(store, "clades", "a", "clade table", (relabel,))
    _report_on(root, relabel, {slot: [clades] for slot in MAPS})
    with pytest.raises(ProvenanceError, match=r"rest on different versions(.|\n)*trees/a/tree"):
        _check(cfg, root, store, tmp_path)


def test_an_older_version_cited_by_a_publish_is_still_refused(tmp_path: Path) -> None:
    """(e) no relabel record: a tree publish that cites an older version of its dataset."""
    cfg, root = _setup(tmp_path, allow=False)
    store = Store.create(tmp_path / "store")
    older = _publish(store, "trees", "a/tree", "older")
    newer = _publish(store, "trees", "a/tree", "newer", (older,))
    clades = _publish(store, "clades", "a", "clade table", (newer,))
    _report_on(root, newer, {slot: [clades] for slot in MAPS})
    with pytest.raises(ProvenanceError, match=r"rest on different versions(.|\n)*trees/a/tree"):
        _check(cfg, root, store, tmp_path)


@pytest.mark.parametrize("bad", ["sha", "missing", "twice"])
def test_a_relabel_record_that_does_not_cite_its_source_exactly_is_refused(
    tmp_path: Path, bad: str
) -> None:
    """(f) relabelled_from with another manifest_sha256 than the cited input (or no source,
    or cited twice): malformed, refused, never quietly taken for lineage or for an input."""
    cfg, root = _setup(tmp_path, allow=False)
    store = Store.create(tmp_path / "store")
    source = _publish(store, "trees", "a/tree", "tree build")
    named = source.to_json()
    inputs: tuple[StoreRef, ...] = (source,)
    if bad == "sha":
        other = source.version + (
            "0" * 48 if not source.manifest_sha256.endswith("0" * 48) else "1" * 48
        )
        named = {**named, "manifest_sha256": other}  # a valid ref, another manifest
    elif bad == "twice":
        inputs = (source, source)
    record = {} if bad == "missing" else {"relabelled_from": named}
    relabel = _relabel(store, "a/tree", source, inputs, record)
    clades = _publish(store, "clades", "a", "clade table", (relabel,))
    _report_on(root, relabel, {slot: [clades] for slot in MAPS})
    expected = "names no version" if bad == "missing" else "cites its source exactly once"
    with pytest.raises(ProvenanceError, match=expected):
        _check(cfg, root, store, tmp_path)


def test_a_changed_source_is_caught_by_the_deep_check(tmp_path: Path) -> None:
    """(g) the source must resolve: its files changed after publishing fail the deep check."""
    cfg, root, store, source, _, _ = _h1_shape(tmp_path)
    data = store.resolve(source) / "data.txt"
    data.chmod(stat.S_IRUSR | stat.S_IWUSR)
    data.write_text("changed after publishing")
    with pytest.raises(ProvenanceError, match=source.version):
        _check(cfg, root, store, tmp_path, deep=True)


def test_a_source_a_figure_also_uses_directly_is_still_refused(tmp_path: Path) -> None:
    """(h) the tree slot draws the source itself while the maps rest on the relabel."""
    cfg, root = _setup(tmp_path, allow=False)
    store = Store.create(tmp_path / "store")
    source = _publish(store, "trees", "a/tree", "tree build")
    relabel = _relabel(store, "a/tree", source, (source,))
    clades = _publish(store, "clades", "a", "clade table", (relabel,))
    _report_on(root, source, {slot: [clades] for slot in MAPS})
    with pytest.raises(ProvenanceError, match=r"rest on different versions(.|\n)*trees/a/tree"):
        _check(cfg, root, store, tmp_path)


def test_the_sources_own_inputs_are_still_walked(tmp_path: Path) -> None:
    """(i) the source rests on tables v1 while a map draws tables v2: refused, so the walk goes
    on through the source instead of stopping at it."""
    cfg, root = _setup(tmp_path, allow=False)
    store = Store.create(tmp_path / "store")
    old = _publish(store, "tables", "labx/m", "tables v1")
    source = _publish(store, "trees", "a/tree", "tree build", (old,))
    relabel = _relabel(store, "a/tree", source, (source,))
    new = _publish(store, "tables", "labx/m", "tables v2")
    clades = _publish(store, "clades", "a", "clade table", (relabel,))
    _report_on(root, relabel, {"map/m1/all": [clades], "map/m2/all": [clades, new]})
    with pytest.raises(ProvenanceError, match=r"rest on different versions(.|\n)*tables/labx/m"):
        _check(cfg, root, store, tmp_path)
