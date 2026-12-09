"""Reading a newer Nextclade dataset's calls at an older nomenclature pin (Q523 (a), Q568).

A validation round keeps its own nomenclature pin, but the sequence version its tree was
built from stored calls made by a later dataset, which can name clades designated after the
pin. The pinned nomenclature would have called those viruses by the clade they were
designated out of, so the fallback reads each such call as its nearest ancestor the pin
defines, found on the dataset's own tree, and counts every one.

Synthetic nomenclature only (``synthetic.build_clone``): P -> P.1 -> P.1.1, sister P.2, Q an
older name aliasing P.1. Names the pin does not define are invented too: P.1.1.4, P.1.1.4.2,
R (an alias letter under P.2), Z.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from af.clades.fallback import (
    FallbackError,
    ancestors_at_pin,
    assign_from_rows,
    assign_from_store,
    check_dataset_agrees,
    dataset_parents,
)
from af.clades.from_tree import publish_clades
from af.clades.store import CladeStoreError, read_report
from af.store import Provenance, Store, StoreRef

from .test_fallback_store import AGREEMENT, TREE_LEAVES, read_rows
from .test_from_tree import (
    CONFLICTS,
    STARTED,
    SUBTYPE,
    clade_set,
    nomenclature_input,
    sequence_version,
    tree_version,
)

#: A node is (label or None, children...). The dataset tree a newer release would ship:
#: P.1.1.4 and P.1.1.4.2 designated under P.1.1, R under P.2, all after the pin.
NEWER = (
    "P",
    ("P.1", ("P.1.1", ("P.1.1.4", (None, ("P.1.1.4.2",))))),
    ("P.2", ("R",)),
)


def node(spec: tuple[Any, ...]) -> dict[str, Any]:
    label, *children = spec
    attributes = {} if label is None else {"subclade": {"value": label}}
    return {"node_attrs": attributes, "children": [node(child) for child in children]}


def write_dataset(directory: Path, spec: tuple[Any, ...]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "tree.json").write_text(json.dumps({"tree": node(spec)}))
    return directory


def raw_dataset(store: Store, name: str, spec: tuple[Any, ...]) -> StoreRef:
    with store.build("raw", f"nextclade/test/{name}") as builder:
        write_dataset(builder.path / "dataset", spec)
        return builder.publish(Provenance("test", (), {}, STARTED, STARTED))


def test_parents_come_from_the_tree_not_the_name(tmp_path: Path) -> None:
    """R has no parent in its name; on the tree it sits under P.2. An unlabelled node
    passes its label through, so P.1.1.4.2 still sits under P.1.1.4."""
    parents = dataset_parents(write_dataset(tmp_path / "d", NEWER))
    assert parents["R"] == {"P.2"}
    assert parents["P.1.1.4.2"] == {"P.1.1.4"}
    assert parents["P"] == set()


def test_each_newer_clade_collapses_to_its_nearest_pinned_ancestor(tmp_path: Path) -> None:
    mapping = ancestors_at_pin(write_dataset(tmp_path / "d", NEWER), clade_set(tmp_path))
    assert mapping == {"P.1.1.4": "P.1.1", "P.1.1.4.2": "P.1.1", "R": "P.2"}


def test_a_clade_with_no_pinned_ancestor_is_fatal(tmp_path: Path) -> None:
    """Design rule 1: a nomenclature that resolves nothing for a call is an error, never a
    silent blank."""
    orphan = (None, ("P", ("P.1",)), ("Z",))
    with pytest.raises(FallbackError, match="Z, .* has no ancestor"):
        ancestors_at_pin(write_dataset(tmp_path / "d", orphan), clade_set(tmp_path))


def test_a_clade_under_two_pinned_ancestors_is_fatal(tmp_path: Path) -> None:
    split = ("P", ("P.1", ("R",)), ("P.2", ("R",)))
    with pytest.raises(FallbackError, match=r"several clades .*\['P.1', 'P.2'\]"):
        ancestors_at_pin(write_dataset(tmp_path / "d", split), clade_set(tmp_path))


def test_the_check_still_refuses_a_newer_dataset_unless_asked_to_collapse(
    tmp_path: Path,
) -> None:
    dataset = write_dataset(tmp_path / "d", NEWER)
    clades = clade_set(tmp_path)
    with pytest.raises(FallbackError, match="out of step"):
        check_dataset_agrees(dataset, clades)
    assert {"P", "P.1", "P.1.1", "P.2"} <= check_dataset_agrees(dataset, clades, collapse=True)


def test_collapsed_calls_are_counted(tmp_path: Path) -> None:
    clades = clade_set(tmp_path)
    mapping = ancestors_at_pin(write_dataset(tmp_path / "d", NEWER), clades)
    rows = [
        {"seqName": "v1", "subclade": "P.1.1.4", "qc.overallStatus": "good"},
        {"seqName": "v2", "subclade": "P.1.1.4.2", "qc.overallStatus": "good"},
        {"seqName": "v3", "subclade": "P.1.1.4", "qc.overallStatus": "good"},
        {"seqName": "v4", "subclade": "P.2", "qc.overallStatus": "good"},
    ]
    assignments, counts = assign_from_rows(rows, clades, collapse=mapping)
    assert {name: a.clade for name, a in assignments.items()} == {
        "v1": "P.1.1",
        "v2": "P.1.1",
        "v3": "P.1.1",
        "v4": "P.2",
    }
    assert counts.to_json()["collapsed"] == [["P.1.1.4", "P.1.1", 2], ["P.1.1.4.2", "P.1.1", 1]]


def test_without_collapse_the_report_is_unchanged(tmp_path: Path) -> None:
    rows = [{"seqName": "v1", "subclade": "P.1", "qc.overallStatus": "good"}]
    clades = clade_set(tmp_path)
    _, counts = assign_from_rows(rows, clades)
    assert "collapsed" not in counts.to_json()
    _, counts = assign_from_rows(rows, clades, collapse={})
    assert counts.to_json()["collapsed"] == []


def test_collapse_asked_for_on_an_agreeing_dataset_is_an_error(tmp_path: Path) -> None:
    """Switched on where it changes nothing, it would hide that the round needed no
    collapse; a rule that matches nothing is an error (design rule 1)."""
    store = Store.create(tmp_path / "store")
    agreeing = raw_dataset(store, "agrees", ("P", ("P.1",), ("P.2",)))
    sequences = sequence_version(store, [("EPI_ISL_1", "EPI1", "P.1", "good")], agreeing)
    with pytest.raises(FallbackError, match="nothing to collapse"):
        assign_from_store(store, sequences, clade_set(tmp_path), collapse_to_pin=True)


def test_publish_collapses_off_tree_calls_and_reports_them(tmp_path: Path) -> None:
    clades = clade_set(tmp_path)
    store = Store.create(tmp_path / "store")
    dataset = raw_dataset(store, "newer", NEWER)
    rows: list[tuple[str, str, str | None, str | None]] = [
        (*TREE_LEAVES[0], "P", "good"),
        (*TREE_LEAVES[1], "P", "good"),
        (*TREE_LEAVES[2], "P.1", "good"),
        (*TREE_LEAVES[3], "P", "good"),
        (*TREE_LEAVES[4], "unassigned", "good"),
        ("EPI_ISL_900020", "EPI900020", "P.1.1.4", "good"),
        ("EPI_ISL_900021", "EPI900021", "R", "good"),
    ]
    sequences = sequence_version(store, rows, dataset)
    tree = tree_version(store, clades.version, sequences=sequences)
    common: dict[str, Any] = {
        "tree": tree,
        "sequences": sequences,
        "nomenclature": [nomenclature_input(tmp_path)],
        "started": STARTED,
        "agreement": AGREEMENT,
        "conflicts": CONFLICTS,
    }
    with pytest.raises(FallbackError, match="out of step"):
        publish_clades(store, SUBTYPE, clades, **common)
    ref = publish_clades(store, SUBTYPE, clades, collapse_to_pin=True, **common)
    table = read_rows(store, ref)
    assert table[("EPI_ISL_900020", "EPI900020")] == ("P.1.1", "fallback")
    assert table[("EPI_ISL_900021", "EPI900021")] == ("P.2", "fallback")
    assert read_report(store, ref)["fallback"]["collapsed"] == [
        ["P.1.1.4", "P.1.1", 1],
        ["R", "P.2", 1],
    ]


def test_collapse_without_a_fallback_is_refused(tmp_path: Path) -> None:
    clades = clade_set(tmp_path)
    store = Store.create(tmp_path / "store")
    with pytest.raises(CladeStoreError, match="no fallback"):
        publish_clades(
            store,
            SUBTYPE,
            clades,
            tree=tree_version(store, clades.version),
            sequences=None,
            nomenclature=[nomenclature_input(tmp_path)],
            started=STARTED,
            conflicts=CONFLICTS,
            collapse_to_pin=True,
        )
