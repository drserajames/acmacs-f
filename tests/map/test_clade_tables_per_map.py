"""A map's own clade_tables (00-v34, 5 Dec 2026): opt-in, a snapshot, store-coloured maps only."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from af.clades.snapshot import CladeTablesSource
from af.map.colouring import StoreColours
from af.map.config import (
    ColouringConfig,
    Defaults,
    FrameConfig,
    MapConfig,
    MapsConfig,
    WindowConfig,
)
from af.serology.outputs import read_clade_tables
from tests.clades.synthetic import load_synthetic
from tests.clades.test_clade_set_for import clones, published
from tests.clades.test_importer import MODULE, acmacs_data


def test_a_map_reads_its_own_snapshot_and_shares_the_join(tmp_path: Path) -> None:
    directory = clones(tmp_path)
    store, _ = published(tmp_path, load_synthetic(directory))
    first = acmacs_data(tmp_path)
    second = acmacs_data(tmp_path, MODULE.replace("#112233", "#aabbcc"))
    # Built without its constructor: only the parts with_clade_tables touches.
    colours = object.__new__(StoreColours)
    colours._store, colours._clones, colours._clade_refs = store, directory, {}
    colours._rows = ("h3",)
    colours._user = read_clade_tables(store, directory, first, colours._rows, {})
    colours._colourings, colours._sets = {}, {}
    colours._strains = {}

    other = colours.with_clade_tables(second)
    assert colours._user.source == first.label and other._user.source == second.label
    assert other._strains is colours._strains  # the join is shared, not read again
    assert colours._colouring("h3", "clades-v1").scheme.entries[0].colour == "#112233"
    assert other._colouring("h3", "clades-v1").scheme.entries[0].colour == "#aabbcc"
    assert other._colouring("h3", "clades-v1").source == second.label


def _maps(tmp_path: Path, own: CladeTablesSource, colouring: str | None = None) -> MapsConfig:
    return MapsConfig(
        defaults=Defaults(dt.date(2025, 9, 1), (WindowConfig("all", None),)),
        frames=(FrameConfig("B", 15.0, "HI"),),
        maps=(
            MapConfig("example-lab", "test", chain="lab/example/main", clade_tables=own),
            MapConfig("other-lab", "test", chain="lab/other/main", colouring=colouring),
        ),
        colouring=ColouringConfig(
            "store" if colouring is None else "stand-in",
            CladeTablesSource(snapshot=tmp_path / "round"),
            nomenclature=tmp_path / "clones",
        ),
        af_data=tmp_path / "af-data",
    )


def test_only_store_coloured_maps_take_their_own_tables(tmp_path: Path) -> None:
    own = CladeTablesSource(snapshot=tmp_path / "older")
    assert _maps(tmp_path, own).maps[0].clade_tables == own
    with pytest.raises(ValueError, match="not coloured from the store: example-lab"):
        _maps(tmp_path, own, colouring="store")


def test_a_maps_own_tables_name_a_snapshot(tmp_path: Path) -> None:
    live = CladeTablesSource(live=tmp_path / "acmacs-data", into=tmp_path / "into")
    with pytest.raises(ValueError, match="names a snapshot"):
        MapConfig("example-lab", "test", chain="lab/example/main", clade_tables=live)
