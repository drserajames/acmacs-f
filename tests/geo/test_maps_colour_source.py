"""Geo colours from the place the round's maps take theirs (--maps-config)."""

from __future__ import annotations

from pathlib import Path

import pytest

from af.geo.build import main, maps_colour_source
from tests.map.test_roundconfig import GOOD, STORE_COLOURING, write

SCHEMES = {"h3": "clades-v2"}  # GOOD's one map draws clades-v2
STORE = GOOD.replace(
    'layout_stand_in = "charts/example.ace"',
    'layout_stand_in = "charts/example.ace"\ncolouring = "store"',
)


def test_takes_the_maps_clade_tables_nomenclature_and_pin(tmp_path: Path) -> None:
    text = STORE + STORE_COLOURING + 'sequence_pin = "pins/pin.toml"\n'
    path = write(tmp_path, text)
    source = maps_colour_source(path, SCHEMES, tmp_path / "shared/acmacs-f-data")
    assert source.clade_tables.snapshot == (tmp_path / "shared/clade-tables/0123456789ab").resolve()
    assert source.clones == (tmp_path / "shared/nomenclature").resolve()
    assert source.sequence_pin == (tmp_path / "pins/pin.toml").resolve()
    assert source.config == path


def test_takes_the_maps_keep_dead_rows(tmp_path: Path) -> None:
    af_data = tmp_path / "shared/acmacs-f-data"
    plain = maps_colour_source(write(tmp_path, STORE + STORE_COLOURING), SCHEMES, af_data)
    assert plain.keep_dead_rows is False
    kept = write(tmp_path, STORE + STORE_COLOURING + "keep_dead_rows = true\n")
    assert maps_colour_source(kept, SCHEMES, af_data).keep_dead_rows is True


def test_takes_the_maps_paint_clade(tmp_path: Path) -> None:
    """Q455: geo paints a virus as the round's maps do, from the one [colouring] setting."""
    af_data = tmp_path / "shared/acmacs-f-data"
    plain = write(tmp_path, STORE + STORE_COLOURING)
    assert maps_colour_source(plain, SCHEMES, af_data).paint_clade == "evidence"
    placed = write(tmp_path, STORE + STORE_COLOURING + 'paint_clade = "placement"\n')
    assert maps_colour_source(placed, SCHEMES, af_data).paint_clade == "placement"


def test_the_same_clones_may_be_given_again(tmp_path: Path) -> None:
    path = write(tmp_path, STORE + STORE_COLOURING)
    af_data = tmp_path / "shared/acmacs-f-data"
    assert maps_colour_source(path, SCHEMES, af_data, tmp_path / "shared/nomenclature").clones
    with pytest.raises(ValueError, match="not the maps' \\[colouring\\] nomenclature"):
        maps_colour_source(path, SCHEMES, af_data, tmp_path / "elsewhere")


def test_refuses_a_round_whose_maps_are_all_stand_in(tmp_path: Path) -> None:
    path = write(tmp_path, GOOD + STORE_COLOURING.replace('"store"', '"stand-in"'))
    with pytest.raises(ValueError, match="no map is coloured from the store"):
        maps_colour_source(path, SCHEMES, tmp_path / "shared/acmacs-f-data")


def test_refuses_schemes_the_maps_do_not_draw(tmp_path: Path) -> None:
    path = write(tmp_path, STORE + STORE_COLOURING)
    with pytest.raises(ValueError, match="not the store-coloured maps'"):
        maps_colour_source(path, {"h3": "clades-v10"}, tmp_path / "shared/acmacs-f-data")


def test_refuses_another_af_data(tmp_path: Path) -> None:
    path = write(tmp_path, STORE + STORE_COLOURING)
    with pytest.raises(ValueError, match="is not the maps' af_data"):
        maps_colour_source(path, SCHEMES, tmp_path / "other-data")


def test_refuses_a_map_with_its_own_clade_tables(tmp_path: Path) -> None:
    own = STORE.replace(
        'colouring = "store"',
        'colouring = "store"\nclade_tables = { snapshot = "shared/clade-tables/ba9876543210" }',
    )
    path = write(tmp_path, own + STORE_COLOURING)
    with pytest.raises(ValueError, match="set their own clade_tables"):
        maps_colour_source(path, SCHEMES, tmp_path / "shared/acmacs-f-data")


def test_the_command_line_takes_no_second_pin_or_tables(tmp_path: Path) -> None:
    path = write(tmp_path, STORE + STORE_COLOURING)
    common = [
        "--store", str(tmp_path / "store"), "--af-data", str(tmp_path / "shared/acmacs-f-data"),
        "--coastline", "c.shp", "--first", "2026-01", "--last", "2026-02",
        "--figures", "f", "--work", "w", "--scheme", "h3=clades-v2", "--figure-config", "x.toml",
    ]  # fmt: skip
    with pytest.raises(SystemExit):
        main([*common, "--maps-config", str(path), "--sequence-pin", "p.toml"])
    with pytest.raises(SystemExit):
        main([*common, "--maps-config", str(path), "--clade-tables", "t"])
    with pytest.raises(SystemExit):  # without --maps-config, --clones is still required
        main([*common, "--clade-tables", "t"])


def test_takes_the_maps_versions(tmp_path: Path) -> None:
    """A past round's pinned sequences and clades colour its geo pages as they colour its maps."""
    af_data = tmp_path / "shared/acmacs-f-data"
    text = STORE + STORE_COLOURING + '[colouring.versions]\n"clades/h1" = "0123456789abcdef"\n'
    source = maps_colour_source(write(tmp_path, text), SCHEMES, af_data)
    assert source.versions == (("clades/h1", "0123456789abcdef"),)
