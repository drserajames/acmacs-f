"""The non-ferret policy as :func:`af.map.build.build_map` composes it (Sarah, Q463).

``build_map`` itself has no test harness in this repository (it wants the optimiser, a chart, an
output tree and the vaccine tables), so what is checked here is the exact expression the call site
uses -- ``non_ferret(chart, markers).enforce(config.non_ferret_policy(cfg), ...)`` -- against a
round config read from a file. That catches a mis-wired policy lookup, which is the way this change
could be wrong; it does not prove a map is written or not written.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from af.chart.model import Chart, Serum, Titres, empty_table
from af.chart.sera import REFUSE, REPORT, Marker, SeraPolicyError, non_ferret
from af.map.roundconfig import load_maps_config

from .test_roundconfig import GOOD
from .test_roundconfig import write as write_config

MARKERS = [Marker("name", "TESTPOOL", "pooled", "synthetic", "test")]

SECOND_MAP = """
[[maps]]
folder = "other-lab"
clade_scheme = "clades-v2"
layout_stand_in = "charts/example.ace"
"""


def chart_with(*sera: Serum) -> Chart:
    return Chart({}, [], list(sera), Titres(empty_table(0, len(sera))))


FERRET = Serum("TEST-1", serum_id="F1", species="FERRET")
MOUSE = Serum("TEST-2", serum_id="M1", species="MOUSE")


def enforce_as_build_does(config_text: str, tmp_path: Path, chart: Chart, which: int = 0) -> None:
    config, _ = load_maps_config(write_config(tmp_path, config_text))
    cfg = config.maps[which]
    non_ferret(chart, MARKERS).enforce(config.non_ferret_policy(cfg), f"map {cfg.folder!r}")


def test_a_round_that_refuses_stops_a_map_with_a_non_ferret_serum(tmp_path: Path) -> None:
    text = f'non_ferret_sera = "{REFUSE}"\n' + GOOD
    with pytest.raises(SeraPolicyError, match="TEST-2 M1"):
        enforce_as_build_does(text, tmp_path, chart_with(FERRET, MOUSE))
    enforce_as_build_does(text, tmp_path, chart_with(FERRET))  # clean: builds


def test_the_default_round_builds_the_same_map_it_always_did(tmp_path: Path) -> None:
    """Every round built before Q463 reported and built. A config that says nothing must keep
    doing that, or this change would alter published figures."""
    enforce_as_build_does(GOOD, tmp_path, chart_with(FERRET, MOUSE))


def test_one_pinned_map_may_keep_ad_s_sera_while_the_round_refuses(tmp_path: Path) -> None:
    """Track V draws charts pinned to reproduce an AD map, and AD drew those sera: refusing there
    would move the map off the chart it is pinned to."""
    text = (f'non_ferret_sera = "{REFUSE}"\n' + GOOD + SECOND_MAP).replace(
        'folder = "', f'non_ferret_sera = "{REPORT}"\nfolder = "', 1
    )
    config, _ = load_maps_config(write_config(tmp_path, text))
    assert [m.folder for m in config.maps] == ["example-lab", "other-lab"]  # two, so [1:] is real
    enforce_as_build_does(text, tmp_path, chart_with(FERRET, MOUSE), which=0)
    with pytest.raises(SeraPolicyError):
        enforce_as_build_does(text, tmp_path, chart_with(FERRET, MOUSE), which=1)
