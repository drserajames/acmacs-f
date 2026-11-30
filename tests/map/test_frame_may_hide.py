"""A moved frame that may hide named recent antigens (frame_shift may_hide): a round reproduced
as it was drawn, whose own frame hid them (Q394 b). Exact both ways; unset keeps today's refusal."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from af.chart.model import Antigen, Chart, Projection, Titres, empty_table
from af.map.build import BuildError, check_may_hide, may_hide_ids
from af.map.config import FrameShiftConfig, MapConfig
from af.map.roundconfig import ConfigError, load_maps_config
from af.map.style import Window
from af.map.viewport import FrameError

from .test_roundconfig import GOOD, write

pytest.importorskip("matplotlib")

from af.map.finish import finish_map, shared_frame  # noqa: E402

from .test_finish import SCHEME, SINCE, synthetic_points  # noqa: E402

CREATED = dt.datetime(2026, 9, 25, 12, 0, tzinfo=dt.UTC)
PROV = {"inputs": {"chain": {"name": "synthetic", "sha256": "0" * 64}}}


def _page(tmp_path: Path, frame: Any, may_hide: frozenset[str] = frozenset()) -> Any:
    return finish_map(
        synthetic_points(), chart="synthetic", scheme=SCHEME, window=Window("12m", SINCE),
        title="Synthetic", frame_size=14.0, must_show_since=SINCE, vaccine_labels={},
        out_pdf=tmp_path / "figure.pdf", created=CREATED, provenance=PROV, frame=frame,
        may_hide=may_hide,
    )  # fmt: skip


def _moved_frame() -> Any:
    """The map's own frame moved far enough that some recent antigens fall off its edge."""
    windows = [(Window("12m", SINCE), "Synthetic")]
    frame = shared_frame(synthetic_points(), scheme=SCHEME, windows=windows, frame_size=14.0,
                         must_show_since=SINCE, vaccine_labels={})  # fmt: skip
    return dataclasses.replace(frame, x=frame.x + 5.0)


def _hidden(tmp_path: Path, frame: Any) -> frozenset[str]:
    """What the moved frame hides, read from the refusal's own count by widening may_hide."""
    everything = frozenset(p.id for p in synthetic_points())
    return frozenset(_page(tmp_path, frame, everything).may_hidden)


def test_unset_may_hide_keeps_the_refusal_and_now_names_the_map_and_count(tmp_path: Path) -> None:
    frame = _moved_frame()
    hidden = _hidden(tmp_path, frame)
    assert hidden  # the moved frame does hide recent antigens
    with pytest.raises(FrameError, match=rf"synthetic: the given frame hides {len(hidden)} point"):
        _page(tmp_path, frame)


def test_the_exact_list_draws_and_is_recorded(tmp_path: Path) -> None:
    frame = _moved_frame()
    hidden = _hidden(tmp_path, frame)
    result = _page(tmp_path, frame, hidden)
    assert set(result.may_hidden) == hidden
    record = json.loads(result.i7.read_text())["provenance"]["decisions"]["frame_shift"]
    assert record["hidden_on_page_count"] == len(hidden)
    assert {h["id"] for h in record["hidden_on_page"]} == hidden


def test_a_hidden_antigen_left_off_the_list_is_still_refused(tmp_path: Path) -> None:
    frame = _moved_frame()
    hidden = sorted(_hidden(tmp_path, frame))
    with pytest.raises(FrameError, match="1 point.* not listed in may_hide"):
        _page(tmp_path, frame, frozenset(hidden[1:]))


def _chart(n: int) -> Chart:
    return Chart(
        info={},
        antigens=[Antigen(f"A(H9N9)/EXAMPLETOWN/{i}/2025", passage="MDCK1") for i in range(n)],
        sera=[], titres=Titres(empty_table(n, 0), []), projections=[Projection(np.zeros((n, 2)))],
    )  # fmt: skip


def _cfg(*may_hide: str) -> MapConfig:
    shift = FrameShiftConfig("f", "r", dt.date(2026, 1, 1), 1.0, 0.0, tuple(may_hide))
    return MapConfig("example-lab", "clades", layout_stand_in=Path("x.ace"), frame_shift=shift)


def test_listed_designations_resolve_to_point_ids_and_unknown_ones_are_refused() -> None:
    chart = _chart(3)
    assert may_hide_ids(chart, _cfg("A(H9N9)/EXAMPLETOWN/1/2025 MDCK1")) == {"ag1"}
    with pytest.raises(BuildError, match="match no antigen"):
        may_hide_ids(chart, _cfg("A(H9N9)/EXAMPLETOWN/99/2025 MDCK1"))


def test_a_listed_antigen_the_frame_never_hides_is_an_error() -> None:
    chart = _chart(3)
    check_may_hide(chart, "example-lab", frozenset({"ag1"}), {"ag1"})
    with pytest.raises(BuildError, match="hides on no page.*EXAMPLETOWN/2/2025"):
        check_may_hide(chart, "example-lab", frozenset({"ag1", "ag2"}), {"ag1"})


SHIFT = """
  [maps.frame_shift]
  name = "recorded frame"
  reason = "as the round drew it"
  decided = 2026-02-23
  dx = 1.0
  dy = 0.5
"""


def test_may_hide_is_read_from_the_round_config(tmp_path: Path) -> None:
    anchor = 'layout_stand_in = "charts/example.ace"\n'

    def load(extra: str) -> Any:
        return load_maps_config(write(tmp_path, GOOD.replace(anchor, anchor + SHIFT + extra, 1)))

    config, _ = load('  may_hide = ["ONE", "TWO"]\n')
    assert config.maps[0].frame_shift is not None
    assert config.maps[0].frame_shift.may_hide == ("ONE", "TWO")
    assert load("")[0].maps[0].frame_shift.may_hide == ()  # unset: today's refusal
    with pytest.raises(ConfigError, match="listed twice"):
        load('  may_hide = ["ONE", "ONE"]\n')
    with pytest.raises(ConfigError, match="a list of designations"):
        load('  may_hide = "ONE"\n')
