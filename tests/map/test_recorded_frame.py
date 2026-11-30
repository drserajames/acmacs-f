"""A map's frame given as recorded ([maps.frame]): no search; the size from the subtype's rule;
may_hide as for frame_shift (Q394 b). Unset: the search, unchanged. Invented names only."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from af.chart.model import Antigen, Chart, Projection, Titres, empty_table
from af.map.build import given_frame, may_hide_ids
from af.map.config import FrameShiftConfig, MapConfig, RecordedFrameConfig
from af.map.roundconfig import ConfigError, load_maps_config
from af.map.style import Window
from af.map.viewport import Frame

from .test_roundconfig import GOOD, write

pytest.importorskip("matplotlib")

from af.map.finish import finish_map, shared_frame  # noqa: E402

from .test_finish import SCHEME, SINCE, synthetic_points  # noqa: E402

DAY = dt.date(2026, 2, 23)
ANCHOR = 'layout_stand_in = "charts/example.ace"\n'
FRAME = (
    '  [maps.frame]\n  name = "recorded"\n  reason = "as the round drew it"\n'
    "  decided = 2026-02-23\n"
)


def _load(tmp_path: Path, extra: str) -> Any:
    return load_maps_config(write(tmp_path, GOOD.replace(ANCHOR, ANCHOR + extra, 1)))


def test_a_given_frame_is_read_with_its_may_hide(tmp_path: Path) -> None:
    config, _ = _load(tmp_path, FRAME + '  x = -8.5\n  y = 7.25\n  may_hide = ["ONE"]\n')
    given = config.maps[0].frame
    assert given == RecordedFrameConfig(
        "recorded", "as the round drew it", DAY, -8.5, 7.25, ("ONE",)
    )
    assert _load(tmp_path, "")[0].maps[0].frame is None  # unset: the search, as today


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (FRAME + "  x = 1.0\n", "missing y"),
        (FRAME + '  x = 1.0\n  y = 2.0\n  size = 15\n', "unknown key"),
        (FRAME + '  x = 1.0\n  y = 2.0\n  may_hide = ["A", "A"]\n', "listed twice"),
        (FRAME + '  x = 1.0\n  y = 2.0\n\n  [maps.frame_shift]\n  name = "n"\n  reason = "r"\n'
         "  decided = 2026-02-23\n  dx = 1.0\n  dy = 0.0\n", "give one"),
    ],
)  # fmt: skip
def test_a_bad_given_frame_is_refused(tmp_path: Path, extra: str, message: str) -> None:
    with pytest.raises((ConfigError, ValueError), match=message):
        _load(tmp_path, extra)


def test_the_given_frame_takes_the_subtype_size_and_is_recorded() -> None:
    given = RecordedFrameConfig("recorded", "r", DAY, -8.5, 7.25, ("X",))
    frame, record = given_frame(given, 15.0)
    assert frame == Frame(-8.5, 7.25, 15.0)
    assert record == {"name": "recorded", "reason": "r", "decided": "2026-02-23",
                      "given": [-8.5, 7.25, 15.0], "may_hide": ["X"]}  # fmt: skip


def _chart(n: int) -> Chart:
    return Chart(
        info={},
        antigens=[Antigen(f"A(H9N9)/EXAMPLETOWN/{i}/2025", passage="MDCK1") for i in range(n)],
        sera=[], titres=Titres(empty_table(n, 0), []), projections=[Projection(np.zeros((n, 2)))],
    )  # fmt: skip


def test_may_hide_is_read_from_a_given_frame_or_a_frame_shift_and_is_empty_without() -> None:
    chart = _chart(3)
    given = RecordedFrameConfig("f", "r", DAY, 0.0, 0.0, ("A(H9N9)/EXAMPLETOWN/2/2025 MDCK1",))
    cfg = MapConfig("example-lab", "clades", layout_stand_in=Path("x.ace"), frame=given)
    assert may_hide_ids(chart, cfg) == {"ag2"}
    shift = FrameShiftConfig("f", "r", DAY, 1.0, 0.0, ("A(H9N9)/EXAMPLETOWN/0/2025 MDCK1",))
    moved = MapConfig("example-lab", "clades", layout_stand_in=Path("x.ace"), frame_shift=shift)
    assert may_hide_ids(chart, moved) == {"ag0"}
    plain = MapConfig("example-lab", "clades", layout_stand_in=Path("x.ace"))
    assert may_hide_ids(chart, plain) == frozenset()


def test_a_frame_the_search_cannot_offer_is_drawn_as_given_with_what_it_hides_recorded(
    tmp_path: Path,
) -> None:
    """The point of a given frame: far off the search's choice, it is drawn as given, and the
    recent antigens it hides are exactly the listed ones, counted in the I7 under "frame"."""
    windows = [(Window("12m", SINCE), "Synthetic")]
    searched = shared_frame(synthetic_points(), scheme=SCHEME, windows=windows, frame_size=14.0,
                            must_show_since=SINCE, vaccine_labels={})  # fmt: skip
    frame = dataclasses.replace(searched, x=searched.x + 5.0)
    common: dict[str, Any] = dict(
        chart="synthetic", scheme=SCHEME, window=Window("12m", SINCE), title="Synthetic",
        frame_size=14.0, must_show_since=SINCE, vaccine_labels={},
        created=dt.datetime(2026, 9, 25, 12, 0, tzinfo=dt.UTC), frame=frame,
    )  # fmt: skip
    prov = {"inputs": {"chain": {"name": "synthetic", "sha256": "0" * 64}},
            "decisions": {"frame": {"name": "recorded"}}}  # fmt: skip
    everything = frozenset(p.id for p in synthetic_points())
    hidden = frozenset(finish_map(synthetic_points(), out_pdf=tmp_path / "a.pdf", provenance=prov,
                                  may_hide=everything, **common).may_hidden)  # fmt: skip
    assert hidden
    result = finish_map(synthetic_points(), out_pdf=tmp_path / "b.pdf", provenance=prov,
                        may_hide=hidden, **common)  # fmt: skip
    record = json.loads(result.i7.read_text())["provenance"]["decisions"]
    assert record["frame"]["hidden_on_page_count"] == len(hidden)
    assert "frame_shift" not in record
    assert json.loads(result.i7.read_text())["map"]["viewport"][:2] == [frame.x, frame.y]
