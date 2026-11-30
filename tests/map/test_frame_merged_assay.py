"""Frame and legend rules for a merged chart's assay field: the spellings of its source tables
joined with '+' ("LONG ASSAY+SHORT"), each part a spelling of the chart's one assay."""

from __future__ import annotations

import datetime as dt

import pytest

from af.map.config import Defaults, FrameConfig, LegendConfig, MapsConfig, WindowConfig

SUB = "A(H9N9)"


def _config(frames: tuple[FrameConfig, ...], legends: tuple[LegendConfig, ...] = ()) -> MapsConfig:
    defaults = Defaults(dt.date(2020, 1, 1), (WindowConfig("all", None),))
    return MapsConfig(defaults=defaults, frames=frames, maps=(), legends=legends)


def _legend(assay: str | None, size: float) -> LegendConfig:
    return LegendConfig(
        SUB, text_size=size, row_pitch=20.0, text_left=30.0, padding=9.0, assay=assay
    )


def test_a_merged_assay_takes_the_rule_its_parts_share() -> None:
    config = _config((FrameConfig(SUB, 19.0, "SHORT"), FrameConfig(SUB, 15.0)))
    assert config.frame_size(SUB, "LONG ASSAY+SHORT") == 19.0  # one part named: its rule
    assert config.frame_size(SUB, "OTHER") == 15.0  # no part named: the subtype rule


def test_a_rule_for_the_whole_field_wins_over_its_parts() -> None:
    frames = (FrameConfig(SUB, 19.0, "SHORT"), FrameConfig(SUB, 21.0, "LONG ASSAY+SHORT"))
    assert _config(frames).frame_size(SUB, "LONG ASSAY+SHORT") == 21.0


def test_parts_with_different_rules_are_an_error() -> None:
    frames = (FrameConfig(SUB, 19.0, "SHORT"), FrameConfig(SUB, 18.0, "LONG ASSAY"))
    with pytest.raises(ValueError, match="parts have different rules"):
        _config(frames).frame_size(SUB, "LONG ASSAY+SHORT")
    agree = (FrameConfig(SUB, 19.0, "SHORT"), FrameConfig(SUB, 19.0, "LONG ASSAY"))
    assert _config(agree).frame_size(SUB, "LONG ASSAY+SHORT") == 19.0


def test_a_merged_assay_with_no_rule_at_all_is_still_refused() -> None:
    with pytest.raises(ValueError, match="no frame size configured"):
        _config((FrameConfig(SUB, 19.0, "SHORT"),)).frame_size(SUB, "LONG ASSAY+OTHER")


def test_legend_rules_resolve_a_merged_assay_the_same_way() -> None:
    config = _config((FrameConfig(SUB, 15.0),), (_legend("SHORT", 20.0), _legend(None, 12.0)))
    legend = config.legend(SUB, "LONG ASSAY+SHORT")
    assert legend is not None and legend.text_size == 20.0
    other = config.legend(SUB, "OTHER")
    assert other is not None and other.text_size == 12.0
    clash = _config((FrameConfig(SUB, 15.0),), (_legend("SHORT", 20.0), _legend("LONG ASSAY", 9.0)))
    with pytest.raises(ValueError, match="parts have different rules"):
        clash.legend(SUB, "LONG ASSAY+SHORT")
