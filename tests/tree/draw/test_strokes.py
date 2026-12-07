"""Per-kind stroke widths (Geometry.ts_stroke, dash_stroke, leader_stroke, bracket_head_stroke).

The defaults must draw today's figure byte for byte; each key, when set, moves only its own
strokes. Widths are read back from the PDF with the report compare's own reader.
"""

import hashlib
from dataclasses import replace

import pytest

pytest.importorskip("numpy", reason="numpy not installed: af.tree.draw needs it (pyproject, WS1)")
pytest.importorskip("matplotlib", reason="matplotlib not installed: af.tree.draw needs it")
pytest.importorskip("pdfminer", reason="pdfminer.six not installed: the page reader needs it")

from af.report.compare.pagedraw import read_drawing  # noqa: E402
from af.tree.draw.defaults import load_defaults  # noqa: E402
from af.tree.draw.figure import make_figure  # noqa: E402
from af.tree.draw.render import Geometry, _Page  # noqa: E402

from .synthetic import PARENTS, standard_tree  # noqa: E402
from .test_figure import _captured_spec, config  # noqa: E402


def _draw(tmp_path, name, geometry):
    labels = replace(load_defaults().labels, target_labels=0, min_share=0.05)
    pdf = tmp_path / f"{name}.pdf"
    make_figure(standard_tree(), PARENTS, config(labels=labels, geometry=geometry), pdf, {})
    return pdf


def _sha(pdf):
    return hashlib.sha256(pdf.read_bytes()).hexdigest()


def test_unset_stroke_keys_draw_todays_figure_byte_for_byte(tmp_path):
    today = _draw(tmp_path, "today", Geometry())
    explicit = _draw(
        tmp_path,
        "explicit",
        Geometry(ts_stroke=None, dash_stroke=None, leader_stroke=0.35, bracket_head_stroke=None),
    )
    assert _sha(today) == _sha(explicit)


def test_ts_and_dash_strokes_default_to_the_row_stroke_and_split_when_set(tmp_path, monkeypatch):
    spec = _captured_spec(tmp_path, monkeypatch)
    row_h = _Page(spec).row_h
    wide = row_h + 10.0  # above the row height, which is each width's floor

    def page(**kw):
        return _Page(replace(spec, geometry=replace(spec.geometry, row_stroke=wide, **kw)))

    same = page()
    assert same.ts_width == same.bar_width == same.dash_width == wide
    split = page(ts_stroke=wide + 1.0, dash_stroke=wide + 2.0)
    assert (split.dash_width, split.ts_width, split.bar_width) == (wide, wide + 1.0, wide + 2.0)
    floored = page(ts_stroke=0.1, dash_stroke=0.1)  # never thinner than a row
    assert floored.ts_width == floored.bar_width == max(0.1, row_h)


def test_leader_stroke_moves_only_the_leaders(tmp_path):
    today = read_drawing(_draw(tmp_path, "today", Geometry()), 1).strokes
    thin = read_drawing(_draw(tmp_path, "thin", Geometry(leader_stroke=0.29)), 1).strokes
    assert today["0.35"] > 0 and "0.29" not in today
    assert thin["0.29"] == today["0.35"] and "0.35" not in thin
    assert {k: n for k, n in thin.items() if k != "0.29"} == {
        k: n for k, n in today.items() if k != "0.35"
    }


def test_bracket_head_stroke_zero_draws_the_heads_filled_only(tmp_path):
    today = read_drawing(_draw(tmp_path, "today", Geometry()), 1)
    bare = read_drawing(_draw(tmp_path, "bare", Geometry(bracket_head_stroke=0.0)), 1)
    # today: one patch per bracket, stroked at the bracket width (shaft and both heads); bare:
    # the shaft alone at that width, and the heads keep their fill
    brackets = today.strokes["1.00"] // 3
    assert brackets > 0 and today.strokes["1.00"] == 3 * brackets
    assert bare.strokes["1.00"] == brackets
    assert bare.fills["#000000"] == today.fills["#000000"]
