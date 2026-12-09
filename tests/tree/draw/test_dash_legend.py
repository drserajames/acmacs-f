"""Where a dash bar's legend sits (Geometry.legend_side, legend_gap).

"above" (the default) must draw today's figure byte for byte; "right" moves only the legend,
left-aligned legend_gap past the bar's right edge, on the same rows. AD's H1 pages keep their
one bar's legend beside it, and centred above it instead that page's ink ends short of shipped's.
"""

import hashlib
from dataclasses import replace

import pytest

pytest.importorskip("numpy", reason="numpy not installed: af.tree.draw needs it (pyproject, WS1)")
pytest.importorskip("matplotlib", reason="matplotlib not installed: af.tree.draw needs it")

from af.tree.draw.defaults import load_defaults  # noqa: E402
from af.tree.draw.figure import make_figure  # noqa: E402
from af.tree.draw.render import Geometry, _draw_dash_bars, _Page  # noqa: E402

from .synthetic import PARENTS, standard_tree  # noqa: E402
from .test_figure import RULES_BAR, _captured_spec, config  # noqa: E402


def _draw(tmp_path, name, geometry):
    labels = replace(load_defaults().labels, target_labels=0, min_share=0.05)
    pdf = tmp_path / f"{name}.pdf"
    cfg = replace(config(labels=labels, geometry=geometry), dash_bars=[RULES_BAR])
    make_figure(standard_tree(), PARENTS, cfg, pdf, {})
    return hashlib.sha256(pdf.read_bytes()).hexdigest()


def test_unset_legend_keys_draw_todays_figure_byte_for_byte(tmp_path):
    today = _draw(tmp_path, "today", Geometry())
    explicit = _draw(tmp_path, "explicit", Geometry(legend_side="above", legend_gap=1.0))
    assert today == explicit
    # legend_gap is read only beside the bar: above it, any gap draws the same page
    assert _draw(tmp_path, "gap", Geometry(legend_gap=7.0)) == today


def _texts(tmp_path, monkeypatch, **geometry):
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    spec = _captured_spec(tmp_path, monkeypatch, replace(config(), dash_bars=[RULES_BAR]))
    spec = replace(spec, geometry=replace(spec.geometry, **geometry))
    fig, ax = plt.subplots()
    _draw_dash_bars(ax, spec, _Page(spec), 500.0)
    (lines,) = ax.collections
    assert isinstance(lines, LineCollection)
    (x0, _), (x1, _) = lines.get_segments()[0]
    texts = [(t.get_text(), *t.get_position(), t.get_horizontalalignment()) for t in ax.texts]
    plt.close(fig)
    return x0, x1, texts


def test_right_puts_each_legend_row_left_aligned_past_the_bar_on_the_same_rows(
    tmp_path, monkeypatch
):
    x0, x1, above = _texts(tmp_path, monkeypatch)
    _, _, beside = _texts(tmp_path, monkeypatch, legend_side="right", legend_gap=2.5)
    assert [(t, x, ha) for t, x, _, ha in above] == [
        (t, (x0 + x1) / 2, "center") for t in ("2N", "7F", "6S")
    ]
    assert [(t, x, ha) for t, x, _, ha in beside] == [
        (t, x1 + 2.5, "left") for t in ("2N", "7F", "6S")
    ]
    assert [y for *_, y, _ in beside] == [y for *_, y, _ in above]


def test_an_unknown_legend_side_is_refused(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match=r"legend_side 'left': one of above, right"):
        _texts(tmp_path, monkeypatch, legend_side="left")
