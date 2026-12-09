"""The tree page's shape against shipped's (af.report.compare.treepage; Q574).

Each measure is checked on synthetic figures drawn by af itself: the same page measures equal,
and a page with the fault Sarah reported measures it.
"""

import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib", reason="matplotlib not installed: af.tree.draw needs it")
pytest.importorskip("pdfminer", reason="pdfminer.six not installed: the page reader needs it")
if shutil.which("pdftoppm") is None:
    pytest.skip(
        "poppler's pdftoppm not installed: the right margin needs it", allow_module_level=True
    )

from af.report.compare import treepage  # noqa: E402
from af.report.compare.run import TreeLimits, tree_checks  # noqa: E402
from af.tree.draw.defaults import load_defaults  # noqa: E402
from af.tree.draw.figure import make_figure  # noqa: E402
from af.tree.draw.render import Geometry  # noqa: E402

from ..tree.draw.synthetic import PARENTS, standard_tree  # noqa: E402
from ..tree.draw.test_figure import config  # noqa: E402


def _figure(tmp_path: Path, name: str, geometry: Geometry) -> tuple[dict, Path]:
    """A drawn synthetic figure and an I7 document naming it, as the report build writes one."""
    out = tmp_path / name
    out.mkdir()
    labels = replace(load_defaults().labels, target_labels=0, min_share=0.05)
    pdf = out / "figure.pdf"
    make_figure(standard_tree(), PARENTS, config(labels=labels, geometry=geometry), pdf, {})
    leaves = [
        {"id": f"x{i}", "shown": True, "depth": d} for i, d in enumerate((1.0, 2.0, 3.0, 4.0))
    ]
    doc = {
        "kind": "tree",
        "figure": {"pdf": "figure.pdf", "sha256": hashlib.sha256(pdf.read_bytes()).hexdigest()},
        "tree": {"leaves": leaves},
    }
    i7 = out / "figure.i7.json"
    i7.write_text(json.dumps(doc))
    return doc, i7


def test_a_page_against_itself_measures_no_difference(tmp_path):
    doc, i7 = _figure(tmp_path, "same", Geometry())
    res = treepage.measure(doc, i7, doc, i7)
    assert res["tested"]
    assert res["right_margin_diff"] == res["x_extent_rel_diff"] == res["tip_depth_p25_diff"] == 0
    assert res["bare_top_run_excess"] == 0
    assert res["ref"]["x_extent"] > 0 and res["ref"]["page_width"] == Geometry().width


def test_a_wider_page_with_the_same_drawing_measures_the_extra_right_margin(tmp_path):
    ref, ref_i7 = _figure(tmp_path, "ref", Geometry())
    new, new_i7 = _figure(tmp_path, "new", Geometry(width=Geometry().width + 40.0))
    res = treepage.measure(ref, ref_i7, new, new_i7)
    assert res["right_margin_diff"] == pytest.approx(40.0, abs=1.5)


def test_a_narrower_tree_measures_its_lost_width(tmp_path):
    g = Geometry()
    ref, ref_i7 = _figure(tmp_path, "ref", g)
    half = replace(g, tree_right=g.tree_left + (g.tree_right - g.tree_left) / 2)
    new, new_i7 = _figure(tmp_path, "new", half)
    assert treepage.measure(ref, ref_i7, new, new_i7)["x_extent_rel_diff"] == pytest.approx(
        0.5, abs=0.02
    )


def test_a_branch_alone_at_the_top_is_a_bare_run():
    # rows: a 100 pt line alone in the top row, then a dense block of 50 rows below it
    top = [(10.0, 110.0, 100.0)]
    block = [(110.0, 130.0 + k % 7, 99.99 - 0.001 * k) for k in range(50)]
    lower = [(10.0, 20.0, 0.0)]
    assert treepage._bare_top_run(np.array(top + block + lower)) == pytest.approx(100.0, abs=1.0)
    assert treepage._bare_top_run(np.array(block + lower)) <= 1.0


def test_tip_depth_p25_is_a_share_of_the_deepest_drawn_leaf():
    leaves = [{"shown": True, "depth": d} for d in (1.0, 2.0, 3.0, 4.0, 5.0)]
    leaves.append({"shown": False, "depth": 50.0})  # hidden: not drawn, so not the scale
    assert treepage._tip_depth_p25(leaves) == pytest.approx(2.0 / 5.0)


def test_a_figure_changed_since_its_i7_is_fatal(tmp_path):
    doc, i7 = _figure(tmp_path, "same", Geometry())
    (i7.parent / "figure.pdf").write_bytes(b"%PDF-1.4 changed")
    with pytest.raises(treepage.TreePageChanged, match="is not the recorded"):
        treepage.measure(doc, i7, doc, i7)


def test_a_figure_not_named_is_not_tested_and_fails_a_set_limit(tmp_path):
    doc, i7 = _figure(tmp_path, "same", Geometry())
    bare = {k: v for k, v in doc.items() if k != "figure"}
    res = treepage.measure(bare, i7, doc, i7)
    assert res == {"tested": False, "why": f"{i7}: names no figure pdf and sha256"}
    checks = {c["check"]: c for c in tree_checks(_tree_res(res), TreeLimits())}
    assert [checks[n]["ok"] for n in treepage.CHECKS] == [None] * 4  # no limit: reported only
    gated = TreeLimits(page_right_margin_diff_max=3.0)
    checks = {c["check"]: c for c in tree_checks(_tree_res(res), gated)}
    assert checks["tree right margin (pt)"]["ok"] is False
    assert checks["tree right margin (pt)"]["not_tested"] == res["why"]


def test_the_limits_gate_each_measure(tmp_path):
    ref, ref_i7 = _figure(tmp_path, "ref", Geometry())
    new, new_i7 = _figure(tmp_path, "new", Geometry(width=Geometry().width + 40.0))
    res = _tree_res(treepage.measure(ref, ref_i7, new, new_i7))
    lim = TreeLimits(
        page_right_margin_diff_max=3.0,
        page_x_extent_rel_diff_max=0.05,
        page_tip_depth_p25_diff_max=0.05,
        page_bare_top_run_excess_max=10.0,
    )
    ok = {c["check"]: c["ok"] for c in tree_checks(res, lim)}
    assert ok["tree right margin (pt)"] is False
    assert ok["tree fill x extent (frac)"] and ok["tree depth p25 (frac)"]
    assert ok["tree top bare run (pt)"]


def _tree_res(page: dict) -> dict:
    """A tree row's results with every other part identical, so only the page checks vary."""
    return {
        "jaccard": 1.0,
        "order_spearman": 1.0,
        "clade": {"adjusted_rand": 1.0},
        "sections": {"min_jaccard": 1.0, "unresolved": {"ref": [], "new": []}},
        "time_series": {"same": True},
        "page": page,
    }
