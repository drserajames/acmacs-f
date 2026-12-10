"""Side-by-side documents and Procrustes arrows, on synthetic maps (invented names only)."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from af.report import build
from af.report.compare import arrows, maps, pixels, sidebyside
from af.util.artefacts import sha256_path

from .test_compare import _cloud, _rotate

NAME = "A(H3N2)/TESTTOWN/{}/2025"  # invented


def label(i: int) -> str:
    return NAME.format(i) + " cell"


def test_the_fitted_points_are_what_the_distances_measure() -> None:
    a = _cloud(40, 3)
    b = [(x - 4, y + 1) for x, y in _rotate(a, 25)]
    b[0] = (b[0][0] + 2.0, b[0][1])  # one point moved
    for moving in (b, [(x, -y) for x, y in b]):  # and through the mirror
        fit = maps.procrustes(a, moving)
        assert len(fit.fitted) == len(a)
        assert fit.distances == pytest.approx(
            [math.dist(p, q) for p, q in zip(a, fit.fitted, strict=True)], abs=1e-9
        )
    assert maps.procrustes(a, b).distances[0] > 1.5


def _doc(points: list[tuple[float, float]], sera: list[tuple[float, float]]) -> dict[str, Any]:
    def point(i: int, xy: tuple[float, float], **extra: Any) -> dict[str, Any]:
        return {"id": f"ag{i}", "name": NAME.format(i), "passage_class": "cell",
                "date": "2025-03-01", "xy": list(xy), "shown": True, "in_viewport": True,
                "clade": "X", "colour": "#000000", "greyed": False, **extra}  # fmt: skip

    antigens = [point(i, p, vaccine=i == 1) for i, p in enumerate(points)]
    serum_points = [
        {"id": f"sr{i}", "name": NAME.format(900 + i), "serum_id": f"F{i}",
         "xy": list(p), "shown": True, "in_viewport": True, "clade": None, "colour": None,
         "greyed": False}
        for i, p in enumerate(sera)
    ]  # fmt: skip
    return {"kind": "map", "title": "synthetic",
            "map": {"y_axis": "up", "viewport": [-8.0, 8.0, 16.0, 16.0],
                    "antigens": antigens, "sera": serum_points}}  # fmt: skip


def _pair(moved: float = 2.0) -> tuple[dict[str, Any], dict[str, Any]]:
    new_ag, new_sr = _cloud(30, 4, 2.0), _cloud(5, 5, 2.0)
    ref_ag = [(x + 1, y - 1) for x, y in _rotate(new_ag, 40)]
    ref_sr = [(x + 1, y - 1) for x, y in _rotate(new_sr, 40)]
    ref_ag[3] = (ref_ag[3][0] + moved, ref_ag[3][1])
    return _doc(ref_ag, ref_sr), _doc(new_ag, new_sr)


def test_arrows_fit_the_reference_onto_the_new_map_as_the_comparison_does() -> None:
    ref, new = _pair()
    a = arrows.measure(ref, new, "map/x/all")
    assert len(a.moves) == 35 and a.antigens == 30
    assert a.fit.rmsd == pytest.approx(maps.compare(ref, new, "identity")["procrustes"]["rmsd"])
    # the arrows are drawn in the new map's coordinates: tails where the new map draws them
    drawn = {f"{p['name']} cell": tuple(p["xy"]) for p in new["map"]["antigens"]}
    assert all(m.new_xy == drawn[m.label] for m in a.moves if m.kind == "antigen")
    far = [m for m in a.moves if m.distance > arrows.FAR]
    assert [m.label for m in far] == [label(3)]
    assert a.count(arrows.FAR) == 1 and a.count(arrows.FAR, "serum") == 0
    row = arrows.summary(a)
    assert row["largest"][0]["label"] == label(3)
    assert [v["label"] for v in row["vaccines"]] == [label(1)]
    assert row["orientation"].startswith("bulk orientation")


def test_arrows_refuse_maps_with_different_y_axes() -> None:
    ref, new = _pair()
    ref["map"]["y_axis"] = "down"
    with pytest.raises(ValueError, match="y axes differ"):
        arrows.measure(ref, new, "map/x/all")


def test_the_overlay_draws_only_moves_over_the_threshold(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    ref, new = _pair(moved=0.2)  # under the threshold: nothing to draw
    a = arrows.measure(ref, new, "map/x/all")
    assert arrows.overlay(a, new["map"]["viewport"], (400.0, 400.0), tmp_path / "o.pdf") == 0
    ref, new = _pair(moved=0.6)
    a = arrows.measure(ref, new, "map/x/all")
    assert arrows.overlay(a, new["map"]["viewport"], (400.0, 400.0), tmp_path / "o.pdf") == 1
    assert (tmp_path / "o.pdf").stat().st_size > 0


def test_pixel_diff_pads_the_smaller_page_and_counts_pixels() -> None:
    a = np.full((10, 20, 3), 255, dtype=np.uint8)
    b = np.full((12, 20, 3), 255, dtype=np.uint8)
    b[0, 0] = (255 - pixels.THRESHOLD, 255, 255)  # at the threshold: not different
    b[1, 1] = (0, 0, 0)
    b[11, 5] = (0, 255, 255)  # in the padding a lacks
    d = pixels.compare_arrays(a, b)
    assert (d.differing, d.canvas) == (2, 240)
    assert d.size_a == (20, 10) and d.size_b == (20, 12)
    assert "padded white" in d.text() and "2 pixels differ (0.83%" in d.text()


def test_ppm_reader_skips_comments(tmp_path: Path) -> None:
    raw = bytes([10, 20, 30, 40, 50, 60])
    (tmp_path / "x.ppm").write_bytes(b"P6\n# made by a test\n2 1\n255\n" + raw)
    assert pixels.read_ppm(tmp_path / "x.ppm").tolist() == [[[10, 20, 30], [40, 50, 60]]]


def _record(root: Path, name: str, docs: dict[str, dict[str, Any]], commit: str) -> Path:
    """A round folder with built map figures and a build record naming them."""
    import matplotlib

    matplotlib.use("pdf")
    import matplotlib.pyplot as plt

    figures = []
    for slot, doc in docs.items():
        d = root / name / "figures" / slot / "v1"
        d.mkdir(parents=True)
        (d / "figure.i7.json").write_text(json.dumps(doc))
        fig = plt.figure(figsize=(4, 4), dpi=72)
        xy = np.array([p["xy"] for p in doc["map"]["antigens"]])
        fig.add_axes((0, 0, 1, 1)).scatter(xy[:, 0], xy[:, 1], s=20)
        fig.savefig(d / "figure.pdf")
        plt.close(fig)
        figures.append({"slot": slot, "i7": str(d / "figure.i7.json"),
                        "i7_sha256": sha256_path(d / "figure.i7.json"),
                        "pdf_sha256": sha256_path(d / "figure.pdf")})  # fmt: skip
    report = root / name / "report"
    report.mkdir()
    fig = plt.figure(figsize=(8.27, 11.69), dpi=72)
    fig.text(0.1, 0.9, name)
    fig.savefig(report / "r.pdf")
    plt.close(fig)
    record = {"report": "r", "af": {"commit": commit}, "figures": figures,
              "output": {"pdf": "r.pdf", "sha256": sha256_path(report / "r.pdf")}}  # fmt: skip
    (report / "r.build.json").write_text(json.dumps(record))
    return report / "r.build.json"


def test_map_slots_pair_by_name_and_one_sided_slots_are_listed(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    ref, new = _pair()
    a = _record(tmp_path, "r", {"map/x/all": new, "map/y/all": new}, "c0")
    b = _record(tmp_path, "r-older", {"map/x/all": ref, "map/z/all": ref}, "c0")
    pairs, one_sided = sidebyside.map_pairs(json.loads(a.read_text()), json.loads(b.read_text()))
    assert [p.slot for p in pairs] == ["map/x/all"]
    assert one_sided == ["map/y/all (new only)", "map/z/all (reference only)"]
    assert sidebyside.ref_name(a, b, "r") == "older"
    (tmp_path / "r" / "figures" / "map/x/all" / "v1" / "figure.pdf").write_bytes(b"%PDF changed")
    with pytest.raises(sidebyside.SideBySideError, match="not the file its build recorded"):
        sidebyside.map_pairs(json.loads(a.read_text()), json.loads(b.read_text()))


def test_builds_by_different_af_are_refused_by_name(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    ref, new = _pair()
    a = _record(tmp_path, "r", {"map/x/all": new}, "c0" * 6)
    b = _record(tmp_path, "r-older", {"map/x/all": ref}, "c1" * 6)
    with pytest.raises(sidebyside.SideBySideError, match="r report on c0c0c0c0c0c0, r-older"):
        sidebyside.main([str(a), str(b)])


@pytest.mark.tool(build.LATEX)
@pytest.mark.tool(pixels.PDFTOPPM)
def test_one_command_writes_both_documents_beside_the_report(tmp_path: Path) -> None:
    random.seed(0)
    ref, new = _pair()
    a = _record(tmp_path, "r", {"map/x/all": new}, "c0")
    b = _record(tmp_path, "r-older", {"map/x/all": ref}, "c0")
    assert sidebyside.main([str(a), str(b)]) == 0
    report = tmp_path / "r" / "report"
    pages = {
        name: len(sidebyside.page_sizes(report / f"r-{name}-vs-older.pdf"))
        for name in ("procrustes", "sbs")
    }
    assert pages == {"procrustes": 4, "sbs": 2}  # a cover, then 3 pages per map / 1 per page
    data = json.loads((report / "r-procrustes-vs-older.json").read_text())
    assert data["maps"][0]["moved_gt_1"] == {"antigens": 1, "sera": 0}
    assert data["pages"][0]["differing"] > 0  # the two report pages print different names


@pytest.mark.tool(build.LATEX)
@pytest.mark.tool(pixels.PDFTOPPM)
def test_side_by_side_pages_keep_their_own_size(tmp_path: Path) -> None:
    """Sarah, 30 Oct 2026: "Keep the original page sizes in side by side": a page pair is never
    scaled to fit, so its sheet is at least the two pages side by side (or stacked) plus margins."""
    import matplotlib

    matplotlib.use("pdf")
    import matplotlib.pyplot as plt

    from af.report.compare.pages import GAP, MARGIN

    def pdf(name: str, w: float, h: float) -> Path:
        fig = plt.figure(figsize=(w / 72, h / 72), dpi=72)
        fig.text(0.1, 0.5, name)
        fig.savefig(tmp_path / f"{name}.pdf")
        plt.close(fig)
        return tmp_path / f"{name}.pdf"

    for (aw, ah), (bw, bh), stacked in (((300, 400), (600, 800), False),
                                        ((400, 300), (800, 600), True)):  # fmt: skip
        new, ref = pdf("new", aw, ah), pdf("ref", bw, bh)
        out = tmp_path / "sbs.pdf"
        rows = sidebyside.write_sbs(new, ref, ("new", "ref"), out)
        w, h = sidebyside.page_sizes(out)[1]  # page 1 is the cover
        slack = 0.05  # TeX rounds dimensions to its scaled points
        if stacked:
            assert w + slack >= max(aw, bw) + 2 * MARGIN
            assert h + slack >= ah + bh + GAP + 2 * MARGIN
        else:
            assert w + slack >= aw + bw + GAP + 2 * MARGIN
            assert h + slack >= max(ah, bh) + 2 * MARGIN
        assert rows[0]["sizes"][0] != rows[0]["sizes"][1]
        d = pixels.compare_arrays(pixels.rasterise(new, 1), pixels.rasterise(ref, 1))
        for size in (d.size_a, d.size_b):  # the page's pixel line names both sizes
            assert f"{size[0]} x {size[1]} px" in d.text().replace(" and ", " px and ")
        assert "padded white" in d.text()


@pytest.mark.tool(build.LATEX)
@pytest.mark.tool(pixels.PDFTOPPM)
def test_windows_with_identical_arrows_share_one_arrows_page(tmp_path: Path) -> None:
    """A map's windows share one layout: identical arrows get one arrows page and one numbers
    page, naming the windows; a map whose windows differ at all keeps a page per window."""
    ref, new = _pair()
    a = _record(tmp_path, "r", {"map/x/all": new, "map/x/recent": new}, "c0")
    b = _record(tmp_path, "r-older", {"map/x/all": ref, "map/x/recent": ref}, "c0")
    out = tmp_path / "out"
    assert sidebyside.main([str(a), str(b), "--out", str(out)]) == 0
    # a cover, the two windows' figures, then one arrows page and one numbers page
    assert len(sidebyside.page_sizes(out / "r-procrustes-vs-older.pdf")) == 5
    moved = json.loads(json.dumps(new))
    moved["map"]["antigens"][5]["xy"][0] += 0.5  # the recent window's layout differs
    c = _record(tmp_path / "c", "r", {"map/x/all": new, "map/x/recent": moved}, "c0")
    d = _record(tmp_path / "c", "r-older", {"map/x/all": ref, "map/x/recent": ref}, "c0")
    assert sidebyside.main([str(c), str(d), "--out", str(out)]) == 0
    assert len(sidebyside.page_sizes(out / "r-procrustes-vs-older.pdf")) == 7


@pytest.mark.tool(build.LATEX)
@pytest.mark.tool(pixels.PDFTOPPM)
def test_windows_whose_orientation_text_differs_keep_their_pages(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Any difference in what the shared page would print keeps a page per window: here only the
    orientation text (which reads the window's own antigens) differs."""
    ref, new = _pair()
    a = _record(tmp_path, "r", {"map/x/all": new, "map/x/recent": new}, "c0")
    b = _record(tmp_path, "r-older", {"map/x/all": ref, "map/x/recent": ref}, "c0")
    monkeypatch.setattr(arrows, "orientation", lambda arr: f"orientation of {arr.slot}")
    out = tmp_path / "out"
    assert sidebyside.main([str(a), str(b), "--out", str(out)]) == 0
    assert len(sidebyside.page_sizes(out / "r-procrustes-vs-older.pdf")) == 7


def _words(pdf: Path, page: int) -> dict[str, tuple[float, float]]:
    """Each word on one page of ``pdf`` with its top-left corner in pt (the first, if repeated)."""
    import re
    import subprocess

    out = subprocess.run(
        ["pdftotext", "-bbox", "-f", str(page), "-l", str(page), str(pdf), "-"],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    found: dict[str, tuple[float, float]] = {}
    for x, y, word in re.findall(r'<word xMin="([\d.]+)" yMin="([\d.]+)"[^>]*>(.*?)</word>', out):
        found.setdefault(word, (float(x), float(y)))
    return found


@pytest.mark.tool(build.LATEX)
@pytest.mark.tool(pixels.PDFTOPPM)
@pytest.mark.tool("pdftotext")
def test_the_reference_is_on_the_left_or_above_and_the_newer_report_on_the_right_or_below(
    tmp_path: Path,
) -> None:
    """Sarah, 16 Nov 2026: "with reference on the left and more recent on the right", in both
    documents: the page pairs (portrait beside, landscape stacked) and the map figure pairs."""
    import matplotlib

    matplotlib.use("pdf")
    import matplotlib.pyplot as plt

    def pdf(name: str, w: float, h: float) -> Path:
        fig = plt.figure(figsize=(w / 72, h / 72), dpi=72)
        fig.text(0.1, 0.5, name)
        fig.savefig(tmp_path / f"{name}.pdf")
        plt.close(fig)
        return tmp_path / f"{name}.pdf"

    sides = ("NEWERSIDE", "OLDERSIDE")
    for w, h, stacked in ((300, 400, False), (400, 300, True)):
        out = tmp_path / f"sbs-{stacked}.pdf"
        sidebyside.write_sbs(pdf("newpage", w, h), pdf("refpage", w, h), sides, out)
        words = _words(out, 2)  # page 1 is the cover
        (rx, ry), (nx, ny) = words["OLDERSIDE"], words["NEWERSIDE"]
        assert (ry < ny and rx == pytest.approx(nx)) if stacked else (rx < nx and ry == ny)
        assert words["refpage"][stacked] < words["newpage"][stacked]  # the pictures follow
        assert "reference on the left (or above)" in " ".join(_words(out, 1))

    ref, new = _pair()
    a = _record(tmp_path, "r", {"map/x/all": new}, "c0")
    b = _record(tmp_path, "r-older", {"map/x/all": ref}, "c0")
    assert sidebyside.main([str(a), str(b), "--out", str(tmp_path / "p")]) == 0
    words = _words(tmp_path / "p" / "r-procrustes-vs-older.pdf", 2)
    (rx, ry), (nx, ny) = words["reference:"], words["new:"]
    assert rx < nx and ry == ny


def test_tex_text_writes_unsettable_characters_as_code_points() -> None:
    """Latin text is escaped as before; a character pdflatex's T1 fonts cannot set is printed as
    its code point, never dropped, so the printed name still identifies the point."""
    from af.report.compare.pages import tex_text

    town = chr(0x4E00) + chr(0x4E8C)  # invented, built at run time
    assert tex_text("A_B 50%") == build.tex_escape("A_B 50%")
    assert tex_text("Zürich Łódź") == "Zürich Łódź"
    assert tex_text(f"X/{town}/1") == "X/[U+4E00][U+4E8C]/1"


@pytest.mark.tool(build.LATEX)
@pytest.mark.tool(pixels.PDFTOPPM)
def test_a_non_latin_point_name_does_not_stop_the_arrows_document(tmp_path: Path) -> None:
    """30 Nov 2026: one non-Latin strain name among a map's largest moves stopped pdflatex and lost
    the whole Procrustes document. The moved point here is renamed into a non-Latin script."""
    random.seed(0)
    ref, new = _pair()
    town = chr(0x4E00) + chr(0x4E8C)  # invented, built at run time
    for doc in (ref, new):
        point = doc["map"]["antigens"][3]
        point["name"] = point["name"].replace("TESTTOWN", town)
    a = _record(tmp_path, "r", {"map/x/all": new}, "c0")
    b = _record(tmp_path, "r-older", {"map/x/all": ref}, "c0")
    assert sidebyside.main([str(a), str(b)]) == 0
    report = tmp_path / "r" / "report"
    assert len(sidebyside.page_sizes(report / "r-procrustes-vs-older.pdf")) == 4
    data = json.loads((report / "r-procrustes-vs-older.json").read_text())
    assert any(town in m["label"] for m in data["maps"][0]["largest"])  # the JSON keeps the name


def test_the_arrowhead_is_where_the_other_map_puts_the_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sarah, 6 Dec 2026: "the arrowhead is the position of the point on the other map". One
    point moved 2 units in the reference: its arrow starts where this map draws it and ends
    where the fitted reference puts it, 2 units away."""
    pytest.importorskip("matplotlib")
    import matplotlib.axes

    from af.map.viewport import Frame

    ref, new = _pair(moved=2.0)
    a = arrows.measure(ref, new, "map/x/all")
    ((move, tail, head),) = arrows.segments(a)
    drawn = next(p["xy"] for p in new["map"]["antigens"] if p["name"] == NAME.format(3))
    assert move.label == label(3) and tail == tuple(drawn)
    index = a.moves.index(move)
    assert head == pytest.approx(a.fit.fitted[index]) and head == move.ref_xy
    assert math.dist(head, tail) == pytest.approx(move.distance) and move.distance > 1.5
    calls: list[dict[str, Any]] = []

    def record(self: Any, text: str, xy: Any, xytext: Any, **kw: Any) -> None:
        calls.append({"xy": xy, "xytext": xytext})

    monkeypatch.setattr(matplotlib.axes.Axes, "annotate", record)
    viewport = new["map"]["viewport"]
    assert arrows.overlay(a, viewport, (400.0, 400.0), tmp_path / "o.pdf") == 1
    frame = Frame(viewport[0], viewport[1], viewport[2], None)
    (on_page,) = calls  # matplotlib's annotate: xy is the arrowhead, xytext the tail
    assert on_page["xy"] == pytest.approx(tuple(frame.page(np.array([head]))[0]))
    assert on_page["xytext"] == pytest.approx(tuple(frame.page(np.array([tail]))[0]))


def test_rmedsd_is_the_root_of_the_median_squared_distance() -> None:
    ref, new = _pair()
    a = arrows.measure(ref, new, "map/x/all")
    squares = sorted(m.distance**2 for m in a.moves)
    assert len(squares) % 2 == 1
    assert a.rmedsd == pytest.approx(math.sqrt(squares[len(squares) // 2]))
    even = arrows.Arrows("s", a.moves[:4], a.fit, 0, 0, a.comparison, a.stress)
    four = sorted(m.distance**2 for m in a.moves[:4])
    assert even.rmedsd == pytest.approx(math.sqrt((four[1] + four[2]) / 2))  # not median(d)


def test_the_numbers_page_prints_what_the_json_records() -> None:
    """Stress of both maps with its source, RMSD, RMedSD, the largest move and the count over
    1 unit: the page's numbers are the row's, as recorded."""
    ref, new = _pair()
    ref["provenance"] = {"producer": "af.report.compare.reference_ae", "projection": 0,
                         "stress": 812.25}  # fmt: skip
    new["provenance"] = {"producer": "af.map.render", "projection": 0, "stress": 798.5}
    row = arrows.summary(arrows.measure(ref, new, "map/x/all"))
    back = json.loads(json.dumps(row))
    assert back["stress"]["ref"] == 812.25 and back["stress"]["new"] == 798.5
    assert back["stress"]["ref_source"].startswith("stored in the ae chart")
    assert back["stress"]["new_source"].startswith("recomputed by af")
    page = sidebyside.numbers_page("map/x", [row], ("new build", "pinned build"))
    for number in (f"{back['rmsd']:.3f}", f"{back['rmedsd']:.3f}", f"{back['max']:.3f}",
                   "812.25", "798.50", f"{798.5 - 812.25:+.2f}"):  # fmt: skip
        assert number in page, number
    assert f"{back['moved_gt_1']['antigens']:,} antigens" in page
    assert "RMedSD" in page and "recomputed by af" in page and "stored in the ae chart" in page


def test_a_missing_stress_is_said_not_invented() -> None:
    ref, new = _pair()
    text = arrows.stress_text(arrows.summary(arrows.measure(ref, new, "map/x/all")))
    assert text.startswith("stress: reference not recorded; new not recorded")
    assert "Not comparable" in text


def _reference(root: Path, docs: dict[str, dict[str, Any]], schemes: dict[str, str]) -> Path:
    """A reference of I7s (``<slot with dots>.i7.json``), each naming the colour scheme its
    toolchain drew, as a shipped round's I7s do."""
    i7 = root / "i7"
    i7.mkdir(parents=True)
    for slot, doc in docs.items():
        doc = json.loads(json.dumps(doc))
        doc["map"]["clade_scheme"] = schemes[slot]
        (i7 / (slot.replace("/", ".") + ".i7.json")).write_text(json.dumps(doc))
    return i7


def _shipped_figure(path: Path) -> Path:
    import matplotlib

    matplotlib.use("pdf")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(4, 4), dpi=72)
    fig.text(0.1, 0.5, "SHIPPEDPICTURE")
    fig.savefig(path)
    plt.close(fig)
    return path


def _figures_config(root: Path, snapshot: Path, name: str) -> Path:
    cfg = root / "comparison.toml"
    cfg.write_text(f'[reference.figures]\nroot = "{snapshot}"\nname = "{name}"\n')
    return cfg


def test_reference_figures_named_by_their_scheme_pair_and_a_missing_one_is_named(
    tmp_path: Path,
) -> None:
    """Q611 (08, 10 Dec 2026): a shipped round names its figure after the colour scheme it drew,
    not after af's slot, and the scheme carries the window. Those figures must pair; a slot whose
    figure is genuinely missing keeps its arrows and is NAMED, never dropped silently."""
    pytest.importorskip("matplotlib")
    ref, new = _pair()
    slots = ["map/x/all", "map/x/12m", "map/y/all"]
    record = _record(tmp_path, "r", dict.fromkeys(slots, new), "c0")
    schemes = {"map/x/all": "clades-v10", "map/x/12m": "clades-v10-12m", "map/y/all": "clades"}
    reference = _reference(tmp_path / "ref", dict.fromkeys(slots, ref), schemes)
    snapshot = tmp_path / "snapshot"
    _shipped_figure(snapshot / "x" / "out.1.clades-v10.pdf")
    _shipped_figure(snapshot / "x" / "out.1.clades-v10-12m.pdf")  # y has no shipped picture
    figures = sidebyside.load_reference_figures(
        _figures_config(tmp_path, snapshot, "{folder}/out.1.{scheme}.pdf")
    )
    pairs, without = sidebyside.reference_pairs(json.loads(record.read_text()), reference, figures)
    assert {p.slot: p.ref_pdf for p in pairs} == {
        "map/x/all": snapshot / "x" / "out.1.clades-v10.pdf",
        "map/x/12m": snapshot / "x" / "out.1.clades-v10-12m.pdf",
        "map/y/all": None,
    }
    assert without == [f"map/y/all: looked for {snapshot / 'y' / 'out.1.clades.pdf'}"]
    # without the rule, nothing is promised and nothing is listed
    pairs, without = sidebyside.reference_pairs(json.loads(record.read_text()), reference)
    assert [p.ref_pdf for p in pairs] == [None, None, None] and without == []


def test_a_figure_rule_that_finds_nothing_is_refused(tmp_path: Path) -> None:
    """The false pass 08 hit: a rule that names the file after the slot's window, where the
    round names it after its scheme, finds no picture at all. That is an error, not a document of
    arrows-only pages (rule 1)."""
    pytest.importorskip("matplotlib")
    ref, new = _pair()
    record = _record(tmp_path, "r", {"map/x/all": new, "map/x/12m": new}, "c0")
    reference = _reference(tmp_path / "ref", {"map/x/all": ref, "map/x/12m": ref},
                           {"map/x/all": "clades-v10", "map/x/12m": "clades-v10-12m"})  # fmt: skip
    snapshot = tmp_path / "snapshot"
    _shipped_figure(snapshot / "x" / "out.1.clades-v10-12m.pdf")
    _shipped_figure(snapshot / "x" / "out.1.clades-v10.pdf")
    wrong = sidebyside.load_reference_figures(
        _figures_config(tmp_path, snapshot, "{folder}/out.1.clades-{window}.pdf")
    )
    with pytest.raises(sidebyside.SideBySideError, match="no reference figure found for any of 2"):
        sidebyside.reference_pairs(json.loads(record.read_text()), reference, wrong)


@pytest.mark.parametrize(
    ("name", "why"),
    [("{folder}/{slot}.pdf", "may use only"), ("fixed.pdf", "at least one"), ("{0}.pdf", "only")],
)
def test_a_figure_rule_with_unknown_fields_is_refused(tmp_path: Path, name: str, why: str) -> None:
    (tmp_path / "s").mkdir()
    with pytest.raises(sidebyside.SideBySideError, match=why):
        sidebyside.load_reference_figures(_figures_config(tmp_path, tmp_path / "s", name))


def test_a_figure_rule_needs_an_existing_root(tmp_path: Path) -> None:
    with pytest.raises(sidebyside.SideBySideError, match="is not a directory"):
        sidebyside.load_reference_figures(
            _figures_config(tmp_path, tmp_path / "absent", "{folder}.pdf")
        )


@pytest.mark.tool(build.LATEX)
@pytest.mark.tool(pixels.PDFTOPPM)
@pytest.mark.tool("pdftotext")
def test_the_arrows_document_pairs_the_reference_figure_and_names_the_missing_one(
    tmp_path: Path,
) -> None:
    """The document as compare.run writes it with a figure rule: the slot with a shipped picture
    gets the pair page (reference left), the slot without one is named on page 1 with the path."""
    import subprocess

    random.seed(0)
    ref, new = _pair()
    slots = ["map/x/all", "map/y/all"]
    record = _record(tmp_path, "r", dict.fromkeys(slots, new), "c0")
    reference = _reference(tmp_path / "ref", dict.fromkeys(slots, ref),
                           {"map/x/all": "clades-v2", "map/y/all": "clades-v2"})  # fmt: skip
    snapshot = tmp_path / "snapshot"
    _shipped_figure(snapshot / "x" / "out.1.clades-v2.pdf")
    figures = sidebyside.load_reference_figures(
        _figures_config(tmp_path, snapshot, "{folder}/out.1.{scheme}.pdf")
    )
    pairs, without = sidebyside.reference_pairs(json.loads(record.read_text()), reference, figures)
    out = tmp_path / "maps.pdf"
    sidebyside.write_procrustes(pairs, ("NEWSIDE", "SHIPPEDSIDE"), [], out, without_figure=without)
    # cover; x: pair, arrows, numbers; y: arrows, numbers (no pair page)
    assert len(sidebyside.page_sizes(out)) == 6
    text = subprocess.run(["pdftotext", "-layout", "-f", "1", "-l", "1", str(out), "-"],
                          capture_output=True, text=True, check=True).stdout  # fmt: skip
    flat = " ".join(text.split())
    assert "No reference figure, so no pair of figures (arrows and numbers only), 1 of 2" in flat
    assert "map/y/all: looked for" in flat and "out.1.clades-v2.pdf" in flat
    words = _words(out, 2)
    assert "SHIPPEDPICTURE" in words and words["reference:"][0] < words["new:"][0]
