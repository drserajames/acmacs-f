"""The printed page compared as drawing (af.report.compare.pagedraw), on synthetic pages only."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from af.report.compare import pagedraw, pagetext, pixels

RED, BLUE = (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)


def _page(path: Path, shapes: list[dict[str, Any]], compound: bool = False) -> Path:
    """A one-page PDF of circles: each shape has an xy centre, a fill and an edge width.

    ``compound`` paints all the circles as one path of many subpaths, as ae does, rather than
    one path each, as matplotlib does."""
    import matplotlib

    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, PathPatch
    from matplotlib.path import Path as MPath

    fig = plt.figure(figsize=(4, 4), dpi=72)
    fig.text(0.05, 0.95, "Panel of invented points")  # pdfpair pairs pages by heading
    ax = fig.add_axes((0, 0, 1, 0.9))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    if compound:
        paths = [MPath.circle(s["xy"], 0.3) for s in shapes]
        first = shapes[0]
        ax.add_patch(PathPatch(MPath.make_compound_path(*paths), facecolor=first["fill"],
                               edgecolor="black", linewidth=first["edge"]))  # fmt: skip
    else:
        for s in shapes:
            ax.add_patch(Circle(s["xy"], 0.3, facecolor=s["fill"], edgecolor="black",
                                linewidth=s["edge"]))  # fmt: skip
    with matplotlib.rc_context({"pdf.fonttype": 42}):  # Type 3 text reads with no spaces
        fig.savefig(path)
    plt.close(fig)
    return path


def _circles(n: int, fill: tuple[float, ...] = RED, edge: float = 0.5) -> list[dict[str, Any]]:
    return [{"xy": (1 + i, 5), "fill": fill, "edge": edge} for i in range(n)]


def _values(new: Path, ref: Path) -> dict[str, Any]:
    checks, _ = pagedraw.compare_drawings(
        pagedraw.read_drawing(new, 1), pagedraw.read_drawing(ref, 1)
    )
    return {c["check"]: c for c in checks}


def test_a_colour_is_the_same_however_many_digits_wrote_it() -> None:
    assert pagedraw.colour((0.701961, 0.701961, 0.988235)) == "#b3b3fc"
    assert pagedraw.colour((0.7019607843, 0.7019607843, 0.9882352941)) == "#b3b3fc"
    assert pagedraw.colour(0.8) == pagedraw.colour((0.8,)) == pagedraw.colour((0.8, 0.8, 0.8))
    assert pagedraw.colour((0.0, 0.0, 0.0, 1.0)) == "#000000"  # CMYK black
    assert pagedraw.colour(None) is None and pagedraw.colour("P0") is None


def test_the_same_page_differs_in_nothing(tmp_path: Path) -> None:
    page = _page(tmp_path / "a.pdf", _circles(5))
    by = _values(page, page)
    assert all(by[n]["ok"] is True for n in pagedraw.DRAW_CHECKS[:-1])
    assert by[pagedraw.EXTENT]["value"] == 0.0 and by[pagedraw.EXTENT]["ok"] is None


def test_one_point_in_another_colour_fails_on_both_sides(tmp_path: Path) -> None:
    ref = _page(tmp_path / "ref.pdf", _circles(5))
    new = _page(tmp_path / "new.pdf", _circles(4) + [{"xy": (5, 5), "fill": BLUE, "edge": 0.5}])
    by = _values(new, ref)
    assert (
        by[pagedraw.FILLS_REF]["items"] == ["#ff0000 x1"] and by[pagedraw.FILLS_REF]["ok"] is False
    )
    assert by[pagedraw.FILLS_NEW]["items"] == ["#0000ff x1"]
    assert by[pagedraw.STROKES_REF]["ok"] is True and by[pagedraw.STROKES_NEW]["ok"] is True


def test_a_bold_outline_fails_as_a_stroke_width(tmp_path: Path) -> None:
    """New-antigen outlines: the same points, two of them stroked six times wider."""
    ref = _page(tmp_path / "ref.pdf", _circles(3) + _circles(2, edge=3.0))
    new = _page(tmp_path / "new.pdf", _circles(5))
    by = _values(new, ref)
    assert by[pagedraw.STROKES_REF]["items"] == ["3.00 x2"]
    assert by[pagedraw.STROKES_NEW]["items"] == ["0.50 x2"]
    assert by[pagedraw.FILLS_REF]["ok"] is True  # same colours, same count


def test_shapes_count_alike_whether_painted_together_or_apart(tmp_path: Path) -> None:
    """ae paints many points in one operation, matplotlib one each: the page is the same."""
    apart = _page(tmp_path / "apart.pdf", _circles(4))
    together = _page(tmp_path / "together.pdf", _circles(4), compound=True)
    assert pagedraw.read_drawing(together, 1).fills["#ff0000"] == 4
    by = _values(together, apart)
    assert all(by[n]["ok"] is True for n in pagedraw.DRAW_CHECKS[:-1])


def test_a_moved_drawing_is_reported_not_gated(tmp_path: Path) -> None:
    ref = _page(tmp_path / "ref.pdf", _circles(3))
    new = _page(tmp_path / "new.pdf", [{**c, "xy": (c["xy"][0] + 2, 5)} for c in _circles(3)])
    by = _values(new, ref)
    assert by[pagedraw.EXTENT]["value"] == pytest.approx(57.6, abs=0.5)  # 2 of 10 units of 288 pt
    assert by[pagedraw.EXTENT]["ok"] is None and by[pagedraw.FILLS_REF]["ok"] is True


def test_an_empty_side_has_no_extent_to_compare() -> None:
    empty = pagedraw.Drawing(pagedraw.Counter(), pagedraw.Counter(), None)
    some = pagedraw.Drawing(pagedraw.Counter({"#ff0000": 1}), pagedraw.Counter(), (0, 0, 1, 1))
    assert math.isnan(pagedraw.extent_moved(some, empty))
    assert pagedraw.extent_moved(empty, empty) == 0.0


def test_read_drawings_reads_every_page_once(tmp_path: Path) -> None:
    import matplotlib

    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(tmp_path / "two.pdf") as out:
        for colour in (RED, BLUE):
            fig = plt.figure(figsize=(2, 2), dpi=72)
            fig.add_artist(plt.Circle((0.5, 0.5), 0.2, color=colour))
            out.savefig(fig)
            plt.close(fig)
    pages = pagedraw.read_drawings(tmp_path / "two.pdf")
    assert [set(p.fills) - {"#ffffff"} for p in pages] == [{"#ff0000"}, {"#0000ff"}]


@pytest.mark.tool(pagetext.PDFTOTEXT)
@pytest.mark.tool(pagetext.QPDF)
@pytest.mark.tool(pixels.PDFTOPPM)
def test_an_unreadable_page_still_compares_its_drawing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tree pages STOP on text; their drawing (widths, colours) is still checked."""
    ref = _page(tmp_path / "ref.pdf", _circles(5))
    new = _page(tmp_path / "new.pdf", _circles(4) + [{"xy": (5, 5), "fill": BLUE, "edge": 0.5}])
    monkeypatch.setattr(pagetext, "unreadable_why", lambda pdf, page, text: "too dense")
    (row,) = pagetext.compare_pdfs(new, ref, set())
    by = {c["check"]: c for c in row["page_checks"]}
    assert pagetext.page_status(row["page_checks"], "FAIL") == pagetext.STOP
    assert by[pagedraw.FILLS_NEW]["items"] == ["#0000ff x1"]
    assert row["drawing"]["extent_new"] is not None


def test_a_subpath_that_is_only_a_moveto_is_no_shape() -> None:
    """ae writes each egg marker as one curve and a stray moveto ("m c c h m"): one shape, as
    the egg matplotlib draws. Lone movetos anywhere paint nothing; a rectangle is one shape."""
    egg = [("m", 0, 0), ("c", 1, 1, 2, 1, 3, 0), ("c", 2, -1, 1, -1, 0, 0), ("h",), ("m", 1, 0)]
    assert pagedraw.drawn_subpaths(egg) == 1
    assert pagedraw.drawn_subpaths(egg * 3) == 3  # ae's many points in one operation
    assert pagedraw.drawn_subpaths([("m", 0, 0), ("m", 1, 1)]) == 0
    rect = [("m", 0, 0), ("l", 1, 0), ("l", 1, 1), ("l", 0, 1), ("h",)]
    assert pagedraw.drawn_subpaths(rect) == 1
    assert pagedraw.drawn_subpaths([("l", 1, 0), ("l", 1, 1)]) == 1  # no opening moveto


def _labelled(path: Path, labels: list[str], outlined: bool, dots: bool = False) -> Path:
    """A page of invented map labels: drawn as outlines with a white halo (af's map labels:
    matplotlib path effects), or as plain text. ``dots`` adds one small coloured compound shape
    of ten dots no taller than a label, which is drawing, not a label."""
    import matplotlib

    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath

    fig = plt.figure(figsize=(4, 4), dpi=72)
    fig.text(0.05, 0.95, "Panel of invented labels")
    effects = [patheffects.withStroke(linewidth=1.0, foreground="white")] if outlined else None
    for k, text in enumerate(labels):
        fig.text(0.1, 0.8 - 0.1 * k, text, fontsize=7, path_effects=effects)
    if dots:
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_xlim(0, 288)
        ax.set_ylim(0, 288)
        ax.axis("off")
        compound = MPath.make_compound_path(*[MPath.circle((40 + 5 * i, 20), 2) for i in range(10)])
        ax.add_patch(PathPatch(compound, facecolor="#00aaff", edgecolor="none"))
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        fig.savefig(path)
    plt.close(fig)
    return path


LABELS = ["Invented/21-egg", "Madeup/22-cell", "Nowhere/23-egg"]


def test_labels_drawn_as_outlines_are_labels_not_shapes(tmp_path: Path) -> None:
    """Each outlined label is a white halo and a black glyph fill: one label, no black shapes."""
    drawing = pagedraw.read_drawing(_labelled(tmp_path / "o.pdf", LABELS, outlined=True), 1)
    assert drawing.labels == 3
    assert drawing.fills.get(pagedraw.BLACK, 0) == 0 and not drawing.strokes
    text = pagedraw.read_drawing(_labelled(tmp_path / "t.pdf", LABELS, outlined=False), 1)
    assert text.labels == 0


def test_a_small_coloured_compound_shape_is_drawing_not_a_label(tmp_path: Path) -> None:
    """Size alone is no rule: shipped tree pages paint small compound shapes in colour."""
    drawing = pagedraw.read_drawing(_labelled(tmp_path / "d.pdf", [], outlined=True, dots=True), 1)
    assert drawing.labels == 0 and drawing.fills["#00aaff"] == 10


def test_labels_are_gated_like_against_like_and_declared_otherwise(tmp_path: Path) -> None:
    three = pagedraw.read_drawing(_labelled(tmp_path / "3.pdf", LABELS, outlined=True), 1)
    two = pagedraw.read_drawing(_labelled(tmp_path / "2.pdf", LABELS[:2], outlined=True), 1)
    text = pagedraw.read_drawing(_labelled(tmp_path / "t.pdf", LABELS, outlined=False), 1)

    def labels(new: pagedraw.Drawing, ref: pagedraw.Drawing) -> dict[str, Any]:
        checks, _ = pagedraw.compare_drawings(new, ref)
        return next(c for c in checks if c["check"] == pagedraw.LABELS)

    assert labels(three, three)["ok"] is True
    both = labels(three, two)  # both draw outlines: a label one side lacks fails
    assert both["ok"] is False and both["items"] == ["new 3", "reference 2"]
    one = labels(three, text)  # af outlines, the shipped page text: reported, not gated
    assert one["ok"] is None and one["declared"] == pagedraw.ONE_SIDED_LABELS
    assert one["items"] == ["new 3", "reference 0"]
    checks, _ = pagedraw.compare_drawings(three, text)
    assert all(c["ok"] is not False for c in checks)  # no black glyph shapes left to fail


def test_the_page_table_has_a_label_column_and_names_the_declared_gap() -> None:
    from af.report.compare import run

    declared = pagedraw.compare_labels(43, 0)
    row = {"slot": "page/8", "reference_page": 8, "new_page": 8, "heading": "Panel",
           "status": "OK", "page_checks": [declared], "detail": {}}  # fmt: skip
    lines, notes = run._page_lines([row])
    assert pagedraw.LABELS in lines[2]
    assert notes == [f"- page/8 / {pagedraw.LABELS}: ['new 43', 'reference 0'], "
                     f"{pagedraw.ONE_SIDED_LABELS}"]  # fmt: skip
    gated = {**pagedraw.compare_labels(48, 24)}
    _, notes = run._page_lines([{**row, "status": "FAIL", "page_checks": [gated]}])
    assert notes == [f"- page/8 / {pagedraw.LABELS}: ['new 48', 'reference 24']"]


def _raw_pdf(path: Path, content: bytes, form: bytes | None = None) -> Path:
    """A one-page PDF with the given content stream, two ExtGStates (/G0: fill and stroke
    alpha 0; /G5: alpha 0.5) and, if given, a form XObject /F0 drawing ``form``."""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R /Resources "
        b"<< /ExtGState << /G0 << /ca 0 /CA 0 >> /G5 << /ca 0.5 /CA 0.5 >> >> "
        b"/XObject << /F0 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content),
        b"<< /Type /XObject /Subtype /Form /BBox [0 0 200 200] /Length %d >>\nstream\n%s\n"
        b"endstream" % (len(form or b""), form or b""),
    ]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for n, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (n, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1, xref
    )  # fmt: skip
    path.write_bytes(bytes(out))
    return path


def test_a_fill_of_alpha_0_paints_nothing_and_a_partial_alpha_is_named(tmp_path: Path) -> None:
    """ae paints open markers with a fill of alpha 0 and the fill colour left at black."""
    content = (b"q /G0 gs 10 10 5 5 re f 20 10 5 5 re f Q "
               b"q /G5 gs 1 0 0 rg 30 10 5 5 re f Q 1 0 0 rg 40 10 5 5 re f")  # fmt: skip
    drawing = pagedraw.read_drawing(_raw_pdf(tmp_path / "a.pdf", content), 1)
    assert dict(drawing.fills) == {"#ff0000": 1, "#ff0000 at alpha 0.50": 1}
    assert drawing.transparent == 2


def test_a_form_draws_in_the_state_it_is_called_in(tmp_path: Path) -> None:
    """A form XObject inherits the caller's colour; pdfminer alone would read it as black."""
    pdf = _raw_pdf(tmp_path / "f.pdf", b"0 0 1 rg /F0 Do", form=b"10 10 5 5 re f")
    assert dict(pagedraw.read_drawing(pdf, 1).fills) == {"#0000ff": 1}
    pdf = _raw_pdf(tmp_path / "g.pdf", b"/G0 gs /F0 Do 0 0 1 rg 1 0 0 RG 1 w 9 9 2 2 re B")
    assert dict(pagedraw.read_drawing(pdf, 1).fills) == {}
