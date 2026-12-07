"""Two bare report PDFs page by page (af.report.compare.pdfpair), on synthetic pages only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from af.report import build
from af.report.compare import pdfpair, pixels
from af.report.compare.pdfpair import GAP, HEADING, NUMBER, ONLY, Pair
from af.util.artefacts import sha256_path


def test_repeated_headings_pair_by_their_place_in_the_sequence() -> None:
    """A heading that recurs in every section pairs with the one in the same place."""
    ref = ["Alpha", "Month one", "Month two", "Beta", "Month one", "Month two"]
    pairs = pdfpair.pair_pages(list(ref), list(ref))
    assert pairs == [Pair(n, n, HEADING) for n in range(1, 7)]


def test_an_extra_page_is_one_sided_and_later_pages_still_pair_by_heading() -> None:
    """One extra page in the new PDF shifts every later page; pairing by number would then
    compare every later page with the wrong one."""
    ref = ["Cover", "Alpha", "Alpha tree", "Alpha maps"]
    new = ["Cover", "Alpha", "Inserted", "Alpha tree", "Alpha maps"]
    pairs = pdfpair.pair_pages(new, ref)
    assert Pair(3, None, ONLY) in pairs
    assert Pair(4, 3, HEADING) in pairs and Pair(5, 4, HEADING) in pairs
    by_number = pdfpair.pair_pages(new, ref, by=pdfpair.BY_NUMBER)
    assert by_number[3] == Pair(4, 4, NUMBER) and by_number[4] == Pair(5, None, ONLY)


def test_pages_between_aligned_headings_pair_by_position_and_say_so() -> None:
    ref = ["Cover", "Month A", "Month B", "Tree", "Spare", "Spare two"]
    new = ["Cover", "Month C", "Month D", "Tree"]
    pairs = pdfpair.pair_pages(new, ref)
    assert pairs[1:3] == [Pair(2, 2, GAP), Pair(3, 3, GAP)]
    assert pairs[3] == Pair(4, 4, HEADING)
    assert pairs[4:] == [Pair(None, 5, ONLY), Pair(None, 6, ONLY)]  # listed, never dropped
    assert {p.ref for p in pairs if p.ref} == set(range(1, 7))
    assert {p.new for p in pairs if p.new} == set(range(1, 5))


def test_pages_with_no_text_are_not_paired_by_heading() -> None:
    pairs = pdfpair.pair_pages(["Cover", ""], ["Cover", ""])
    assert pairs == [Pair(1, 1, HEADING), Pair(2, 2, GAP)]


def test_two_pdfs_sharing_no_heading_are_refused() -> None:
    with pytest.raises(pdfpair.PdfPairError, match="no page heading is shared"):
        pdfpair.pair_pages(["One", "Two"], ["Three", "Four"])
    with pytest.raises(pdfpair.PdfPairError, match="pair by"):
        pdfpair.pair_pages(["One"], ["One"], by="size")


def test_text_difference_counts_lines_in_one_page_only_and_ignores_moves() -> None:
    ref = ["Title", "line one", "line two", "line two"]
    new = ["line two", "Title", "line one", "line three"]
    text = pdfpair.text_difference(new, ref)
    assert text["lines_only_new"] == 1 and text["examples_only_new"] == ["line three"]
    assert text["lines_only_reference"] == 1 and text["examples_only_reference"] == ["line two"]
    assert (text["words_new"], text["words_reference"]) == (7, 7)


def test_pixel_box_holds_every_differing_pixel_and_is_none_when_none_differ() -> None:
    a = np.full((50, 40, 3), 255, dtype=np.uint8)
    assert pixels.compare_arrays(a, a).box is None
    b = a.copy()
    b[10, 5] = 0
    b[30:33, 20:25] = 0
    d = pixels.compare_arrays(a, b)
    assert d.box == (5, 10, 24, 32)
    assert d.differing == 1 + 3 * 5
    assert d.blobs == 2  # the dot and the block: two places, however many pixels each
    b[11, 6] = 0  # touching the dot diagonally: still one place
    assert pixels.compare_arrays(a, b).blobs == 2
    assert pixels.compare_arrays(a, a).blobs == 0
    wide = np.full((50, 60, 3), 255, dtype=np.uint8)  # padding white adds no difference
    assert pixels.compare_arrays(a, wide).box is None


def _pdf(path: Path, pages: list[tuple[str, str]]) -> Path:
    """A multi-page PDF; each page is (heading, body), the heading drawn first and highest."""
    import matplotlib

    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(path) as out:
        for heading, body in pages:
            fig = plt.figure(figsize=(4, 5), dpi=72)
            fig.text(0.1, 0.9, heading)
            fig.text(0.1, 0.5, body)
            out.savefig(fig)
            plt.close(fig)
    return path


@pytest.mark.tool(build.LATEX)
@pytest.mark.tool(pixels.PDFTOPPM)
@pytest.mark.tool(pdfpair.PDFTOTEXT)
def test_one_command_writes_the_document_and_its_record(tmp_path: Path) -> None:
    ref = _pdf(
        tmp_path / "ref.pdf",
        [("Cover", "same"), ("Section one", "old words"), ("Section two", "same")],
    )
    new = _pdf(tmp_path / "new.pdf",
               [("Cover", "same"), ("Added", "new page"), ("Section one", "new words"),
                ("Section two", "same")])  # fmt: skip
    out = tmp_path / "out"
    args = [str(new), str(ref), "--out", str(out), "--name", "cmp"]
    args += ["--labels", "NEWSIDE", "REFSIDE"]
    assert pdfpair.main(args) == 0
    record = json.loads((out / "cmp.json").read_text())
    assert record["counts"] == {HEADING: 3, ONLY: 1}
    assert record["inputs"]["reference"]["sha256"] == sha256_path(ref)
    assert record["inputs"]["new"]["pages"] == 4
    rows = {(r["new"], r["reference"]): r for r in record["pairs"]}
    assert rows[(2, None)]["heading"] == "Added"
    same, changed = rows[(4, 3)], rows[(3, 2)]
    assert same["differing"] == 0 and same["box_px"] is None
    assert same["text"]["lines_only_new"] == 0
    assert changed["differing"] > 0 and changed["box_px"] is not None
    assert changed["text"]["examples_only_new"] == ["new words"]
    assert "not a gate" in record["kind"]
    assert pdfpair.page_sizes(out / "cmp.pdf") and len(pdfpair.page_sizes(out / "cmp.pdf")) == 5
    cover = " ".join(pdfpair.page_lines(out / "cmp.pdf", 1))
    assert "NEWSIDE" in cover and "REFSIDE" in cover and "nothing here is a gate" in cover


def test_an_output_that_would_overwrite_an_input_is_refused(tmp_path: Path) -> None:
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"%PDF-1.4 not really")
    other = tmp_path / "y.pdf"
    other.write_bytes(b"%PDF-1.4 not really")
    args = [str(pdf), str(other), "--out", str(tmp_path), "--name", "x", "--labels", "a", "b"]
    with pytest.raises(pdfpair.PdfPairError, match="overwrite an input"):
        pdfpair.main(args)
    with pytest.raises(pdfpair.PdfPairError, match="missing or empty"):
        pdfpair.main([str(tmp_path / "absent.pdf"), *args[1:]])
