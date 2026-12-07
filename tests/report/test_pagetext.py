"""The printed page compared as text (af.report.compare.pagetext), on synthetic pages only."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest

from af.report.compare import pagetext, pixels
from af.report.compare.run import Limits, compare_report, markdown
from af.util.config import parse_config

CAPTION = "Points added since the last meeting are shown with a thick outline"


def _checks(
    new: str, ref: str, drawn: set[str] | None = None
) -> tuple[dict[str, float], dict[str, Any]]:
    checks, detail = pagetext.compare_texts(new, ref, drawn or set())
    return {c["check"]: c["value"] for c in checks}, detail


def test_same_text_differs_in_nothing_even_rewrapped() -> None:
    ref = f"Maps\n{CAPTION}\nalpha 12\nbeta 3\n"
    new = "Maps\nPoints added since the last meeting are\nshown with a thick outline\n"
    new += "alpha 12\nbeta 3\n"
    values, _ = _checks(new, ref)
    assert set(values.values()) == {0.0}


def test_a_caption_left_out_fails_on_the_reference_side() -> None:
    values, detail = _checks("Maps\nalpha 12\n", f"Maps\nalpha 12\n{CAPTION}\n")
    assert values[pagetext.PROSE_REF] == 1 and values[pagetext.PROSE_NEW] == 0
    assert detail["prose_only_reference"] == [CAPTION]


def test_a_reworded_sentence_fails_on_both_sides() -> None:
    ref = "Sequences of the first domain were aligned with tool one\n"
    new = "Sequences of the whole protein were aligned with tool two\n"
    values, _ = _checks(new, ref)
    assert values[pagetext.PROSE_REF] == 1 and values[pagetext.PROSE_NEW] == 1


def test_a_line_end_hyphen_is_rejoined() -> None:
    values, _ = _checks("the branches were collapsed into multi-\nfurcations here\n",
                        "the branches were collapsed into multifurcations here\n")  # fmt: skip
    assert values[pagetext.PROSE_REF] == 0 and values[pagetext.PROSE_NEW] == 0


def test_legend_counts_labels_and_order_each_fail() -> None:
    ref = "Panel\nX.1 40\nX.2 7\nY 3\n"
    values, detail = _checks("Panel\nX.1 41\nX.2 7\nY 3\n", ref)
    assert values[pagetext.COUNTS_REF] == 1 and values[pagetext.COUNTS_NEW] == 1
    assert detail["counts_only_reference"] == ["40"] and detail["counts_only_new"] == ["41"]
    values, detail = _checks("Panel\nX.1 40\nX.2 7\nY 3\nZ.9 2\n", ref)
    assert values[pagetext.LABELS_NEW] == 1 and detail["labels_only_new"] == ["Z.9"]
    values, detail = _checks("Panel\nY 3\nX.1 40\nX.2 7\n", ref)
    assert values[pagetext.ORDER] == 1 and values[pagetext.LABELS_REF] == 0
    assert detail["order_reference"] == ["Panel", "X.1", "X.2", "Y"]


def test_labels_af_drew_as_paths_are_not_missing() -> None:
    """af's point labels are paths, not text: the reference's copy of one it drew is no difference,
    one it did not draw still is."""
    values, detail = _checks(
        "Panel\nX.1 4\n", "Panel\nAB/21-egg CD/22-cell\nX.1 4\n", {"AB/21-egg"}
    )
    assert values[pagetext.LABELS_REF] == 1 and detail["labels_only_reference"] == ["CD/22-cell"]


def test_a_page_showing_far_more_text_than_was_read_is_unreadable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(pagetext, "text_operators", lambda pdf, page: 4_000)
    assert pagetext.unreadable_why(tmp_path / "x.pdf", 3, "ten words " * 50) is not None
    assert pagetext.unreadable_why(tmp_path / "x.pdf", 3, "ten words " * 500) is None
    assert pagetext.unreadable_why(tmp_path / "x.pdf", 3, None) is not None


def test_a_stop_stays_failing_until_a_signed_row_excuses_it() -> None:
    stop = [{"check": pagetext.READABLE, "value": 0.0, "limit": 1, "ok": False}]
    assert pagetext.page_status(stop, "FAIL") == pagetext.STOP
    stop[0]["ok"] = "expected"
    assert pagetext.page_status(stop, "ok (expected differences)") == "ok (expected differences)"


def test_drawn_labels_come_from_the_map_records() -> None:
    antigens = [{"label": "AB/21-egg"}, {"label": None}, {}]
    records: list[dict[str, Any]] = [{"map": {"antigens": antigens,
                        "sera": [{"label": "S 1"}]}}, {"kind": "geo"}]  # fmt: skip
    assert pagetext.drawn_as_paths(records) == {"AB/21-egg", "S", "1"}


def _pdf(path: Path, pages: list[list[str]]) -> Path:
    """A multi-page PDF; each page is its lines of text, the first drawn highest."""
    import matplotlib

    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    # Type 3 text (matplotlib's default) reads with no spaces: "Pointsaddedsince..."
    with matplotlib.rc_context({"pdf.fonttype": 42}), PdfPages(path) as out:
        for lines in pages:
            fig = plt.figure(figsize=(6, 5), dpi=72)
            for i, line in enumerate(lines):
                fig.text(0.05, 0.9 - 0.08 * i, line)
            out.savefig(fig)
            plt.close(fig)
    return path


def _limits(tmp_path: Path, expected: list[dict[str, Any]]) -> Limits:
    return parse_config({"adoption": {"status": "final", "adopted_by": "a reviewer",
                                      "adopted": dt.date(2026, 12, 6)},
                         "expected": expected}, Limits, base_dir=tmp_path)  # fmt: skip


@pytest.mark.tool(pagetext.PDFTOTEXT)
@pytest.mark.tool(pagetext.QPDF)
@pytest.mark.tool(pixels.PDFTOPPM)
def test_report_pages_compare_fail_and_excuse_through_the_runner(tmp_path: Path) -> None:
    ref = _pdf(tmp_path / "ref.pdf", [["Cover", "Report of the round"],
                                      ["Section one maps", "X.1 40", "X.2 7", CAPTION],
                                      ["Section two", "Y 3"]])  # fmt: skip
    new = _pdf(tmp_path / "new.pdf", [["Cover", "Report of the round"],
                                      ["Section one maps", "X.1 40", "X.2 7"],
                                      ["Section two", "Y 3"], ["Generated today"]])  # fmt: skip
    record = {"report": "r", "built": "b", "figures": []}
    rows, failed = compare_report(record, tmp_path, _limits(tmp_path, []), "loose",
                                  pdfs=(new, ref))  # fmt: skip
    by = {row["slot"]: row for row in rows}
    assert set(by) == {"page/1", "page/2", "page/3", "page/new-4"}
    assert by["page/1"]["status"] == "ok" and by["page/3"]["status"] == "ok"
    assert by["page/2"]["status"] == "FAIL" and by["page/new-4"]["status"] == "FAIL"
    assert by["page/2"]["detail"]["prose_only_reference"] == [CAPTION]
    pixel = next(c for c in by["page/2"]["page_checks"] if c["check"] == pagetext.PIXELS)
    assert pixel["ok"] is None and pixel["value"] > 0  # reported, never gated
    assert by["page/2"]["pixels"]["blobs"] == pixel["value"] and by["page/2"]["pixels"]["box_px"]
    assert by["page/1"]["pixels"] == {"blobs": 0, "box_px": None, "dpi": pixels.DPI}
    assert failed == 2
    signed = [{"slot": "page/2", "check": pagetext.PROSE_REF, "reason": "caption dropped",
               "approved_by": "a reviewer", "decided": dt.date(2026, 12, 6)}]  # fmt: skip
    rows, failed = compare_report(record, tmp_path, _limits(tmp_path, signed), "loose",
                                  pdfs=(new, ref))  # fmt: skip
    by = {row["slot"]: row for row in rows}
    assert by["page/2"]["status"] == "ok (expected differences)" and failed == 1
    md = markdown(record, rows, "l", "loose", _limits(tmp_path, signed).adoption)
    assert "| page/2 | 2 / 2 |" in md and "caption dropped" in md
    json.dumps(rows)  # the rows are written as COMPARISON.json


@pytest.mark.tool(pagetext.PDFTOTEXT)
@pytest.mark.tool(pagetext.QPDF)
@pytest.mark.tool(pixels.PDFTOPPM)
def test_a_row_naming_its_items_excuses_exactly_those(tmp_path: Path) -> None:
    """A signed row for one dropped caption must not also hide a second dropped sentence."""
    other = "A second sentence that is also missing from the page"
    ref = _pdf(tmp_path / "ref.pdf", [["Cover", "Report of the round"],
                                      ["Section one maps", "X.1 40", CAPTION]])  # fmt: skip
    new = _pdf(
        tmp_path / "new.pdf", [["Cover", "Report of the round"], ["Section one maps", "X.1 40"]]
    )
    record = {"report": "r", "built": "b", "figures": []}
    row = {"slot": "page/2", "check": pagetext.PROSE_REF, "reason": "caption dropped",
           "approved_by": "a reviewer", "decided": dt.date(2026, 12, 6)}  # fmt: skip
    signed = _limits(tmp_path, [{**row, "items": [CAPTION]}])
    rows, failed = compare_report(record, tmp_path, signed,
                                  "loose", pdfs=(new, ref))  # fmt: skip
    assert failed == 0 and rows[1]["status"] == "ok (expected differences)"
    two = [["Cover", "Report of the round"], ["Section one maps", "X.1 40", CAPTION, other]]
    ref2 = _pdf(tmp_path / "ref2.pdf", two)
    signed = _limits(tmp_path, [{**row, "items": [CAPTION]}])
    rows, failed = compare_report(record, tmp_path, signed,
                                  "loose", pdfs=(new, ref2))  # fmt: skip
    check = next(c for c in rows[1]["page_checks"] if c["check"] == pagetext.PROSE_REF)
    assert failed == 1 and rows[1]["status"] == "FAIL" and check["ok"] is False
    assert other in check["expected"] and "NOT excused" in check["expected"]


def test_a_title_read_without_its_spaces_on_one_side_is_the_same_title() -> None:
    """``pdftotext -raw`` reads af's Type 3 panel titles without spaces; the shipped page has
    them. Joined alike on both sides, the same title is no difference, and a real one still is."""
    new = "Invented maps by clade\nLABA(H9N9)byclade\nC 1 Q 4\n"
    ref = "Invented maps by clade\nLAB A(H9N9) by clade\nC 1 Q 4\n"
    checks, detail = pagetext.compare_texts(new, ref, set())
    by = {c["check"]: c for c in checks}
    assert by[pagetext.LABELS_REF]["ok"] and by[pagetext.LABELS_NEW]["ok"], detail
    other = "Invented maps by clade\nLAB A(H9N9) by subclade\nC 1 Q 4\n"
    checks, detail = pagetext.compare_texts(new, other, set())
    by = {c["check"]: c for c in checks}
    assert by[pagetext.LABELS_NEW]["items"] == ["LABA(H9N9)byclade"]
    assert by[pagetext.LABELS_REF]["items"] == ["A(H9N9)", "LAB", "by", "subclade"]


def test_joined_as_takes_the_longest_run_and_leaves_other_words_alone() -> None:
    lines = [["x", "LAB", "A", "by", "clade", "y"], ["LAB", "A"]]
    assert pagetext.joined_as(lines, {"LABAbyclade", "LABA"}) == [
        "x", "LABAbyclade", "y", "LABA"
    ]  # fmt: skip
    assert pagetext.joined_as(lines, set()) == ["x", "LAB", "A", "by", "clade", "y", "LAB", "A"]
