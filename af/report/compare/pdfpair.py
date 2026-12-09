"""Two report PDFs page by page when one has no af build record: af's beside a shipped one.

:mod:`af.report.compare.sidebyside` compares two af builds through their build records. A round
that shipped before af (made by ae or AD) has a PDF and no record, so nothing put af's report
beside it. This takes two bare PDFs and makes the same kind of document, with the same pixel
measure (:mod:`af.report.compare.pixels`, the single definition), plus what a bare PDF needs:

- **Pages are paired by heading, not by number.** Two builds of one report need not paginate
  alike: one extra page shifts every later page. A page's heading is the first line of text
  ``pdftotext`` reads on it, whitespace collapsed. The two heading sequences are aligned in order
  (:class:`difflib.SequenceMatcher`), so a heading that repeats (a month name in every subtype's
  section) pairs by its place in the sequence. Pages left between two aligned headings pair by
  position within that gap, and are marked so; what is still left is listed as one-sided, never
  dropped. ``--pair-by number`` pairs page n with page n instead.
- **Where a page differs**: the box holding every differing pixel, beside the count.
- **The text difference**: the page's ``pdftotext -layout`` lines, whitespace collapsed, counted
  as lines found in only one of the two pages (as multisets, so a line moved on the page is not a
  difference). ``pdftotext`` truncates dense pages: a tree page can lose most of its leaf names.
  So this counts what ``pdftotext`` reads, each side's word count is printed beside it, and a
  text count of 0 on a dense page is not evidence that its labels agree.

Report only. Nothing here is a gate: pixels are not positions, and the text count is bounded by
what ``pdftotext`` reads. The reference is on the left (above, when stacked), as in every
side-by-side document.

    python -m af.report.compare.pdfpair NEW.pdf REFERENCE.pdf --out DIR --name NAME \\
        --labels "NEW LABEL" "REFERENCE LABEL" [--pair-by heading|number]

writes ``DIR/NAME.pdf`` and ``DIR/NAME.json``. Neither output path may be an input.
"""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from af.report.build import af_source, tex_escape
from af.report.compare import pixels
from af.report.compare.pages import Document, page_sizes, side_by_side
from af.report.compare.sidebyside import PIXELS_ARE_NOT_POSITIONS, cover, floor
from af.util.artefacts import sha256_path

PDFTOTEXT = "pdftotext"
EXAMPLES = 5  # lines only in one page, kept per side in the record
BY_HEADING, BY_NUMBER = "heading", "number"
HEADING, GAP, NUMBER, ONLY = "heading", "position in gap", "page number", "one side only"


class PdfPairError(RuntimeError):
    """The two PDFs could not be compared."""


@dataclass(frozen=True)
class Pair:
    """Page ``new`` of the new PDF with page ``ref`` of the reference (from 1; None: no page),
    and how they were paired."""

    new: int | None
    ref: int | None
    how: str


def page_lines(pdf: Path, page: int) -> list[str]:
    """The text lines ``pdftotext -layout`` reads on one page, whitespace collapsed, blanks
    dropped."""
    if shutil.which(PDFTOTEXT) is None:
        raise PdfPairError(f"{PDFTOTEXT} (poppler) is not installed: page pairing needs it")
    out = subprocess.run(
        [PDFTOTEXT, "-layout", "-f", str(page), "-l", str(page), str(pdf), "-"],
        capture_output=True, text=True,
    )  # fmt: skip
    if out.returncode != 0:
        raise PdfPairError(f"{pdf} page {page}: {PDFTOTEXT} failed: {out.stderr.strip()}")
    lines = (re.sub(r"\s+", " ", line).strip() for line in out.stdout.splitlines())
    return [line for line in lines if line]


def pair_pages(new: list[str], ref: list[str], by: str = BY_HEADING) -> list[Pair]:
    """Pairs of pages, in order, from each PDF's page headings (``""``: a page with no text)."""
    if by == BY_NUMBER:
        return [
            Pair(n + 1 if n < len(new) else None, n + 1 if n < len(ref) else None,
                 NUMBER if n < len(new) and n < len(ref) else ONLY)
            for n in range(max(len(new), len(ref)))
        ]  # fmt: skip
    if by != BY_HEADING:
        raise PdfPairError(f"pair by {by!r}: expected {BY_HEADING!r} or {BY_NUMBER!r}")
    pairs: list[Pair] = []
    matcher = difflib.SequenceMatcher(None, ref, new, autojunk=False)
    for op, r0, r1, n0, n1 in matcher.get_opcodes():
        if op == "equal":
            pairs += [Pair(n0 + i + 1, r0 + i + 1, HEADING if ref[r0 + i] else GAP)
                      for i in range(r1 - r0)]  # fmt: skip
            continue
        common = min(r1 - r0, n1 - n0)
        pairs += [Pair(n0 + i + 1, r0 + i + 1, GAP) for i in range(common)]
        pairs += [Pair(None, r + 1, ONLY) for r in range(r0 + common, r1)]
        pairs += [Pair(n + 1, None, ONLY) for n in range(n0 + common, n1)]
    if not any(p.how == HEADING for p in pairs):
        raise PdfPairError(
            "no page heading is shared by the two PDFs: they are not two builds of one report "
            "(pass --pair-by number to pair them by page number anyway)"
        )
    return pairs


def text_difference(new: list[str], ref: list[str]) -> dict[str, Any]:
    """Lines read on only one of two pages (multisets: a moved line is not a difference)."""
    only_new, only_ref = Counter(new) - Counter(ref), Counter(ref) - Counter(new)
    return {
        "lines_only_new": sum(only_new.values()),
        "lines_only_reference": sum(only_ref.values()),
        "words_new": sum(len(line.split()) for line in new),
        "words_reference": sum(len(line.split()) for line in ref),
        "examples_only_new": list(only_new.elements())[:EXAMPLES],
        "examples_only_reference": list(only_ref.elements())[:EXAMPLES],
    }


def _line(pair: Pair, diff: pixels.PixelDiff, text: dict[str, Any]) -> str:
    where = ""
    if diff.box is not None:
        x0, y0, x1, y1 = diff.box
        where = f" in x {x0} to {x1}, y {y0} to {y1} px"
    return (
        f"new p{pair.new} / reference p{pair.ref} ({pair.how}): {diff.text()}{where}; text: "
        f"{text['lines_only_new']} lines only in new, {text['lines_only_reference']} only in "
        f"reference (pdftotext read {text['words_new']:,} and {text['words_reference']:,} words)"
    )


@dataclass(frozen=True)
class Measured:
    """One page pair, measured: its record row and the line printed above its sheet ("" for a
    page with no partner)."""

    pair: Pair
    row: dict[str, Any]
    line: str


@dataclass(frozen=True)
class Measurement:
    """Every page pair of two PDFs, each measured once. Documents of any subset of the pairs are
    typeset from it (:func:`typeset`), so two documents never disagree on a page's numbers."""

    new_pdf: Path
    ref_pdf: Path
    by: str
    new_sizes: list[tuple[float, float]]
    ref_sizes: list[tuple[float, float]]
    measured: list[Measured]


def measure(new_pdf: Path, ref_pdf: Path, by: str = BY_HEADING) -> Measurement:
    """Pair the two PDFs' pages and measure every pair (pixels and text), once."""
    new_sizes, ref_sizes = page_sizes(new_pdf), page_sizes(ref_pdf)
    new_text = [page_lines(new_pdf, n + 1) for n in range(len(new_sizes))]
    ref_text = [page_lines(ref_pdf, n + 1) for n in range(len(ref_sizes))]
    heads = ([t[0] if t else "" for t in new_text], [t[0] if t else "" for t in ref_text])
    out: list[Measured] = []
    for pair in pair_pages(*heads, by=by):
        row: dict[str, Any] = {"new": pair.new, "reference": pair.ref, "how": pair.how}
        if pair.new is None or pair.ref is None:
            page = pair.ref if pair.new is None else pair.new
            assert page is not None
            row["heading"] = (heads[1] if pair.new is None else heads[0])[page - 1]
            out.append(Measured(pair, row, ""))
            continue
        diff = pixels.pixel_diff(new_pdf, pair.new, ref_pdf, pair.ref)
        text = text_difference(new_text[pair.new - 1], ref_text[pair.ref - 1])
        row.update({
            "heading_new": heads[0][pair.new - 1], "heading_reference": heads[1][pair.ref - 1],
            "differing": diff.differing, "share": diff.share, "mean_abs": diff.mean_abs,
            "sizes_px": [diff.size_a, diff.size_b], "box_px": diff.box, "text": text,
        })  # fmt: skip
        out.append(Measured(pair, row, _line(pair, diff, text)))
    return Measurement(new_pdf, ref_pdf, by, new_sizes, ref_sizes, out)


def counts(measured: list[Measured]) -> dict[str, int]:
    """How many pairs were made each way."""
    return dict(Counter(m.pair.how for m in measured))


def typeset(
    m: Measurement,
    measured: list[Measured],
    sides: tuple[str, str],
    out_pdf: Path,
    *,
    title: str = "Two report PDFs side by side",
    lines: tuple[str, ...] = (),
    front: tuple[str, ...] = (),
) -> int:
    """The side-by-side document of ``measured`` (a subset of ``m.measured``, in order): a cover,
    then the ``front`` pages (TeX bodies, e.g. a metrics table), then one sheet per pair.
    ``lines`` are extra TeX lines for the cover. Returns the page count."""
    if not measured:
        raise PdfPairError(f"{out_pdf.name}: no page pairs to typeset")
    doc = Document()
    for item in measured:
        pair, row = item.pair, item.row
        if pair.new is None or pair.ref is None:
            pdf, page, label = ((m.ref_pdf, pair.ref, sides[1]) if pair.new is None
                                else (m.new_pdf, pair.new, sides[0]))  # fmt: skip
            assert page is not None
            doc.add(
                rf"\hbox{{\footnotesize {tex_escape(label)} p{page} "
                rf"({tex_escape(row['heading'] or 'no text')}): no page paired with it}}"
                rf"\kern4pt\hbox{{{doc.picture(pdf, page)}}}"
            )
            continue
        w, h = m.new_sizes[pair.new - 1]
        labels = (f"{sides[1]} p{pair.ref}", f"{sides[0]} p{pair.new}")
        pictures = (doc.picture(m.ref_pdf, pair.ref), doc.picture(m.new_pdf, pair.new))
        sheet = side_by_side(*pictures, labels, stacked=w > h)  # the reference first: left, above
        doc.add(rf"\hbox{{\footnotesize {tex_escape(item.line)}}}\kern4pt" + sheet)
    how = counts(measured)
    no_difference = floor(m.new_pdf)
    cover_lines = [
        r"\medskip reference on the left (or above), new on the right (or below). "
        f"Pages paired by {tex_escape(m.by)}: "
        + tex_escape(", ".join(f"{n} by {way}" for way, n in sorted(how.items())))
        + ".",
        tex_escape(PIXELS_ARE_NOT_POSITIONS) + ". "
        "Text counts what pdftotext reads, which truncates dense pages (word counts printed). "
        "Report only: nothing here is a gate.",
        *lines,
    ]
    doc.pages[0:0] = [doc.page(cover(title, sides, no_difference, cover_lines))]
    doc.pages[1:1] = [doc.page(body) for body in front]
    return doc.write(out_pdf)


def record(m: Measurement, measured: list[Measured], sides: tuple[str, str]) -> dict[str, Any]:
    """The JSON record of a document of ``measured``."""
    return {
        "kind": "pdf pair (report only, not a gate)",
        "made": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "af": af_source(),
        "poppler": pixels.poppler_version(),
        "pixel_measure": {
            "dpi": pixels.DPI,
            "threshold": pixels.THRESHOLD,
            "no_difference": floor(m.new_pdf),
        },  # fmt: skip
        "inputs": {
            "new": {
                "label": sides[0],
                "path": str(m.new_pdf),
                "sha256": sha256_path(m.new_pdf),
                "pages": len(m.new_sizes),
            },
            "reference": {
                "label": sides[1],
                "path": str(m.ref_pdf),
                "sha256": sha256_path(m.ref_pdf),
                "pages": len(m.ref_sizes),
            },
        },  # fmt: skip
        "pair_by": m.by,
        "counts": counts(measured),
        "pairs": [item.row for item in measured],
    }


def compare(
    new_pdf: Path, ref_pdf: Path, sides: tuple[str, str], out_pdf: Path, by: str = BY_HEADING
) -> dict[str, Any]:
    """Pair, measure and typeset; returns the record written beside ``out_pdf``."""
    m = measure(new_pdf, ref_pdf, by=by)
    typeset(m, m.measured, sides, out_pdf)
    return record(m, m.measured, sides)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("new", type=Path, help="the newer report's PDF (af's, normally)")
    parser.add_argument("reference", type=Path, help="the reference report's PDF (shipped)")
    parser.add_argument("--out", type=Path, required=True, help="directory to write to")
    parser.add_argument("--name", required=True, help="file name of both outputs, no suffix")
    parser.add_argument("--labels", nargs=2, required=True, metavar=("NEW", "REFERENCE"),
                        help="each side's name, printed on every page")  # fmt: skip
    parser.add_argument("--pair-by", choices=(BY_HEADING, BY_NUMBER), default=BY_HEADING)
    args = parser.parse_args(argv)
    for pdf in (args.new, args.reference):
        if not pdf.is_file() or pdf.stat().st_size == 0:
            raise PdfPairError(f"input missing or empty: {pdf}")
    out_pdf, out_json = args.out / f"{args.name}.pdf", args.out / f"{args.name}.json"
    inputs = {args.new.resolve(), args.reference.resolve()}
    if {out_pdf.resolve(), out_json.resolve()} & inputs:
        raise PdfPairError(f"{args.out}/{args.name}: an output would overwrite an input")
    sides = (args.labels[0], args.labels[1])
    record = compare(args.new, args.reference, sides, out_pdf, by=args.pair_by)
    out_json.write_text(json.dumps(record, indent=1) + "\n")
    counts = ", ".join(f"{n} by {how}" for how, n in sorted(record["counts"].items()))
    print(f"wrote {out_pdf} and {out_json}: {counts}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
