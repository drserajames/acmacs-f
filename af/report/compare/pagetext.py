"""The printed page, compared as text: what a reader sees in the caption, body and legends.

``af.report.compare.run`` compares figure records, which cannot see what the page prints: a caption
shipped and af left out, a legend with other rows, other counts or another order. Sarah found
these by eye in the TC1 2026 side by side, on pages the record comparison had passed (6 Dec 2026).
These checks read both PDFs' text layers, page pair by page pair, and fail on any difference: no
tolerance (00-v35, 6 Dec 2026). A known difference is excused only by a signed ``[[expected]]``
row, like every other check.

Pages are paired by :func:`af.report.compare.pdfpair.pair_pages`, as in the side-by-side
documents. On each pair:

- **Prose**: every run of at least ``PROSE_WORDS`` plain words within one text line is a prose
  line. It is present on the other page if it appears in that page's text, read as one string
  with line breaks and line-end hyphens removed. So rewrapping a caption is not a difference, but a
  missing or reworded sentence is.
- **Legend counts**: the whole numbers outside prose (legend counts, mostly), as a multiset.
- **Legend labels**: the other words outside prose, as a multiset. A run of words in one line that
  the other page reads as ONE word (its concatenation, without the spaces) is joined into that
  word first, on both sides alike: ``pdftotext -raw`` reads af's map panel titles, Type 3 text,
  without their spaces ("CDCA(H1N1)byclade" against the shipped "CDC A(H1N1) by clade"), and the
  same words are not a difference. Text that af draws as paths is
  not in its text layer: the point labels in af's own map records are counted as drawn, so a
  shipped point label that af also drew is not a difference.
- **Legend order**: the order in which the labels on both pages first appear. All panels of one
  legend share its order, so interleaved panels read in the same order on both sides.
- **Pixel difference**: from :mod:`af.report.compare.pixels`, as the number of separate places
  that differ (blobs) and the box holding them all, not as a share of the page. It is reported but
  not gated, because it says where the page looks different, not which difference matters.

**A page whose text cannot be read is a STOP, not a pass.** That covers ``pdftotext`` failing, or
the page showing more than ``OPS_PER_WORD_MAX`` text operators per word ``pdftotext`` returned.
``pdftotext`` silently drops most of the text on a page dense with tiny labels, such as a tree
page of 100,000 leaves: 1,389 of 100,000 names in a test. The operators are counted in the page's
own content streams by ``qpdf``. A typesetter may show one word in several operators, so the
line is a ratio, not equality.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import unicodedata
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from af.report.compare import pagedraw, pdfpair, pixels

PDFTOTEXT = pdfpair.PDFTOTEXT
QPDF = "qpdf"
PROSE_WORDS = 4  # a run of this many plain words is prose, not a legend row
# Measured 6 Dec 2026 on the eight Track V report PDFs (four rounds, shipped and af): every page
# pdftotext reads whole shows at most 2.0 text operators per word read. The tree-leaf pages it
# truncates show 14 to 65.
OPS_PER_WORD_MAX = 4.0
EXAMPLES = 20  # differences listed per page and side

READABLE = "page text readable"
ONE_SIDED = "page on one side only"
PROSE_REF, PROSE_NEW = "prose lines only in reference", "prose lines only in new"
COUNTS_REF, COUNTS_NEW = "legend counts only in reference", "legend counts only in new"
LABELS_REF, LABELS_NEW = "legend labels only in reference", "legend labels only in new"
ORDER = "legend order differs"
PIXELS = "pixel difference blobs (not gated)"
PAGE_CHECKS = (
    READABLE, ONE_SIDED, PROSE_REF, PROSE_NEW, COUNTS_REF, COUNTS_NEW, LABELS_REF, LABELS_NEW,
    ORDER, PIXELS,
)  # fmt: skip
STOP = "STOP"

# Typographic forms one producer uses and the other may not. Ligatures are split by NFKC.
_SAME = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                       "–": "-", "—": "-", "−": "-", " ": " "})  # fmt: skip
_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*[.,;:!?]?")
_NUMBER = re.compile(r"\d+")
_TEXT_OPS = re.compile(rb"(?:Tj|TJ|'|\")\s*$", re.M)


class PageTextError(RuntimeError):
    """A tool the page text needs is missing, or failed outside a page."""


def _tool(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise PageTextError(f"{name} is not installed: the page text checks need it")
    return path


def read_page(pdf: Path, page: int) -> str | None:
    """What ``pdftotext -raw`` reads on one page, in content order, or None if it failed."""
    out = subprocess.run(
        [_tool(PDFTOTEXT), "-raw", "-f", str(page), "-l", str(page), str(pdf), "-"],
        capture_output=True, text=True,
    )  # fmt: skip
    if out.returncode != 0:
        return None
    return unicodedata.normalize("NFKC", out.stdout).translate(_SAME)


def text_operators(pdf: Path, page: int) -> int:
    """Text-showing operators in one page's content, its form XObjects included.

    ``qpdf --qdf`` writes the page alone, uncompressed, with one operator per line.
    """
    with tempfile.TemporaryDirectory() as tmp:
        one = Path(tmp) / "page.pdf"
        out = subprocess.run(
            [_tool(QPDF), "--qdf", "--object-streams=disable", "--empty", "--pages", str(pdf),
             str(page), "--", str(one)],
            capture_output=True, text=True,
        )  # fmt: skip
        if out.returncode not in (0, 3):  # 3: written, with warnings
            raise PageTextError(f"{pdf} page {page}: {QPDF} failed: {out.stderr.strip()}")
        return len(_TEXT_OPS.findall(one.read_bytes()))


def unreadable_why(pdf: Path, page: int, text: str | None) -> str | None:
    """Why this page's text cannot be trusted, or None when it can."""
    if text is None:
        return f"{PDFTOTEXT} failed on {pdf.name} p{page}"
    words, ops = len(text.split()), text_operators(pdf, page)
    if ops > OPS_PER_WORD_MAX * max(words, 1):
        return (f"{pdf.name} p{page}: {ops:,} text operators but {PDFTOTEXT} read {words:,} words "
                "(it drops text on dense pages)")  # fmt: skip
    return None


def joined(text: str) -> str:
    """The page as one line: line-end hyphens rejoined, whitespace collapsed."""
    text = re.sub(r"(\w)-\n([a-z])", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


def _lines(text: str) -> list[list[str]]:
    return [line.split() for line in re.sub(r"(\w)-\n([a-z])", r"\1\2", text).splitlines()]


def split_line(words: list[str]) -> tuple[list[str], list[str]]:
    """One line's prose runs (at least ``PROSE_WORDS`` plain words), and its other words."""
    prose: list[str] = []
    rest: list[str] = []
    run: list[str] = []
    for word in [*words, ""]:
        if word and _WORD.fullmatch(word):
            run.append(word)
            continue
        if len(run) >= PROSE_WORDS:
            prose.append(" ".join(run))
        else:
            rest += run
        run = []
        if word:
            rest.append(word)
    return prose, rest


def parts(text: str) -> tuple[list[str], list[str], list[str]]:
    """Prose lines, whole numbers and labels on a page, in reading order."""
    prose, numbers, lines = line_parts(text)
    return prose, numbers, [word for line in lines for word in line]


def line_parts(text: str) -> tuple[list[str], list[str], list[list[str]]]:
    """:func:`parts`, with the labels kept by line (what :func:`joined_as` needs)."""
    prose: list[str] = []
    numbers: list[str] = []
    labels: list[list[str]] = []
    for words in _lines(text):
        p, rest = split_line(words)
        prose += p
        line: list[str] = []
        for word in rest:
            (numbers if _NUMBER.fullmatch(word) else line).append(word)
        labels.append(line)
    return prose, numbers, labels


def joined_as(lines: list[list[str]], other: set[str]) -> list[str]:
    """The labels of ``lines``, each run of two or more words in one line whose concatenation is
    a word in ``other`` joined into that word (longest run first, left to right), in reading
    order. Applied to both pages against each other, so a title one page reads with its spaces
    and the other without counts once on both."""
    out: list[str] = []
    for line in lines:
        k = 0
        while k < len(line):
            for end in range(len(line), k + 1, -1):
                word = "".join(line[k:end])
                if word in other:
                    out.append(word)
                    k = end
                    break
            else:
                out.append(line[k])
                k += 1
    return out


def first_order(labels: Iterable[str], keep: set[str]) -> list[str]:
    """Each label in ``keep`` once, where it first appears."""
    seen: dict[str, None] = {}
    for label in labels:
        if label in keep:
            seen.setdefault(label, None)
    return list(seen)


def _check(name: str, value: float, limit: float | None = 0) -> dict[str, Any]:
    ok = None if limit is None else value <= limit
    return {"check": name, "value": value, "limit": limit, "ok": ok}


def _listed(name: str, items: list[str]) -> dict[str, Any]:
    """A check that fails on any item found, carrying every one (a signed row may name them)."""
    return {**_check(name, len(items)), "items": items}


def _not_tested(name: str, why: str) -> dict[str, Any]:
    return {"check": name, "value": float("nan"), "limit": 0, "ok": None, "not_tested": why}


def _counted(c: Counter[str]) -> list[str]:
    return sorted(c.elements())[:EXAMPLES]


def compare_texts(
    new: str, ref: str, drawn: set[str]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The checks on two readable pages, and the differences they counted."""
    new_prose, new_numbers, new_lines = line_parts(new)
    ref_prose, ref_numbers, ref_lines = line_parts(ref)
    new_words = {w for line in new_lines for w in line}
    ref_words = {w for line in ref_lines for w in line}
    new_labels, ref_labels = joined_as(new_lines, ref_words), joined_as(ref_lines, new_words)
    new_all, ref_all = joined(new), joined(ref)
    prose_ref = [p for p in ref_prose if p not in new_all]
    prose_new = [p for p in new_prose if p not in ref_all]
    counts_ref = Counter(ref_numbers) - Counter(new_numbers)
    counts_new = Counter(new_numbers) - Counter(ref_numbers)
    # af's point labels are drawn as paths: what it drew counts as on its page.
    shown = Counter(new_labels)
    labels_ref = Counter(w for w in ref_labels if w not in drawn) - shown
    labels_new = shown - Counter(ref_labels)
    both = set(new_labels) & set(ref_labels)
    order_new, order_ref = first_order(new_labels, both), first_order(ref_labels, both)
    checks = [
        _listed(PROSE_REF, prose_ref), _listed(PROSE_NEW, prose_new),
        _listed(COUNTS_REF, sorted(counts_ref.elements())),
        _listed(COUNTS_NEW, sorted(counts_new.elements())),
        _listed(LABELS_REF, sorted(labels_ref.elements())),
        _listed(LABELS_NEW, sorted(labels_new.elements())),
        _check(ORDER, float(order_new != order_ref)),
    ]  # fmt: skip
    detail = {
        "prose_only_reference": prose_ref[:EXAMPLES], "prose_only_new": prose_new[:EXAMPLES],
        "counts_only_reference": _counted(counts_ref), "counts_only_new": _counted(counts_new),
        "labels_only_reference": _counted(labels_ref), "labels_only_new": _counted(labels_new),
        "order_reference": order_ref if order_new != order_ref else [],
        "order_new": order_new if order_new != order_ref else [],
    }  # fmt: skip
    return checks, detail


def drawn_as_paths(figures: Iterable[dict[str, Any]]) -> set[str]:
    """The words of every point label af drew on its maps (its I7 records): drawn as paths,
    so not in the PDF's text layer."""
    words: set[str] = set()
    for record in figures:
        points = [
            *record.get("map", {}).get("antigens", []),
            *record.get("map", {}).get("sera", []),
        ]
        for point in points:
            label = point.get("label")
            if label:
                words.update(unicodedata.normalize("NFKC", str(label)).translate(_SAME).split())
    return words


def slot(pair: pdfpair.Pair) -> str:
    """``page/<reference page>``; a page only af printed is ``page/new-<its page>``."""
    return f"page/{pair.ref}" if pair.ref is not None else f"page/new-{pair.new}"


def compare_pdfs(new_pdf: Path, ref_pdf: Path, drawn: set[str]) -> list[dict[str, Any]]:
    """One row per page pair: its slot, headings, checks (not yet excused) and differences."""
    new_n, ref_n = len(pdfpair.page_sizes(new_pdf)), len(pdfpair.page_sizes(ref_pdf))
    new_lines = [pdfpair.page_lines(new_pdf, n + 1) for n in range(new_n)]
    ref_lines = [pdfpair.page_lines(ref_pdf, n + 1) for n in range(ref_n)]
    heads = ([t[0] if t else "" for t in new_lines], [t[0] if t else "" for t in ref_lines])
    new_draw, ref_draw = pagedraw.read_drawings(new_pdf), pagedraw.read_drawings(ref_pdf)
    rows: list[dict[str, Any]] = []
    for pair in pdfpair.pair_pages(*heads):
        row: dict[str, Any] = {
            "slot": slot(pair), "new_page": pair.new, "reference_page": pair.ref, "how": pair.how,
            "heading": heads[1][pair.ref - 1] if pair.ref else heads[0][(pair.new or 1) - 1],
        }  # fmt: skip
        if pair.new is None or pair.ref is None:
            row["page_checks"] = [_check(ONE_SIDED, 1.0)]
            rows.append(row)
            continue
        diff = pixels.pixel_diff(new_pdf, pair.new, ref_pdf, pair.ref)
        row["pixels"] = {"blobs": diff.blobs, "box_px": diff.box, "dpi": pixels.DPI}
        draw, row["drawing"] = pagedraw.compare_drawings(
            new_draw[pair.new - 1], ref_draw[pair.ref - 1]
        )
        new_text, ref_text = read_page(new_pdf, pair.new), read_page(ref_pdf, pair.ref)
        why = [w for w in (unreadable_why(new_pdf, pair.new, new_text),
                           unreadable_why(ref_pdf, pair.ref, ref_text)) if w]  # fmt: skip
        if why:
            stop = {**_check(READABLE, 0.0, None), "ok": False, "limit": 1, "stop": "; ".join(why)}
            row["page_checks"] = [stop, *(_not_tested(n, "page text unreadable")
                                          for n in PAGE_CHECKS[2:-1]),
                                  *draw, _check(PIXELS, float(diff.blobs), None)]  # fmt: skip
            rows.append(row)
            continue
        assert new_text is not None and ref_text is not None
        checks, row["detail"] = compare_texts(new_text, ref_text, drawn)
        readable = {**_check(READABLE, 1.0, None), "ok": True, "limit": 1}
        row["page_checks"] = [readable, *checks, *draw, _check(PIXELS, float(diff.blobs), None)]
        rows.append(row)
    return rows


def page_status(checks: list[dict[str, Any]], base: str) -> str:
    """STOP when the text could not be read and no signed row says so; else ``base``."""
    readable = next((c for c in checks if c["check"] == READABLE), None)
    return STOP if readable is not None and readable["ok"] is False else base
