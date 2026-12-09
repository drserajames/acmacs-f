"""Every report's side-by-sides against the reference it reproduces: whole, and per subject.

A report reproducing a shipped one is checked by eye page by page, and the pages a reviewer looks
at are those of one subject: the geographic maps, the antigenic maps or the trees. This writes
the whole report beside the reference and then one document per subject and per subject and
group (a section ``group`` in report.toml, normally a subtype), from ONE pairing and ONE
measurement of each page pair (:func:`af.report.compare.pdfpair.measure`). So two documents
never disagree on a page's numbers, and no page list is written by hand.

Which pages are a subject's comes from the report's own build:

- every placed figure's physical page is in the LaTeX ``.aux`` (``\\zlabel``, read by
  :func:`af.report.build.figure_pages` under :func:`af.report.build._label`);
- each slot's section, hence its ``kind`` (``geo``, ``trees``, ``maps``) and ``group``, is in
  report.toml;
- a page with no figure (a section's intro, a divider) belongs to the section whose figures
  follow it; pages before the report's first contents entry (cover, contents) and after the last
  figure page are in ``full`` only. The first contents entry's page is its hyperref destination
  in the PDF (``pdfinfo -dests``), a physical page.

Reference pages are paired by heading (:func:`af.report.compare.pdfpair.pair_pages`). A
reference page with no partner is in ``full`` and counted in INDEX.json, never put in a subject.

Names, fixed (also written into INDEX.json)::

    <out>/<sha8>/full.pdf                 the whole report
    <out>/<sha8>/<kind>.pdf               one subject: geo, trees, maps (a section kind)
    <out>/<sha8>/<kind>-<group>.pdf       one subject, one group ("B/Victoria" -> b-victoria)
    <out>/<sha8>/<name>.json              each document's record, beside it
    <out>/<sha8>/INDEX.json               every file, with the report and reference it compared

``<sha8>`` is the first 8 hex digits of the report PDF's sha256, so a new build writes a new
folder and never overwrites an old one (an existing folder is refused).

Tree subjects may carry a metrics page in front of the sheets: a table of tree-comparability
numbers from JSON files named in the config, each JSON with ``subtype``, ``round`` and a list
``af_trees`` of ``{what, dataset, version, leaves, shared_with_shipped, share_of_shipped_held,
rf_normalised_by_k: {"1": ...}, recovery_of_shipped_groups_by_k: {"1": ...},
large_split_transfer_min}`` (``large_splits_in_shipped`` and
``clade_label_agreement_normalised_spelling`` optional). Whether the clade agreement is shown,
and any caveat, is the config's to say per group, not this code's.

    python -m af.report.compare.subjects ROUND/config/sidebyside.toml \\
        --report-dir ROUND/report --out ROUND/sidebyside

Config (``sidebyside.toml``, a file of its own: report.toml is only read)::

    report = "report.toml"                # the report's config, for each slot's section
    new_label = "af (Track V)"
    [reference]
    pdf = "/abs/path/shipped.pdf"
    sha256 = "<64 hex>"                   # refused if the file differs
    label = "shipped VCM v2"
    [[tree_metrics]]                      # optional, any number
    group = "H3N2"                        # a section group in report.toml
    json = "/abs/path/metrics.json"
    clade_agreement = false               # print the clade agreement column for this group?
    caveat = "words printed under the table"

Refused, never guessed: a missing config; a reference whose sha256 differs; a report PDF whose
sha256 is not the build record's; a placed figure with no page in the ``.aux``; a subject with
no pages; a metrics group that is in no section. Report only: nothing here is a gate.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from af.report import build
from af.report import config as report_config
from af.report.build import af_source, tex_escape
from af.report.compare import pdfpair
from af.report.compare.pages import text_block
from af.util.artefacts import sha256_path
from af.util.config import load_config

PDFINFO = "pdfinfo"
FULL = "full"
NAMES = (
    "<sha8>/full.pdf: the whole report; <sha8>/<kind>.pdf: one subject (a section kind); "
    "<sha8>/<kind>-<group>.pdf: one subject, one section group; <sha8>/<name>.json: each "
    "document's record; <sha8>/INDEX.json: this index. <sha8> = the report PDF's sha256[:8]."
)


class SubjectsError(RuntimeError):
    """The side-by-sides could not be made."""


@dataclass(frozen=True)
class Reference:
    pdf: Path
    sha256: str
    label: str


@dataclass(frozen=True)
class TreeMetrics:
    group: str
    json: Path
    clade_agreement: bool
    caveat: str = ""


@dataclass(frozen=True)
class SideBySide:
    report: Path
    new_label: str
    reference: Reference
    tree_metrics: list[TreeMetrics] = field(default_factory=list)


@dataclass(frozen=True)
class Placement:
    """A report page's subject: its section ``kind`` and ``group`` (None: ``full`` only)."""

    kind: str
    group: str


def slug(text: str) -> str:
    """A group's file-name form: lower case, runs of other characters as one hyphen."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def section_slots(cfg: report_config.ReportConfig) -> list[tuple[report_config.Section, str]]:
    """Every (section, slot) the report embeds, in page order (blank cells left out)."""
    out: list[tuple[report_config.Section, str]] = []
    for section in cfg.sections:
        if section.kind == "trees":
            out += [(section, slot) for slot in section.slots]
            continue
        for _, cells in section.pages(cfg.months()):
            out += [(section, c) for c in cells if c is not None and c != report_config.SPAN]
    return out


def build_record(report_dir: Path) -> tuple[Path, dict[str, Any]]:
    """The report's one build record (``*.build.json``) and its parsed content."""
    found = sorted(report_dir.glob("*.build.json"))
    if len(found) != 1:
        raise SubjectsError(f"{report_dir}: expected one *.build.json, found {len(found)}")
    return found[0], json.loads(found[0].read_text())


def report_pdf(report_dir: Path, record: dict[str, Any]) -> Path:
    """The report PDF the build record names, refused unless its sha256 is the recorded one."""
    pdf = report_dir / record["output"]["pdf"]
    if not pdf.is_file():
        raise SubjectsError(f"{pdf}: the build record's report PDF is missing")
    sha = sha256_path(pdf)
    if sha != record["output"]["sha256"]:
        raise SubjectsError(
            f"{pdf}: sha256 {sha[:12]} is not the build record's {record['output']['sha256'][:12]}"
            " (the PDF was rebuilt or replaced after this record)"
        )
    return pdf


def one_file(folder: Path, pattern: str) -> Path:
    found = sorted(folder.glob(pattern))
    if len(found) != 1:
        raise SubjectsError(f"{folder}: expected one {pattern}, found {len(found)}")
    return found[0]


def content_start(aux: Path, pdf: Path) -> int:
    """Physical page of the report's first contents entry: its hyperref destination."""
    match = re.search(
        r"\\contentsline\s*\{[a-z]*section\}\{.*?\}\{[^}]*\}\{([^}]+)\}", aux.read_text()
    )
    if not match:
        raise SubjectsError(f"{aux}: no contents entry; cannot tell the report's first section")
    if shutil.which(PDFINFO) is None:
        raise SubjectsError(f"{PDFINFO} (poppler) is not installed")
    run = subprocess.run([PDFINFO, "-dests", str(pdf)], capture_output=True, text=True)
    if run.returncode != 0:
        raise SubjectsError(f"{pdf}: {PDFINFO} -dests failed: {run.stderr.strip()}")
    anchor = match.group(1)
    for line in run.stdout.splitlines():
        fields = line.split()
        if fields and fields[0].isdigit() and line.rstrip().endswith(f'"{anchor}"'):
            return int(fields[0])
    raise SubjectsError(f"{pdf}: no destination {anchor!r} (the first contents entry)")


def placements(
    cfg: report_config.ReportConfig, slots: list[str], fig_pages: dict[str, int], first: int
) -> dict[int, Placement]:
    """Each report page's subject. ``slots`` are the build record's placed figures."""
    section_of = {slot: section for section, slot in section_slots(cfg)}
    missing = [s for s in slots if build._label(s) not in fig_pages]
    if missing:
        raise SubjectsError(
            f"{len(missing)} placed figure(s) have no page in the .aux: {missing[:5]}"
        )
    unknown = [s for s in slots if s not in section_of]
    if unknown:
        raise SubjectsError(
            f"{len(unknown)} placed figure(s) are in no report.toml section: {unknown[:5]}"
        )
    # each section's figure pages, in report order
    spans: list[tuple[report_config.Section, int, int]] = []
    for section in cfg.sections:
        pages = [fig_pages[build._label(s)] for s in slots if section_of[s] is section]
        if pages:
            spans.append((section, min(pages), max(pages)))
    out: dict[int, Placement] = {}
    previous_last = first - 1
    for section, lo, hi in spans:
        if lo <= previous_last:
            raise SubjectsError(
                f"section {section.title!r} starts on page {lo}, inside the one before"
            )
        for page in range(previous_last + 1, hi + 1):
            out[page] = Placement(section.kind, section.group)
        previous_last = hi
    return out


def metrics_rows(path: Path) -> tuple[str, str, list[dict[str, Any]]]:
    """A tree-comparability JSON's subtype, round and af-tree rows, every needed key checked."""
    data = json.loads(path.read_text())
    need = (
        "what",
        "dataset",
        "version",
        "leaves",
        "shared_with_shipped",
        "share_of_shipped_held",
        "rf_normalised_by_k",
        "recovery_of_shipped_groups_by_k",
        "large_split_transfer_min",
    )
    rows = data.get("af_trees")
    if not isinstance(rows, list) or not rows:
        raise SubjectsError(f"{path}: no af_trees rows")
    for row in rows:
        absent = [k for k in need if k not in row]
        if absent:
            raise SubjectsError(f"{path}: an af_trees row lacks {absent}")
    return str(data.get("subtype", "")), str(data.get("round", "")), rows


def metrics_page(entries: list[TreeMetrics]) -> str:
    """The metrics table page (TeX body) for ``entries``.

    The general reading notes are af's; anything about one group's names (why its clade
    agreement reads low, or why it is hidden) is that group's ``caveat`` in the config.
    """
    head = (
        r"\begin{tabular}{llrrrrrrl}\hline Subtype & af tree & leaves & shared & overlap & "
        r"RF $k{=}1$ & recovery $k{=}1$ & worst group & clade agreement \\ \hline"
    )
    lines, caveats, large, rounds = [head], [], [], []
    for entry in entries:
        subtype, round_, rows = metrics_rows(entry.json)
        rounds.append(round_)
        hidden = "not shown (see below)" if entry.caveat else "not shown"
        for t in rows:
            clade = t.get("clade_label_agreement_normalised_spelling")
            cl = f"{clade:.4f}" if entry.clade_agreement and clade is not None else hidden
            lines.append(
                rf"{tex_escape(subtype)} & {tex_escape(str(t['what']))} & {t['leaves']:,} & "
                rf"{t['shared_with_shipped']:,} & {t['share_of_shipped_held']:.4f} & "
                rf"{t['rf_normalised_by_k']['1']:.4f} & "
                rf"{t['recovery_of_shipped_groups_by_k']['1']:.4f} & "
                rf"{t['large_split_transfer_min']:.4f} & {cl} \\"
            )
        if rows[0].get("large_splits_in_shipped") is not None:
            large.append(f"{rows[0]['large_splits_in_shipped']} in {subtype}")
        if entry.caveat:
            caveats.append(rf"\textbf{{{tex_escape(entry.group)}}}: {tex_escape(entry.caveat)}")
    lines.append(r"\hline\end{tabular}")
    where = ", ".join(dict.fromkeys(r for r in rounds if r))
    reading = (
        r"\textbf{Reading these.} Overlap: the share of the reference tree's leaves af also "
        r"holds; the rest af does not have, or holds twice. RF: the Robinson--Foulds distance, "
        r"normalised, over groups of at least $k{=}1$ leaf (lower is closer). Recovery: the share "
        r"of the reference's groups af reproduces exactly. Worst group: the lowest transfer score "
        r"among the reference tree's large groups (1.0 is identical)"
        + (f"; it has {tex_escape(', '.join(large))}." if large else ".")
    )
    clade_note = (
        r"\textbf{Clade agreement carries a caveat, and is not a tree measure.} It compares the "
        r"names two pipelines print, so a nomenclature version difference reads as disagreement. "
        r"It is shown only where the config says so."
    )
    body = [
        r"{\large\bfseries How comparable are the trees? "
        + (tex_escape(where) + ", " if where else "")
        + "af against the reference tree}",
        "Measured on the leaves the two trees share. Report only: no gate. Sources: "
        + tex_escape("; ".join(f"{e.json} ({sha256_path(e.json)[:12]})" for e in entries)),
        r"\medskip" + "\n".join(lines),
        r"\medskip " + reading,
        clade_note,
        *caveats,
    ]
    return text_block(760.0, body, r"\small")


def documents(place: dict[int, Placement]) -> dict[str, set[int]]:
    """Document name -> the report pages it holds (``full`` is every page, added later)."""
    out: dict[str, set[int]] = {}
    for page, p in place.items():
        out.setdefault(p.kind, set()).add(page)
        if p.group:
            out.setdefault(f"{p.kind}-{slug(p.group)}", set()).add(page)
    return out


def run(cfg_path: Path, report_dir: Path, out_root: Path) -> Path:
    """Write every document; returns the folder written."""
    cfg = load_config(cfg_path, SideBySide)
    ref = cfg.reference
    if not ref.pdf.is_file():
        raise SubjectsError(f"reference {ref.pdf} is missing")
    if sha256_path(ref.pdf) != ref.sha256:
        raise SubjectsError(f"reference {ref.pdf}: sha256 is not the config's {ref.sha256[:12]}")
    rcfg = report_config.load(cfg.report)
    record_path, record = build_record(report_dir)
    pdf = report_pdf(report_dir, record)
    aux = one_file(report_dir / "build", "*.aux")
    slots = [f["slot"] for f in record["figures"]]
    place = placements(rcfg, slots, build.figure_pages(aux), content_start(aux, pdf))
    groups = {s.group for s in rcfg.sections}
    stray = sorted({e.group for e in cfg.tree_metrics} - groups)
    if stray:
        raise SubjectsError(f"tree_metrics groups in no report.toml section: {stray}")
    docs = documents(place)
    empty = sorted({s.kind for s in rcfg.sections} - set(docs))
    if empty:
        raise SubjectsError(f"subject(s) with no pages: {empty}")
    out = out_root / record["output"]["sha256"][:8]
    if out.exists():
        raise SubjectsError(f"{out} exists: a report build's side-by-sides are never overwritten")
    m = pdfpair.measure(pdf, ref.pdf)
    sides = (cfg.new_label, ref.label)
    work = out.with_name(out.name + ".partial")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    files: list[dict[str, Any]] = []
    for name, pages in [(FULL, None), *sorted(docs.items())]:
        chosen = [x for x in m.measured if pages is None or (x.pair.new in pages)]
        if not chosen:
            raise SubjectsError(f"{name}: no page pairs")
        kind, _, group_slug = name.partition("-")
        front: tuple[str, ...] = ()
        entries = [
            e
            for e in cfg.tree_metrics
            if kind == "trees" and (not group_slug or slug(e.group) == group_slug)
        ]
        if entries:
            front = (metrics_page(entries),)
        title = "Report side by side" if name == FULL else f"Report side by side: {name}"
        n = pdfpair.typeset(m, chosen, sides, work / f"{name}.pdf", title=title, front=front)
        rec = pdfpair.record(m, chosen, sides)
        rec["document"] = {
            "name": name,
            "report_pages": sorted(pages) if pages else "all",
            "metrics": [str(e.json) for e in entries],
        }
        (work / f"{name}.json").write_text(json.dumps(rec, indent=1) + "\n")
        files.append(
            {
                "name": name,
                "subject": kind if name != FULL else None,
                "group": group_slug or None,
                "pdf": f"{name}.pdf",
                "pages": n,
                "bytes": (work / f"{name}.pdf").stat().st_size,
                "sha256": sha256_path(work / f"{name}.pdf"),
                "counts": rec["counts"],
            }
        )
    unpaired = [x.row for x in m.measured if x.pair.new is None]
    index = {
        "kind": "report side-by-sides (report only, not a gate)",
        "names": NAMES,
        "report": {
            "pdf": str(pdf),
            "sha256": record["output"]["sha256"],
            "pages": record["output"]["pages"],
            "build_record": str(record_path),
            "built_by_af": record.get("af"),
        },
        "reference": dataclasses.asdict(ref) | {"pdf": str(ref.pdf)},
        "made_by_af": af_source(),
        "config": {"path": str(cfg_path), "sha256": sha256_path(cfg_path)},
        "reference_pages_unpaired": len(unpaired),
        "files": files,
    }
    (work / "INDEX.json").write_text(json.dumps(index, indent=1, default=str) + "\n")
    work.rename(out)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config", type=Path, help="the round's sidebyside.toml")
    parser.add_argument("--report-dir", type=Path, required=True, help="the built report's folder")
    parser.add_argument("--out", type=Path, required=True, help="where <sha8>/ is written")
    args = parser.parse_args(argv)
    out = run(args.config, args.report_dir, args.out)
    index = json.loads((out / "INDEX.json").read_text())
    for f in index["files"]:
        print(f"{out / f['pdf']}  {f['pages']} pp  {f['counts']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
