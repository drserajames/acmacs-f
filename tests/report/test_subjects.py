"""A report's side-by-sides per subject (af.report.compare.subjects), on a report af builds here
from placeholder figures: two invented groups, each with geo, a tree and maps."""

from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path

import pytest

from af.report import build, placeholder
from af.report.compare import pdfpair, pixels, subjects
from af.report.config import load
from af.util.artefacts import sha256_path

T0 = dt.datetime(2026, 9, 1, 12, tzinfo=dt.UTC)
REPORT = """
[report]
id = "subjects-test"
kind = "vcm"
title = "Test consultation"
subtitle = "for a test hemisphere"
period = { first = "2026-01", last = "2026-02" }
data_cutoff = 2026-02-20
meeting = { start = 2026-02-23, end = 2026-02-26 }

[figures]
allow_placeholders = true
"""
GROUP = """
[[sections]]
group = "Subtype GROUP"
kind = "geo"
title = "GROUP geographic data"
slots = ["geo/SLUG"]
grid = [1, 2]
intro = "Words before the geo pages."

[[sections]]
group = "Subtype GROUP"
kind = "trees"
title = "GROUP tree"
slots = ["tree/SLUG/report"]

[[sections]]
group = "Subtype GROUP"
kind = "maps"
title = "GROUP maps"
grid = [2, 1]
slots = ["map/SLUG-one", "map/SLUG-two"]
windows = [{ name = "all", title = "" }]
"""

needs_tools = [
    pytest.mark.tool(build.LATEX),
    pytest.mark.tool(pixels.PDFTOPPM),
    pytest.mark.tool(pdfpair.PDFTOTEXT),
    pytest.mark.tool(subjects.PDFINFO),
]


def _report(tmp: Path) -> tuple[Path, Path]:
    """A built report (config, report folder) with groups "Subtype Q" and "Subtype R"."""
    cfg = tmp / "report.toml"
    body = GROUP.replace("GROUP", "Q").replace("SLUG", "q") + GROUP.replace("GROUP", "R").replace(
        "SLUG", "r"
    )
    cfg.write_text(REPORT + body)
    figs = tmp / "figs"
    for slot in load(cfg).all_slots():
        placeholder.make(figs, slot, slot, T0)
    out = tmp / "report"
    build.build(cfg, figs, out)
    return cfg, out


def _config(tmp: Path, report_cfg: Path, ref: Path, metrics: str = "") -> Path:
    path = tmp / "sidebyside.toml"
    path.write_text(
        f'report = "{report_cfg}"\nnew_label = "NEWSIDE"\n'
        f'[reference]\npdf = "{ref}"\nsha256 = "{sha256_path(ref)}"\nlabel = "REFSIDE"\n' + metrics
    )
    return path


def _reference(tmp: Path, report_dir: Path) -> Path:
    ref = tmp / "ref.pdf"
    shutil.copyfile(next(report_dir.glob("*.pdf")), ref)
    return ref


def _metrics_json(tmp: Path) -> Path:
    path = tmp / "metrics.json"
    row = {
        "what": "invented tree",
        "dataset": "q",
        "version": "v1",
        "leaves": 1200,
        "shared_with_shipped": 1100,
        "share_of_shipped_held": 0.9,
        "rf_normalised_by_k": {"1": 0.25},
        "recovery_of_shipped_groups_by_k": {"1": 0.5},
        "large_split_transfer_min": 0.99,
        "clade_label_agreement_normalised_spelling": 0.8,
    }
    path.write_text(json.dumps({"subtype": "q", "round": "test", "af_trees": [row]}))
    return path


@pytest.mark.parametrize("_", [None], ids=["end-to-end"])
@needs_tools[0]
@needs_tools[1]
@needs_tools[2]
@needs_tools[3]
def test_every_subject_and_group_from_one_measurement(tmp_path: Path, _: None) -> None:
    cfg, report = _report(tmp_path)
    ref = _reference(tmp_path, report)
    metrics = _metrics_json(tmp_path)
    side = _config(
        tmp_path,
        cfg,
        ref,
        f'[[tree_metrics]]\ngroup = "Subtype Q"\njson = "{metrics}"\nclade_agreement = false\n'
        'caveat = "an invented caveat"\n',
    )
    out = subjects.run(side, report, tmp_path / "sbs")
    record = json.loads(next(report.glob("*.build.json")).read_text())
    assert out.name == record["output"]["sha256"][:8]
    index = json.loads((out / "INDEX.json").read_text())
    names = {f["name"] for f in index["files"]}
    assert names == {
        "full",
        "geo",
        "trees",
        "maps",
        "geo-subtype-q",
        "geo-subtype-r",
        "trees-subtype-q",
        "trees-subtype-r",
        "maps-subtype-q",
        "maps-subtype-r",
    }
    # the index says what was compared and by which code, not just each file
    assert index["report"]["sha256"] == record["output"]["sha256"]
    assert index["report"]["built_by_af"] == record["af"]
    assert index["made_by_af"]["version"]
    assert index["reference"]["sha256"] == sha256_path(ref)
    assert "<kind>-<group>.pdf" in index["names"]
    for f in index["files"]:
        assert sha256_path(out / f["pdf"]) == f["sha256"]
        assert len(pdfpair.page_sizes(out / f["pdf"])) == f["pages"]
    # a geo group: its intro page and its two month pages, nothing else
    geo_q = json.loads((out / "geo-subtype-q.json").read_text())
    pages = geo_q["document"]["report_pages"]
    first_geo = build.figure_pages(next((report / "build").glob("*.aux")))["fig:geo-q-2026-01"]
    assert pages[0] == first_geo - 1 and first_geo in pages
    # the same page has the same numbers in every document that holds it
    full = {
        (r["new"], r["reference"]): r for r in json.loads((out / "full.json").read_text())["pairs"]
    }
    for row in geo_q["pairs"]:
        assert full[(row["new"], row["reference"])] == row
    # cover and contents are in full only
    assert all(
        1 not in json.loads((out / f"{n}.json").read_text())["document"]["report_pages"]
        for n in names - {"full"}
    )
    # the metrics page: in front of the trees of its group, and the column the config hides
    trees_q, trees_r = (json.loads((out / f"trees-subtype-{g}.json").read_text()) for g in "qr")
    assert trees_q["document"]["metrics"] == [str(metrics)]
    assert trees_r["document"]["metrics"] == []
    by_name = {f["name"]: f for f in index["files"]}
    assert by_name["trees-subtype-q"]["pages"] == by_name["trees-subtype-r"]["pages"] + 1
    page2 = " ".join(pdfpair.page_lines(out / "trees-subtype-q.pdf", 2))
    assert "invented tree" in page2 and "not shown (see below)" in page2
    assert "an invented caveat" in page2 and "test, af against" in page2
    # never overwritten
    with pytest.raises(subjects.SubjectsError, match="never overwritten"):
        subjects.run(side, report, tmp_path / "sbs")


@needs_tools[0]
def test_refusals(tmp_path: Path) -> None:
    cfg, report = _report(tmp_path)
    ref = _reference(tmp_path, report)
    side = _config(tmp_path, cfg, ref)
    with pytest.raises(FileNotFoundError):
        subjects.run(tmp_path / "absent.toml", report, tmp_path / "o")
    text = side.read_text()
    side.write_text(text.replace(sha256_path(ref), "0" * 64))
    with pytest.raises(subjects.SubjectsError, match="sha256 is not the config's"):
        subjects.run(side, report, tmp_path / "o")
    side.write_text(
        text + '[[tree_metrics]]\ngroup = "No such group"\njson = "x.json"\n'
        "clade_agreement = true\n"
    )
    with pytest.raises(subjects.SubjectsError, match="in no report.toml section"):
        subjects.run(side, report, tmp_path / "o")
    side.write_text(text)
    aux = next((report / "build").glob("*.aux"))
    good = aux.read_text()
    aux.write_text("\n".join(line for line in good.splitlines() if "fig:map-r-two" not in line))
    with pytest.raises(subjects.SubjectsError, match="no page in the .aux"):
        subjects.run(side, report, tmp_path / "o")
    aux.write_text(good)
    pdf = next(report.glob("*.pdf"))
    pdf.write_bytes(pdf.read_bytes() + b"\n%changed\n")
    with pytest.raises(subjects.SubjectsError, match="is not the build record's"):
        subjects.run(side, report, tmp_path / "o")


def test_slug_and_document_names() -> None:
    assert subjects.slug("B/Victoria") == "b-victoria"
    assert subjects.slug("A(H1N1)pdm09") == "a-h1n1-pdm09"
    place = {
        3: subjects.Placement("geo", "Subtype Q"),
        4: subjects.Placement("geo", "Subtype Q"),
        5: subjects.Placement("trees", ""),
    }
    assert subjects.documents(place) == {"geo": {3, 4}, "geo-subtype-q": {3, 4}, "trees": {5}}
