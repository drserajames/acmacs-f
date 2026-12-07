"""Rows name the files they compared; both whole counts travel with a drawing difference;
compare.run's exit status separates differences found (1) from an error (2)."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from af.report.compare import pagedraw, run


def test_every_row_names_the_files_it_compared_as_they_were(tmp_path: Path) -> None:
    (tmp_path / "ref").mkdir()
    fig = tmp_path / "invented.i7.json"
    fig.write_text("{}")
    (tmp_path / "ref" / "map.invented.i7.json").write_text('{"x": 1}')
    new_pdf, ref_pdf = tmp_path / "new.pdf", tmp_path / "ref.pdf"
    new_pdf.write_bytes(b"new")
    ref_pdf.write_bytes(b"ref")
    manifest = {"figures": [{"slot": "map/invented", "i7": str(fig)},
                            {"slot": "tree/invented", "i7": str(fig)}]}  # fmt: skip
    slots = ["map/invented", run.table_slot("map/invented"), "tree/invented", "page/3", "stat/x"]
    rows: list[dict[str, Any]] = [{"slot": slot} for slot in slots]
    cache: dict[Path, dict[str, object]] = {}
    run.stamp_rows(rows, manifest, tmp_path / "ref", (new_pdf, ref_pdf), cache)
    map_row, table, tree, page, stat = rows
    assert map_row["compared"] == table["compared"]
    assert map_row["compared"]["new"]["sha256"] == hashlib.sha256(b"{}").hexdigest()
    assert map_row["compared"]["new"]["path"] == str(fig.resolve())
    assert map_row["compared"]["new"]["mtime"].endswith("+00:00")
    assert tree["compared"]["reference"] is None  # no reference I7 for this slot
    assert page["compared"]["new"]["sha256"] == hashlib.sha256(b"new").hexdigest()
    assert page["compared"]["reference"]["sha256"] == hashlib.sha256(b"ref").hexdigest()
    assert "compared" not in stat  # stat rows are stamped by main, which has their paths
    assert len(cache) == 4  # the shared figure file hashed once


def test_a_drawing_difference_carries_both_whole_counts() -> None:
    new = pagedraw.Drawing(Counter({"#cccccc": 18493, "#ff0000": 2}), Counter(), None)
    ref = pagedraw.Drawing(Counter({"#cccccc": 18631}), Counter({"0.27": 4}), None)
    checks, _ = pagedraw.compare_drawings(new, ref)
    by = {c["check"]: c for c in checks}
    assert by[pagedraw.FILLS_REF]["items"] == ["#cccccc x138"]  # unchanged: [[expected]] match it
    assert by[pagedraw.FILLS_REF]["counts"] == {"#cccccc": {"reference": 18631, "new": 18493}}
    assert by[pagedraw.FILLS_NEW]["counts"] == {"#ff0000": {"reference": 0, "new": 2}}
    assert by[pagedraw.STROKES_REF]["counts"] == {"0.27": {"reference": 4, "new": 0}}
    row = {"slot": "page/3", "reference_page": 3, "new_page": 3, "heading": "Invented",
           "status": "FAIL", "page_checks": [by[pagedraw.FILLS_REF]], "detail": {}}  # fmt: skip
    _, notes = run._page_lines([row])
    assert notes == [f"- page/3 / {pagedraw.FILLS_REF}: "
                     "['#cccccc x138 (reference 18,631, new 18,493)']"]  # fmt: skip


def test_differences_exit_1_and_an_error_exits_2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run, "main", lambda argv=None: 1)
    assert run.cli([]) == 1

    def broken(argv: list[str] | None = None) -> int:
        raise ValueError("an invented failure")

    monkeypatch.setattr(run, "main", broken)
    assert run.cli([]) == 2
    with pytest.raises(SystemExit) as usage:
        monkeypatch.undo()
        run.cli(["--no-such-option"])
    assert usage.value.code == 2
