"""Pinned map inputs: a chart named, with its sha1, in a round's pin table rather than in the store.

Why: a round that shipped before af (made by ae or AD) is reproduced from the charts it was made
from, fetched at the versions it used. Those charts are not af chain versions, so they have no
store ref, and the only bring-up way to read one was ``layout_stand_in``, which the report treats
as not built from anything recorded (a DRAFT, under ``allow_placeholders``). A pinned input is
different: the round's pin table (one row per map folder, kept by whoever pinned the inputs) is
the one editable copy of which chart each map draws (design rule 6), the table itself is checked
against the sha256 the config names, and the chart against the sha1 its row names, when the
config is read and again when the map is built (design rule 3). Missing rows, duplicate rows and
empty paths are errors (rules 1 and 4).

The table is tab-separated with a header row; lines starting ``#`` are comments. Which columns
hold the folder, the chart path and its sha1 is configuration (``[pins]`` in ``maps.toml``), not
code (design rule 10). Chart paths in the table are relative to the configured ``root``.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from af.util.artefacts import sha256_path


class PinError(ValueError):
    """A pin table or a pinned chart does not check."""


@dataclass(frozen=True)
class PinsConfig:
    """``[pins]`` in ``maps.toml``: the round's pin table and how to read it."""

    path: Path
    sha256: str
    root: Path  # the table's chart paths are relative to this
    key: str  # column naming the map folder
    chart: str  # column holding the chart's path
    sha1: str  # column holding the chart's byte sha1


@dataclass(frozen=True)
class PinnedChart:
    """One map's pinned input, as its row of the pin table names it."""

    folder: str
    path: Path
    sha1: str
    table: Path
    table_sha256: str

    def to_json(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "sha1": self.sha1,
            "pin": {"table": str(self.table), "table_sha256": self.table_sha256,
                    "folder": self.folder},
        }  # fmt: skip


def sha1_path(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def read_table(cfg: PinsConfig) -> dict[str, dict[str, str]]:
    """The pin table's rows by folder, after checking the table's own sha256."""
    if not cfg.path.is_file():
        raise PinError(f"pin table {cfg.path} is missing")
    found = sha256_path(cfg.path)
    if found != cfg.sha256:
        raise PinError(f"pin table {cfg.path}: sha256 {found}, the config names {cfg.sha256}")
    lines = [line for line in cfg.path.read_text().splitlines() if not line.startswith("#")]
    reader = csv.DictReader(lines, delimiter="\t")
    columns = reader.fieldnames or []
    if missing := [c for c in (cfg.key, cfg.chart, cfg.sha1) if c not in columns]:
        raise PinError(f"pin table {cfg.path}: no column {', '.join(missing)} (has {columns})")
    rows: dict[str, dict[str, str]] = {}
    for row in reader:
        folder = row[cfg.key]
        if folder in rows:
            raise PinError(f"pin table {cfg.path}: folder {folder!r} has more than one row")
        rows[folder] = row
    if not rows:
        raise PinError(f"pin table {cfg.path}: no rows")
    return rows


def pinned_chart(cfg: PinsConfig, rows: dict[str, dict[str, str]], folder: str) -> PinnedChart:
    """The chart the pin table names for ``folder``, checked against its sha1 now."""
    row = rows.get(folder)
    if row is None:
        raise PinError(f"pin table {cfg.path}: no row for map folder {folder!r}")
    rel, sha1 = (row.get(cfg.chart) or "").strip(), (row.get(cfg.sha1) or "").strip().lower()
    if not rel or rel == "-":
        raise PinError(f"pin table {cfg.path}: folder {folder!r} names no chart ({cfg.chart})")
    if len(sha1) != 40 or any(c not in "0123456789abcdef" for c in sha1):
        raise PinError(f"pin table {cfg.path}: folder {folder!r}: {cfg.sha1} {sha1!r} is no sha1")
    pinned = PinnedChart(folder, cfg.root / rel, sha1, cfg.path, cfg.sha256)
    verify(pinned)
    return pinned


def verify(pinned: PinnedChart) -> None:
    """The chart's bytes are the pinned ones (called at config load and again at build)."""
    if not pinned.path.is_file():
        raise PinError(f"{pinned.folder}: pinned chart {pinned.path} is missing")
    found = sha1_path(pinned.path)
    if found != pinned.sha1:
        raise PinError(
            f"{pinned.folder}: pinned chart {pinned.path} has sha1 {found}, "
            f"its pin ({pinned.table}) is {pinned.sha1}"
        )
