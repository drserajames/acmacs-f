"""Clade tables as a recorded snapshot of one acmacs-data commit (Q435, 5 Dec 2026).

The user's clade colour schemes and groups are edited in one place only, acmacs-data's
``semantic_clades.py`` and ``clades.json`` (design rule 6). af used to read them from that
working tree on the day a figure was drawn, so every rebuild of a past round was coloured by
whatever the file said that day. Sarah's ruling: rounds take their clade definitions from
acmacs-f-data; a past round names the commit it reproduces; the live round reads today's and
records which commit it read.

A snapshot is a directory holding byte copies of the files at one commit, made with
``git show <commit>:<file>`` (never from the working tree), and a ``SOURCE.json`` naming the
commit and each file's sha256. It is a record, not a second editable copy: af refuses one whose
files do not match its ``SOURCE.json``, and :func:`check` re-derives it from acmacs-data.

* A past round names a snapshot directory (``acmacs-f-data/clade-tables/<commit12>``).
* The live round names acmacs-data and a directory of its own: :func:`live` snapshots HEAD's
  commit there, and refuses while either file has uncommitted changes, since "today's" must be
  a commit for the round to say which one it read.

Every figure coloured from a snapshot records ``acmacs-data@<commit>`` (:attr:`CladeTables.label`).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from af.store.ref import ExternalInput
from af.util.artefacts import sha256_path

REPOSITORY = "acmacs-data"
SOURCE = "SOURCE.json"
SEMANTIC_CLADES = "semantic_clades.py"
CLADES_JSON = "clades.json"
VACCINES = "semantic_vaccines.py"
REQUIRED = (SEMANTIC_CLADES, CLADES_JSON)
"""The files every snapshot holds."""
OPTIONAL = (VACCINES,)
"""Files a snapshot may also hold, when made with ``vaccines=True`` (Q439 pending)."""
NAME_LENGTH = 12
"""A snapshot directory is named by the first 12 hex digits of its commit."""


class CladeTablesError(ValueError):
    """A snapshot is missing, does not match its record, or cannot be made."""


@dataclass(frozen=True)
class CladeTables:
    """A verified snapshot: its directory, the commit it records and each file's sha256."""

    directory: Path
    commit: str
    files: Mapping[str, str]

    @property
    def label(self) -> str:
        """What a figure records: ``acmacs-data@<40-hex commit>``."""
        return f"{REPOSITORY}@{self.commit}"

    def path(self, name: str) -> Path:
        if name not in self.files:
            raise CladeTablesError(f"{self.directory}: the snapshot holds no {name}")
        return self.directory / name

    def input(self, name: str) -> ExternalInput:
        """One file as a provenance input, carrying the commit as its version."""
        return ExternalInput(self.path(name), self.files[name], self.label)

    def verify(self) -> None:
        """Every recorded file still has its recorded sha256 (refused otherwise)."""
        missing = [n for n in self.files if not (self.directory / n).is_file()]
        if missing:
            raise CladeTablesError(f"{self.directory}: {', '.join(missing)} missing")
        changed = [n for n, sha in self.files.items() if sha256_path(self.directory / n) != sha]
        if changed:
            raise CladeTablesError(
                f"{self.directory}: {', '.join(changed)} no longer match {SOURCE}; a snapshot "
                f"is never edited: make a new one from an {REPOSITORY} commit"
            )


def load(directory: Path) -> CladeTables:
    """The snapshot in ``directory``, checked against its ``SOURCE.json``.

    A directory without ``SOURCE.json`` is refused. That is what stops a round from reading
    acmacs-data's working tree, whose files can change between two figures of one round.
    """
    directory = Path(directory)
    source = directory / SOURCE
    if not source.is_file():
        raise CladeTablesError(
            f"{directory} is not a clade-tables snapshot (no {SOURCE}). af reads clade tables "
            f"only from a snapshot of an {REPOSITORY} commit (Q435): name one under "
            f"acmacs-f-data/clade-tables/, or use the live form for the live round"
        )
    record = json.loads(source.read_text())
    if record.get("repository") != REPOSITORY:
        raise CladeTablesError(f"{source}: repository is not {REPOSITORY!r}")
    commit = record.get("commit")
    if not isinstance(commit, str) or len(commit) != 40:
        raise CladeTablesError(f"{source}: commit must be 40 hex digits")
    files = record.get("files")
    if not isinstance(files, dict) or not set(REQUIRED) <= set(files):
        raise CladeTablesError(f"{source}: files must name {', '.join(REQUIRED)}")
    unknown = sorted(set(files) - set(REQUIRED) - set(OPTIONAL))
    if unknown:
        raise CladeTablesError(f"{source}: unknown files {', '.join(unknown)}")
    missing = [n for n in files if not (directory / n).is_file()]
    if missing:
        raise CladeTablesError(f"{directory}: {', '.join(missing)} missing")
    tables = CladeTables(directory, commit, dict(files))
    tables.verify()
    return tables


def write(
    directory: Path, contents: Mapping[str, bytes], commit: str, commit_date: str
) -> CladeTables:
    """Write the files and their ``SOURCE.json`` into a new ``directory``; return it loaded.

    Written beside the target and renamed into place, so a half-made snapshot is never seen.
    An existing directory with the same files is kept; one with different files is refused.
    The record carries no time and no af version, so the same commit always gives the same
    bytes, and making it twice is a no-op.
    """
    if not set(REQUIRED) <= set(contents) or not set(contents) <= set(REQUIRED + OPTIONAL):
        given = ", ".join(sorted(contents))
        raise CladeTablesError(
            f"a snapshot holds {', '.join(REQUIRED)} (and optionally {', '.join(OPTIONAL)}), "
            f"given: {given}"
        )
    record = {
        "repository": REPOSITORY,
        "commit": commit,
        "commit_date": commit_date,
        "files": {name: _sha256(data) for name, data in sorted(contents.items())},
        "made_by": "af.clades.snapshot, from git show <commit>:<file>; never edited",
    }
    directory = Path(directory)
    if directory.exists():
        existing = load(directory)
        if existing.commit != commit or dict(existing.files) != record["files"]:
            raise CladeTablesError(f"{directory} already holds a different snapshot")
        return existing
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = directory.with_name(f".{directory.name}.{os.getpid()}.tmp")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    try:
        for name, data in contents.items():
            (staging / name).write_bytes(data)
        (staging / SOURCE).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        staging.rename(directory)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return load(directory)


def make(acmacs_data: Path, commit: str, into: Path, *, vaccines: bool = False) -> CladeTables:
    """Snapshot ``commit`` of ``acmacs_data`` as ``into/<commit12>``, from git, not the tree."""
    full = _git(acmacs_data, "rev-parse", "--verify", f"{commit}^{{commit}}").decode().strip()
    date = _git(acmacs_data, "show", "-s", "--format=%cI", full).decode().strip()
    names = REQUIRED + (OPTIONAL if vaccines else ())
    contents = {name: _git(acmacs_data, "show", f"{full}:{name}") for name in names}
    return write(Path(into) / full[:NAME_LENGTH], contents, full, date)


def live(acmacs_data: Path, into: Path, *, vaccines: bool = False) -> CladeTables:
    """Snapshot acmacs-data's HEAD commit for the live round; refused while a file is uncommitted.

    The live round reads today's tables, and must be able to say which commit it read: an
    uncommitted edit belongs to no commit, so it is refused rather than recorded under one.
    """
    names = REQUIRED + (OPTIONAL if vaccines else ())
    dirty = _git(acmacs_data, "status", "--porcelain", "--", *names).decode().strip()
    if dirty:
        raise CladeTablesError(
            f"{acmacs_data} has uncommitted changes to the clade tables:\n{dirty}\n"
            "commit them first: the live round records the commit it read (Q435)"
        )
    return make(acmacs_data, "HEAD", into, vaccines=vaccines)


def check(directory: Path, acmacs_data: Path) -> list[str]:
    """Problems found re-deriving the snapshot from acmacs-data (empty: a true copy)."""
    tables = load(directory)
    problems = []
    for name, sha in sorted(tables.files.items()):
        data = _git(acmacs_data, "show", f"{tables.commit}:{name}")
        if _sha256(data) != sha:
            problems.append(f"{name}: differs from {REPOSITORY} {tables.commit}:{name}")
    if Path(directory).name != tables.commit[:NAME_LENGTH]:
        problems.append(f"directory name {Path(directory).name} is not the commit's first 12")
    return problems


@dataclass(frozen=True)
class CladeTablesSource:
    """Where a config takes its clade tables from: exactly one of ``snapshot`` or ``live``.

    ``snapshot`` (a past round): a snapshot directory. ``live`` (the live round): the
    acmacs-data checkout, with ``into`` the round's own directory for the snapshot of HEAD.
    ``vaccines`` asks the live snapshot to carry ``semantic_vaccines.py`` too.
    """

    snapshot: Path | None = None
    live: Path | None = None
    into: Path | None = None
    vaccines: bool = False

    def __post_init__(self) -> None:
        if (self.snapshot is None) == (self.live is None):
            raise CladeTablesError("clade_tables: give exactly one of snapshot or live")
        if self.live is not None and self.into is None:
            raise CladeTablesError("clade_tables: live needs into (the round's snapshot directory)")
        if self.snapshot is not None and (self.into is not None or self.vaccines):
            raise CladeTablesError("clade_tables: into and vaccines go with live only")

    def resolve(self) -> CladeTables:
        """The snapshot to read. The live form snapshots HEAD once per process, so every figure
        of one run reads one commit."""
        if self.snapshot is not None:
            return load(self.snapshot)
        assert self.live is not None and self.into is not None
        key = (self.live.resolve(), self.into.resolve(), self.vaccines)
        if key not in _LIVE:
            _LIVE[key] = live(self.live, self.into, vaccines=self.vaccines)
        _LIVE[key].verify()
        return _LIVE[key]


_LIVE: dict[tuple[Path, Path, bool], CladeTables] = {}


def source_from_toml(value: Any, base: Path, where: str) -> CladeTablesSource:
    """``clade_tables = {snapshot = "..."}`` or ``{live = "...", into = "..."}``; paths relative
    to ``base`` (the config's directory), ``~`` expanded."""
    if not isinstance(value, dict):
        raise CladeTablesError(f"{where}: clade_tables is a table ({{snapshot = ...}} or "
                               "{live = ..., into = ...})")  # fmt: skip
    unknown = sorted(set(value) - {"snapshot", "live", "into", "vaccines"})
    if unknown:
        raise CladeTablesError(f"{where}: clade_tables has unknown keys {', '.join(unknown)}")
    paths = {
        k: (base / Path(value[k]).expanduser()).resolve()
        for k in ("snapshot", "live", "into")
        if k in value
    }
    vaccines = value.get("vaccines", False)
    if not isinstance(vaccines, bool):
        raise CladeTablesError(f"{where}: clade_tables.vaccines is true or false")
    return CladeTablesSource(**paths, vaccines=vaccines)


REPLACED = (
    f"af no longer reads {REPOSITORY}'s working tree (Q435): use clade_tables = {{snapshot = "
    '"<acmacs-f-data>/clade-tables/<commit12>"} for a past round, or {live = "<acmacs-data>", '
    'into = "<round>/inputs/clade-tables"} for the live round'
)
"""The message for a config that still names acmacs-data by path."""


def _sha256(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def _git(repository: Path, *args: str) -> bytes:
    result = subprocess.run(["git", "-C", str(repository), *args], capture_output=True, check=False)
    if result.returncode != 0:
        raise CladeTablesError(
            f"git {' '.join(args)} in {repository}: {result.stderr.decode().strip()}"
        )
    return result.stdout


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m af.clades.snapshot", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("make", help="snapshot one acmacs-data commit into a directory")
    m.add_argument("--acmacs-data", type=Path, required=True)
    m.add_argument("--commit", required=True)
    m.add_argument("--into", type=Path, required=True, help="the parent: clade-tables/")
    m.add_argument("--vaccines", action="store_true", help=f"carry {VACCINES} too")
    c = sub.add_parser("check", help="re-derive a snapshot from acmacs-data and compare")
    c.add_argument("snapshot", type=Path)
    c.add_argument("--acmacs-data", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "make":
            tables = make(args.acmacs_data, args.commit, args.into, vaccines=args.vaccines)
            print(f"{tables.directory}\t{tables.label}")
            return 0
        problems = check(args.snapshot, args.acmacs_data)
    except CladeTablesError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for problem in problems:
        print(problem, file=sys.stderr)
    print(f"{args.snapshot}: {'OK' if not problems else f'{len(problems)} problem(s)'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
