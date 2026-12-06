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
  commit there. Uncommitted edits to the files are taken as they are and recorded as such
  (Sarah, Q438 b: "sometimes I want to play with colors without committing"): the snapshot
  names HEAD, lists the edited files and is labelled with a hash of their content.

The snapshot holds the vaccine list too (Q439). Every figure coloured from a snapshot records
:attr:`CladeTables.label`: ``acmacs-data@<commit>``, or ``acmacs-data@<commit>+uncommitted.<hash>``.
Live rounds will read acmacs-f-data, not acmacs-data, after the switch-over (Sarah, Q438).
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

_HEX = "0123456789abcdef"
REPOSITORY = "acmacs-data"
SOURCE = "SOURCE.json"
SEMANTIC_CLADES = "semantic_clades.py"
CLADES_JSON = "clades.json"
VACCINES = "semantic_vaccines.py"
REQUIRED = (SEMANTIC_CLADES, CLADES_JSON, VACCINES)
"""The files every snapshot holds (the vaccine list: Sarah, Q439)."""
NAME_LENGTH = 12
"""A snapshot directory is named by the first 12 hex digits of its commit (and, with
uncommitted edits, ``+`` and the first 12 of their hash)."""


class CladeTablesError(ValueError):
    """A snapshot is missing, does not match its record, or cannot be made."""


@dataclass(frozen=True)
class CladeTables:
    """A verified snapshot: its directory, the commit it records and each file's sha256."""

    directory: Path
    commit: str
    files: Mapping[str, str]
    uncommitted: tuple[str, ...] = ()
    """Files taken from the working tree, edited on top of ``commit`` (Q438 b)."""

    @property
    def edits(self) -> str:
        """A hash of the uncommitted files' content ('' when there are none)."""
        return _edits_hash({n: self.files[n] for n in self.uncommitted})

    @property
    def label(self) -> str:
        """What a figure records: ``acmacs-data@<40-hex commit>``, plus
        ``+uncommitted.<hash>`` when files were edited on top of it."""
        suffix = f"+uncommitted.{self.edits[:NAME_LENGTH]}" if self.uncommitted else ""
        return f"{REPOSITORY}@{self.commit}{suffix}"

    @property
    def name(self) -> str:
        """The directory name the snapshot is made under."""
        base = self.commit[:NAME_LENGTH]
        return f"{base}+{self.edits[:NAME_LENGTH]}" if self.uncommitted else base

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
    if not isinstance(commit, str) or len(commit) != 40 or not set(commit) <= set(_HEX):
        raise CladeTablesError(f"{source}: commit must be 40 hex digits")
    files = record.get("files")
    if not isinstance(files, dict) or not set(REQUIRED) <= set(files):
        raise CladeTablesError(f"{source}: files must name {', '.join(REQUIRED)}")
    unknown = sorted(set(files) - set(REQUIRED))
    if unknown:
        raise CladeTablesError(f"{source}: unknown files {', '.join(unknown)}")
    uncommitted = record.get("uncommitted", [])
    if not isinstance(uncommitted, list) or not set(uncommitted) <= set(files):
        raise CladeTablesError(f"{source}: uncommitted must list some of its files")
    missing = [n for n in files if not (directory / n).is_file()]
    if missing:
        raise CladeTablesError(f"{directory}: {', '.join(missing)} missing")
    tables = CladeTables(directory, commit, dict(files), tuple(sorted(uncommitted)))
    tables.verify()
    return tables


def write(
    directory: Path,
    contents: Mapping[str, bytes],
    commit: str,
    commit_date: str,
    *,
    uncommitted: Sequence[str] = (),
) -> CladeTables:
    """Write the files and their ``SOURCE.json`` into a new ``directory``; return it loaded.

    Written beside the target and renamed into place, so a half-made snapshot is never seen.
    An existing directory with the same files is kept; one with different files is refused.
    The record carries no time and no af version, so the same commit always gives the same
    bytes, and making it twice is a no-op. ``uncommitted`` names the files taken from the
    working tree rather than the commit (the live round only, Q438 b).
    """
    if set(contents) != set(REQUIRED):
        given = ", ".join(sorted(contents))
        raise CladeTablesError(f"a snapshot holds {', '.join(REQUIRED)}, given: {given}")
    if not set(uncommitted) <= set(contents):
        raise CladeTablesError(f"uncommitted names files the snapshot lacks: {uncommitted}")
    record: dict[str, Any] = {
        "repository": REPOSITORY,
        "commit": commit,
        "commit_date": commit_date,
        "files": {name: _sha256(data) for name, data in sorted(contents.items())},
        "made_by": "af.clades.snapshot, from git show <commit>:<file>; never edited",
    }
    if uncommitted:
        record["uncommitted"] = sorted(uncommitted)
        record["made_by"] = (
            "af.clades.snapshot: the files named in uncommitted from the working tree (edited "
            "on top of commit, Q438 b), the rest from git show <commit>:<file>; never edited"
        )
    directory = Path(directory)
    wanted = (commit, record["files"], tuple(sorted(uncommitted)))
    if directory.exists():
        return _same(directory, wanted)
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = directory.with_name(f".{directory.name}.{os.getpid()}.tmp")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    try:
        for name, data in contents.items():
            (staging / name).write_bytes(data)
        (staging / SOURCE).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        try:
            staging.rename(directory)
        except OSError:
            if not directory.exists():
                raise
            # another process made it between our check and our rename (every process of a
            # live run snapshots the same commit): theirs stands if it is the same snapshot
            shutil.rmtree(staging, ignore_errors=True)
            return _same(directory, wanted)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return load(directory)


def _same(directory: Path, wanted: tuple[str, Mapping[str, str], tuple[str, ...]]) -> CladeTables:
    """The existing snapshot in ``directory``, refused unless it is the one being made."""
    existing = load(directory)
    if (existing.commit, dict(existing.files), existing.uncommitted) != wanted:
        raise CladeTablesError(f"{directory} already holds a different snapshot")
    return existing


def make(acmacs_data: Path, commit: str, into: Path) -> CladeTables:
    """Snapshot ``commit`` of ``acmacs_data`` as ``into/<commit12>``, from git, not the tree."""
    full, date = _commit(acmacs_data, commit)
    contents = {name: _git(acmacs_data, "show", f"{full}:{name}") for name in REQUIRED}
    return write(Path(into) / full[:NAME_LENGTH], contents, full, date)


def live(acmacs_data: Path, into: Path) -> CladeTables:
    """Snapshot acmacs-data's HEAD for the live round, with any uncommitted edits (Q438 b).

    A file whose working-tree bytes differ from HEAD's is taken from the working tree and listed
    as uncommitted; the snapshot is then ``into/<commit12>+<edits12>`` and its label says so,
    so figures drawn from two different sets of edits name two different sources and the
    report refuses to mix them. A file deleted from the working tree is refused.
    """
    full, date = _commit(acmacs_data, "HEAD")
    contents: dict[str, bytes] = {}
    uncommitted: list[str] = []
    for name in REQUIRED:
        committed = _git(acmacs_data, "show", f"{full}:{name}")
        path = Path(acmacs_data) / name
        if not path.is_file():
            raise CladeTablesError(f"{path} is missing from the working tree")
        working = path.read_bytes()
        contents[name] = working
        if working != committed:
            uncommitted.append(name)
    if not uncommitted:
        return write(Path(into) / full[:NAME_LENGTH], contents, full, date)
    shas = {n: _sha256(contents[n]) for n in uncommitted}
    name = f"{full[:NAME_LENGTH]}+{_edits_hash(shas)[:NAME_LENGTH]}"
    print(
        f"note: clade tables taken with uncommitted edits to {', '.join(uncommitted)} on top of "
        f"{REPOSITORY} {full[:NAME_LENGTH]} (recorded as such, Q438 b)",
        file=sys.stderr,
    )
    return write(Path(into) / name, contents, full, date, uncommitted=uncommitted)


def check(directory: Path, acmacs_data: Path) -> list[str]:
    """Problems found re-deriving the snapshot from acmacs-data (empty: a true copy)."""
    tables = load(directory)
    problems = []
    for name, sha in sorted(tables.files.items()):
        data = _git(acmacs_data, "show", f"{tables.commit}:{name}")
        if name in tables.uncommitted:
            if _sha256(data) == sha:
                problems.append(f"{name}: listed as uncommitted but equal to {tables.commit}")
        elif _sha256(data) != sha:
            problems.append(f"{name}: differs from {REPOSITORY} {tables.commit}:{name}")
    if Path(directory).name != tables.name:
        problems.append(f"directory name {Path(directory).name} is not {tables.name}")
    return problems


@dataclass(frozen=True)
class CladeTablesSource:
    """Where a config takes its clade tables from: exactly one of ``snapshot`` or ``live``.

    ``snapshot`` (a past round): a snapshot directory. ``live`` (the live round): the
    acmacs-data checkout, with ``into`` the round's own directory for the snapshot of HEAD.
    """

    snapshot: Path | None = None
    live: Path | None = None
    into: Path | None = None

    def __post_init__(self) -> None:
        if (self.snapshot is None) == (self.live is None):
            raise CladeTablesError("clade_tables: give exactly one of snapshot or live")
        if self.live is not None and self.into is None:
            raise CladeTablesError("clade_tables: live needs into (the round's snapshot directory)")
        if self.snapshot is not None and self.into is not None:
            raise CladeTablesError("clade_tables: into goes with live only")

    def resolve(self) -> CladeTables:
        """The snapshot to read. The live form snapshots HEAD once per process, so every figure
        of one run reads one commit."""
        if self.snapshot is not None:
            return load(self.snapshot)
        assert self.live is not None and self.into is not None
        key = (self.live.resolve(), self.into.resolve())
        if key not in _LIVE:
            _LIVE[key] = live(self.live, self.into)
        _LIVE[key].verify()
        return _LIVE[key]


_LIVE: dict[tuple[Path, Path], CladeTables] = {}


def source_from_toml(value: Any, base: Path, where: str) -> CladeTablesSource:
    """``clade_tables = {snapshot = "..."}`` or ``{live = "...", into = "..."}``; paths relative
    to ``base`` (the config's directory), ``~`` expanded."""
    if not isinstance(value, dict):
        raise CladeTablesError(f"{where}: clade_tables is a table ({{snapshot = ...}} or "
                               "{live = ..., into = ...})")  # fmt: skip
    unknown = sorted(set(value) - {"snapshot", "live", "into"})
    if unknown:
        raise CladeTablesError(f"{where}: clade_tables has unknown keys {', '.join(unknown)}")
    paths = {
        k: (base / Path(value[k]).expanduser()).resolve()
        for k in ("snapshot", "live", "into")
        if k in value
    }
    return CladeTablesSource(**paths)


REPLACED = (
    f"af no longer reads {REPOSITORY}'s working tree (Q435): use clade_tables = {{snapshot = "
    '"<acmacs-f-data>/clade-tables/<commit12>"} for a past round, or {live = "<acmacs-data>", '
    'into = "<round>/inputs/clade-tables"} for the live round'
)
"""The message for a config that still names acmacs-data by path."""


def _edits_hash(shas: Mapping[str, str]) -> str:
    """A hash of the uncommitted files' names and content hashes ('' when there are none)."""
    if not shas:
        return ""
    return _sha256(json.dumps(dict(sorted(shas.items()))).encode())


def _commit(repository: Path, commit: str) -> tuple[str, str]:
    """The full commit and its committer date."""
    full = _git(repository, "rev-parse", "--verify", f"{commit}^{{commit}}").decode().strip()
    return full, _git(repository, "show", "-s", "--format=%cI", full).decode().strip()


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
    c = sub.add_parser("check", help="re-derive a snapshot from acmacs-data and compare")
    c.add_argument("snapshot", type=Path)
    c.add_argument("--acmacs-data", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "make":
            tables = make(args.acmacs_data, args.commit, args.into)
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
