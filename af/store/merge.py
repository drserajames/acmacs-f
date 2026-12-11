"""Merge datasets from several stores into one, byte for byte, with one history each.

Why: weekly trees and chains were published into many stores (one per batch or wave, and
clones of clones), so one series' versions and history are spread over them. A merge
gathers them into one store without changing a single version:

- **Versions are copied, never rebuilt.** A version id is the hash of its manifest, so the
  same id in two stores must be the same content: the merge checks that the manifest bytes
  are equal and refuses otherwise. Files are hard-linked by default (no extra disk, and
  published files are read-only, so a link cannot be written through); ``copy=True`` copies
  instead, for a destination on another filesystem.
- **History is merged as a set of events, not a prefix.** Every source's HISTORY.jsonl
  lines are kept verbatim and ordered by ``created``. A forked series (two versions with
  the same parent) or a restart (a second root) stays visible as recorded, never rewritten
  to look linear. Each version keeps exactly one ``published`` event (readers such as
  af.chain.continuity require that); a later ``published`` line for the same version from
  another store is kept with ``event: "published-elsewhere"`` and the store it came from.
- **CURRENT** is the version of the newest event in the merged history, unless the caller
  names the source whose CURRENT wins. Disagreeing sources are reported, not hidden.
- **Cache entries** (chain steps) are merged too. An entry is a pure function of its key, so
  two entries with one key must hold the same files; the merge refuses otherwise.

Every version written is re-hashed against its manifest (``Store.verify``), and the report
names each dataset's counts. Nothing in a source store is written.
"""

from __future__ import annotations

import argparse
import enum
import hashlib
import json
import os
import shutil
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from af.store import busy
from af.store.manifest import MANIFEST, Manifest, verify_files
from af.store.ref import StoreError, StoreRef, check_kind
from af.store.store import (
    CACHE,
    CURRENT,
    HISTORY,
    TMP_PREFIX,
    VERSIONS,
    Store,
    _dataset_keys,
    _locked,
    _new_tmp_dir,
    _remove_tree,
    _write_atomically,
    write_version_link,
)
from af.util.artefacts import sha256_path

PUBLISHED = "published"
PUBLISHED_ELSEWHERE = "published-elsewhere"


@dataclass
class DatasetReport:
    """What a merge did to one dataset. Counts name their unit: version directories."""

    kind: str
    dataset: str
    sources: list[str] = field(default_factory=list)
    versions_linked: list[str] = field(default_factory=list)
    versions_present: list[str] = field(default_factory=list)
    versions_without_history: list[str] = field(default_factory=list)
    history_events: int = 0
    published_events: int = 0
    published_elsewhere: int = 0
    roots: list[str] = field(default_factory=list)
    forks: dict[str, list[str]] = field(default_factory=dict)
    cache_entries_linked: int = 0
    current: str = ""
    source_currents: dict[str, str] = field(default_factory=dict)
    ignored: list[str] = field(default_factory=list)  # dot-named dirs in versions/, not copied

    def to_json(self) -> dict[str, Any]:
        return dict(vars(self))


def merge(
    dest: Store,
    sources: Sequence[Store],
    *,
    kinds: Iterable[str],
    datasets: Iterable[str] | None = None,
    current_from: Store | None = None,
    copy: bool = False,
    verify: bool = True,
) -> list[DatasetReport]:
    """Merge ``kinds`` (optionally only ``datasets``) of ``sources`` into ``dest``."""
    wanted = set(datasets) if datasets is not None else None
    plan: list[tuple[str, str, list[Store]]] = []
    for kind in kinds:
        check_kind(kind)
        keys: dict[str, list[Store]] = {}
        for source in sources:
            _refuse_busy(source, kind)
            base = source.root / kind
            for key in _dataset_keys(base) if base.is_dir() else []:
                if wanted is None or key in wanted:
                    keys.setdefault(key, []).append(source)
        plan += [(kind, key, keys[key]) for key in sorted(keys)]
    if wanted is not None:
        missing = sorted(wanted - {key for _, key, _ in plan})
        if missing:
            raise StoreError(f"merge: no source has dataset(s) {', '.join(missing)}")
    if not plan:
        raise StoreError("merge: no source has any dataset of the kinds and keys asked for")
    reports = []
    for kind, key, holders in plan:
        reports.append(
            merge_dataset(
                dest, holders, kind, key, current_from=current_from, copy=copy, verify=verify
            )
        )
    return reports


class Unchecked(enum.Enum):
    """``merge_dataset(expect_current=...)``'s default: the destination's CURRENT is not checked."""

    ANY = 0


def merge_dataset(
    dest: Store,
    sources: Sequence[Store],
    kind: str,
    dataset: str,
    *,
    current_from: Store | None = None,
    copy: bool = False,
    verify: bool = True,
    expect_current: str | None | Unchecked = Unchecked.ANY,
) -> DatasetReport:
    """Merge one dataset of ``sources`` into ``dest`` (see the module docstring).

    ``expect_current``: the destination CURRENT the caller checked (None: no CURRENT), checked
    again under the dataset's lock, so a publish or place that landed since is refused, not
    overwritten (af.ops.fetch.place; 07's review, 11 Dec 2026)."""
    report = DatasetReport(kind, dataset, sources=[str(s.root) for s in sources])
    busy.check_write(dest.root, kind, dataset)
    dest._refuse_nesting(kind, dataset)
    dest_dir = dest.dataset_dir(kind, dataset)
    existed = dest_dir.exists()
    try:
        _merge_locked(
            dest, sources, kind, dataset, dest_dir, report, current_from, copy, verify,
            expect_current,
        )  # fmt: skip
    except BaseException:
        # Checks come before writes, so a refused new dataset holds only the lock file.
        if not existed and not (dest_dir / VERSIONS).exists():
            shutil.rmtree(dest_dir, ignore_errors=True)
        raise
    return report


def _merge_locked(
    dest: Store,
    sources: Sequence[Store],
    kind: str,
    dataset: str,
    dest_dir: Path,
    report: DatasetReport,
    current_from: Store | None,
    copy: bool,
    verify: bool,
    expect_current: str | None | Unchecked,
) -> None:
    with _locked(dest_dir):
        # Every check first, every write after: a refusal leaves the destination untouched.
        if expect_current is not Unchecked.ANY:
            path = dest_dir / CURRENT
            now = path.read_text().strip() if path.is_file() else None
            if now != expect_current:
                raise StoreError(
                    f"{kind}/{dataset}: CURRENT in {dest.root} is {now}, not {expect_current} "
                    "as checked: another publish landed first; nothing written"
                )
        manifests = _manifests(dest, sources, kind, dataset, report.ignored)
        history = _merge_history([dest, *sources], kind, dataset, report)
        known = {line.get("version") for line in history}
        report.versions_without_history = sorted(set(manifests) - known)
        missing = sorted(v for v in known - set(manifests) if v)
        if missing:
            raise StoreError(
                f"{kind}/{dataset}: history names version(s) no store holds: {', '.join(missing)}"
            )
        _shape(history, report)
        report.source_currents = {
            str(s.root): (s.dataset_dir(kind, dataset) / CURRENT).read_text().strip()
            for s in sources
            if (s.dataset_dir(kind, dataset) / CURRENT).is_file()
        }
        report.current = _choose_current(history, report, current_from, manifests)
        to_place = []
        for version, (source, data) in sorted(manifests.items()):
            target = dest_dir / VERSIONS / version
            if target.exists():
                report.versions_present.append(version)
                continue
            origin = source.version_dir(_ref(kind, dataset, version, data))
            if verify:  # the source, deeply, before any link: a link copies no damage in
                _check(origin, data, deep=True)
            to_place.append((origin, target, data))
        cache = _plan_cache(dest, sources, kind, dataset)
        for origin, target, data in to_place:
            _place_version(origin, target, copy)
            _check(target, data, deep=copy and verify)  # a link is the same inode
            report.versions_linked.append(target.name)
        for entry, target in cache:
            target.parent.mkdir(parents=True, exist_ok=True)
            _place_version(entry, target, copy)
        report.cache_entries_linked = len(cache)
        text = "".join(json.dumps(line, sort_keys=True) + "\n" for line in history)
        _write_atomically(dest_dir / HISTORY, text)
        _write_atomically(dest_dir / CURRENT, report.current + "\n")
        write_version_link(dest_dir, report.current)


def _check(directory: Path, manifest: bytes, *, deep: bool) -> None:
    problems = verify_files(directory, Manifest.from_bytes(manifest), deep=deep)
    if problems:
        raise StoreError(f"{directory} does not match its manifest:\n  " + "\n  ".join(problems))


def _ref(kind: str, dataset: str, version: str, manifest: bytes) -> StoreRef:
    return StoreRef(kind, dataset, version, Manifest.from_bytes(manifest).sha256())


def _refuse_busy(source: Store, kind: str) -> None:
    """A source mid-batch could be half published: refuse rather than copy half of it."""
    for marker in busy.live_markers(source.root, report_stale=False):
        if any(entry.split("/", 1)[0] == kind for entry in marker.datasets):
            raise StoreError(f"{source.root}: batch {marker.describe()} holds {kind}; merge later")


def _manifests(
    dest: Store, sources: Sequence[Store], kind: str, dataset: str, ignored: list[str]
) -> dict[str, tuple[Store, bytes]]:
    """Every version of the dataset in any source (or already in dest), by id, with its
    manifest bytes. The same id with different manifest bytes is fatal."""
    found: dict[str, tuple[Store, bytes]] = {}
    for store in [dest, *sources]:
        versions = store.dataset_dir(kind, dataset) / VERSIONS
        if not versions.is_dir():
            continue
        for directory in sorted(versions.iterdir()):
            if not directory.is_dir():
                continue
            if directory.name.startswith("."):  # work dirs (.tmp-*) and stray tool dirs
                if not directory.name.startswith(TMP_PREFIX):
                    ignored.append(str(directory))
                continue
            manifest = directory / MANIFEST
            if not manifest.is_file():
                raise StoreError(f"{directory}: version has no {MANIFEST}")
            data = manifest.read_bytes()
            # The raw bytes, not a re-serialisation: a merge promises byte-identical versions.
            if hashlib.sha256(data).hexdigest()[:16] != directory.name:
                raise StoreError(f"{directory}: manifest does not hash to its version id")
            seen = found.get(directory.name)
            if seen is not None and seen[1] != data:
                raise StoreError(
                    f"{kind}/{dataset}@{directory.name}: manifests differ between "
                    f"{seen[0].root} and {store.root}"
                )
            if seen is None:
                found[directory.name] = (store, data)
    return found


def _place_version(source: Path, target: Path, copy: bool) -> None:
    """Link (or copy) a version directory into place through a temporary directory, so a
    reader never sees half a version."""
    staging = _new_tmp_dir(target.parent)
    try:
        _link_tree(source, staging, copy)
        staging.rename(target)
    finally:
        if staging.exists():
            _remove_tree(staging)


def _link_tree(source: Path, target: Path, copy: bool) -> int:
    count = 0
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if path.is_symlink():
            raise StoreError(f"symlinks are not allowed in a store: {path}")
        if path.is_dir():
            (target / relative).mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            (target / relative).parent.mkdir(parents=True, exist_ok=True)
            if copy:
                shutil.copy2(path, target / relative)
            else:
                os.link(path, target / relative)
            count += 1
    return count


def _plan_cache(
    dest: Store, sources: Sequence[Store], kind: str, dataset: str
) -> list[tuple[Path, Path]]:
    """Cache entries to place, after checking that entries sharing a key agree."""
    plan: dict[Path, Path] = {}
    dest_cache = dest.dataset_dir(kind, dataset) / CACHE
    for source in sources:
        cache = source.dataset_dir(kind, dataset) / CACHE
        if not cache.is_dir():
            continue
        for entry in _cache_entries(cache):
            target = dest_cache / entry.relative_to(cache)
            if target.exists():
                _same_entry(entry, target)
            elif target in plan:
                _same_entry(entry, plan[target])
            else:
                plan[target] = entry
    return [(entry, target) for target, entry in sorted(plan.items())]


def _cache_entries(cache: Path) -> list[Path]:
    """Entry directories: the deepest directories holding files directly (keys may nest)."""
    entries = []
    for directory, subdirectories, files in os.walk(cache):
        subdirectories[:] = sorted(n for n in subdirectories if not n.startswith(TMP_PREFIX))
        if files and Path(directory) != cache:
            entries.append(Path(directory))
            subdirectories[:] = []
    return sorted(entries)


def _same_entry(a: Path, b: Path) -> None:
    files_a = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
    files_b = sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file())
    if files_a != files_b:
        raise StoreError(f"cache entries {a} and {b} hold different files")
    for relative in files_a:
        pa, pb = a / relative, b / relative
        if pa.samefile(pb):
            continue
        if pa.stat().st_size != pb.stat().st_size or sha256_path(pa) != sha256_path(pb):
            raise StoreError(f"cache entries differ: {pa} vs {pb}")


def history_order(line: Mapping[str, Any]) -> tuple[str, str]:
    """The order a merge writes HISTORY lines in: by ``created``, then by the line itself."""
    return (str(line.get("created", "")), json.dumps(line, sort_keys=True))


def _merge_history(
    stores: Sequence[Store], kind: str, dataset: str, report: DatasetReport
) -> list[dict[str, Any]]:
    """Every distinct history line of every store, ordered by ``created``; one ``published``
    event per version (the earliest), later ones marked ``published-elsewhere``."""
    lines: dict[str, tuple[dict[str, Any], str]] = {}
    for store in stores:
        for line in store.history(kind, dataset):
            if line.get("event") == PUBLISHED_ELSEWHERE:  # a merged store merged again
                origin = str(line.get("merged_from", store.root))
                line = {k: v for k, v in line.items() if k != "merged_from"}
                line["event"] = PUBLISHED
            else:
                origin = str(store.root)
            lines.setdefault(json.dumps(line, sort_keys=True), (line, origin))
    ordered = sorted(lines.items(), key=lambda item: history_order(item[1][0]))
    merged: list[dict[str, Any]] = []
    published: set[str] = set()
    for _, (line, origin) in ordered:
        if line.get("event") == PUBLISHED:
            version = str(line.get("version"))
            if version in published:
                line = {**line, "event": PUBLISHED_ELSEWHERE, "merged_from": origin}
                report.published_elsewhere += 1
            else:
                published.add(version)
                report.published_events += 1
        merged.append(line)
    report.history_events = len(merged)
    return merged


def _shape(history: list[dict[str, Any]], report: DatasetReport) -> None:
    """Roots (published with no parent) and forks (a parent published more than one
    child): measured and reported, never rewritten."""
    children: dict[str, list[str]] = {}
    for line in history:
        if line.get("event") != PUBLISHED:
            continue
        parent = line.get("parent")
        if parent is None:
            report.roots.append(str(line.get("version")))
        else:
            children.setdefault(str(parent), []).append(str(line.get("version")))
    report.forks = {p: c for p, c in sorted(children.items()) if len(c) > 1}


def _choose_current(
    history: list[dict[str, Any]],
    report: DatasetReport,
    current_from: Store | None,
    manifests: dict[str, tuple[Store, bytes]],
) -> str:
    if current_from is not None and str(current_from.root) in report.source_currents:
        chosen = report.source_currents[str(current_from.root)]
    elif history:
        chosen = str(history[-1].get("version"))
    elif len(manifests) == 1:
        chosen = next(iter(manifests))
    else:
        raise StoreError(
            f"{report.kind}/{report.dataset}: no history and {len(manifests)} versions; "
            "name the source whose CURRENT wins"
        )
    if chosen not in manifests:
        raise StoreError(f"{report.kind}/{report.dataset}: CURRENT {chosen} is not a version")
    return chosen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m af.store merge",
        description="Merge datasets of several stores into one (see af.store.merge).",
    )
    parser.add_argument("dest", type=Path, help="destination store (must exist; see --create)")
    parser.add_argument("sources", type=Path, nargs="+", help="source stores, read only")
    parser.add_argument("--kind", action="append", required=True, help="store kind (repeatable)")
    parser.add_argument("--dataset", action="append", help="only these dataset keys")
    parser.add_argument("--current-from", type=Path, help="source whose CURRENT wins")
    parser.add_argument("--create", action="store_true", help="create the destination store")
    parser.add_argument("--copy", action="store_true", help="copy files instead of hard links")
    parser.add_argument("--no-verify", action="store_true", help="skip the deep re-hash")
    parser.add_argument("--report", type=Path, help="write the JSON report here")
    args = parser.parse_args(argv)
    dest = Store.create(args.dest) if args.create else Store.open(args.dest)
    sources = [Store.open(root) for root in args.sources]
    if any(s.root.resolve() == dest.root.resolve() for s in sources):
        parser.error("the destination may not also be a source")
    current_from = None
    if args.current_from is not None:
        matches = [s for s in sources if s.root.resolve() == args.current_from.resolve()]
        if not matches:
            parser.error("--current-from must be one of the sources")
        current_from = matches[0]
    reports = merge(
        dest, sources, kinds=args.kind, datasets=args.dataset,
        current_from=current_from, copy=args.copy, verify=not args.no_verify,
    )  # fmt: skip
    for r in reports:
        shape = f"roots {len(r.roots)}, forks {len(r.forks)}"
        print(
            f"{r.kind}/{r.dataset}: {len(r.versions_linked)} linked, {len(r.versions_present)} "
            f"already present, {r.published_events} published events "
            f"(+{r.published_elsewhere} elsewhere), {shape}, current {r.current}"
        )
    if args.report:
        args.report.write_text(json.dumps([r.to_json() for r in reports], indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
