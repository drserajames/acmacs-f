"""The store: datasets of immutable, content-addressed versions under one root.

Layout (the full description is in STORE-LAYOUT.md in the notes; this is the summary)::

    <root>/STORE.toml                       layout version; af refuses a store it doesn't know
    <root>/<kind>/<dataset key...>/
        CURRENT                             the version id in use (plain file, not a symlink)
        HISTORY.jsonl                       append-only log of publishes and reconfirmations
        versions/<version id>/              immutable: MANIFEST.json, PROVENANCE.json, files
        cache/<entry key>/                  write-once entries, looked up by input key
        (versions/.tmp-*, cache/.tmp-*)     work in progress; never synced, never read
    <root>/BUSY/<name>.json                 a batch of publishes in progress (af.store.busy)

Publishing is atomic. A version is built in ``versions/.tmp-*``, hashed into its
manifest and renamed into place, and only then do ``HISTORY.jsonl`` and ``CURRENT``
change. Published files are made read-only. That matters because unchanged files are
hard-linked from earlier versions, and writing into a linked file would silently change
the old version too.

A rebuild that produces files identical to an existing version publishes nothing new:
the manifest (and so the id) is the same. ``HISTORY.jsonl`` records a
``reconfirmed`` event with the new inputs.
"""

from __future__ import annotations

import datetime
import enum
import fcntl
import json
import logging
import os
import shutil
import socket
import stat
import tomllib
import uuid
from collections.abc import Collection, Iterable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import af
from af.store import busy
from af.store.manifest import (
    MANIFEST,
    PROVENANCE,
    Manifest,
    build_manifest,
    verify_files,
)
from af.store.ref import (
    DatasetRetired,
    Input,
    NoSuchDataset,
    StoreError,
    StoreRef,
    check_dataset,
    check_kind,
    input_to_json,
)
from af.util.atomic import write_atomic
from af.util.critical import critical
from af.util.running import running_af

log = logging.getLogger(__name__)

LAYOUT_VERSION = 1
STORE_FILE = "STORE.toml"
CURRENT = "CURRENT"
HISTORY = "HISTORY.jsonl"
RETIRED = "retired"
UNRETIRED = "unretired"
ENDS_RETIREMENT = frozenset({"published", "restored", "reconfirmed", UNRETIRED})


def retirement_in(history: Iterable[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The ``retired`` event in force at the end of these history lines (in order), or None.

    The rule :meth:`Store.retirement` applies to a dataset's HISTORY, as a function of the lines,
    so a caller can ask it of a history before writing it (af.ops.fetch's place)."""
    state: dict[str, Any] | None = None
    for line in history:
        event = line.get("event")
        if event == RETIRED:
            state = dict(line)
        elif event in ENDS_RETIREMENT:
            state = None
    return state


"""HISTORY events that make a version current again, and so end a retirement."""
VERSIONS = "versions"
CACHE = "cache"
TMP_PREFIX = ".tmp-"


@dataclass(frozen=True)
class Provenance:
    """What a version was built from. Written to the version's PROVENANCE.json.

    The record also says which af wrote it (``af``: :func:`af.util.running.running_af`).
    PROVENANCE.json is outside the manifest, so that changes no version id.
    """

    step: str
    inputs: tuple[Input, ...]
    parameters: Mapping[str, Any]
    started: datetime.datetime
    finished: datetime.datetime
    # What launched it: run config, command, job, host (af.util.launch.launch_record).
    # Optional only so that library calls and tests need not invent one; every af entry
    # point that publishes passes it.
    launch: Mapping[str, Any] | None = None

    def to_json(self) -> dict[str, Any]:
        record = {
            "step": self.step,
            "af_version": af.__version__,
            "af": running_af(),  # which af wrote it: af_version alone cannot say
            "inputs": [input_to_json(item) for item in self.inputs],
            "parameters": json.loads(json.dumps(dict(self.parameters), sort_keys=True)),
            "started": _utc(self.started),
            "finished": _utc(self.finished),
        }
        if self.launch is not None:
            record["launch"] = json.loads(json.dumps(dict(self.launch), sort_keys=True))
        return record


class Store:
    """An opened store. Open an existing one with :meth:`open`, make one with :meth:`create`."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    @classmethod
    def create(cls, root: Path) -> Store:
        """Make a new, empty store. Refuses a directory that already has content."""
        root = Path(root)
        if root.exists() and any(root.iterdir()):
            raise StoreError(f"cannot create a store in non-empty directory {root}")
        root.mkdir(parents=True, exist_ok=True)
        (root / STORE_FILE).write_text(
            f'layout = {LAYOUT_VERSION}\ncreated_by = "af {af.__version__}"\n'
        )
        return cls(root)

    @classmethod
    def open(cls, root: Path) -> Store:
        """Open an existing store. A missing or unknown STORE.toml is fatal."""
        marker = Path(root) / STORE_FILE
        if not marker.is_file():
            raise StoreError(f"not a store (no {STORE_FILE}): {root}")
        layout = tomllib.loads(marker.read_text()).get("layout")
        if layout != LAYOUT_VERSION:
            raise StoreError(
                f"{marker}: layout {layout!r} is not supported by af {af.__version__} "
                f"(expects {LAYOUT_VERSION})"
            )
        return cls(Path(root))

    # ---- paths ------------------------------------------------------------------

    def dataset_dir(self, kind: str, dataset: str) -> Path:
        return self.root / check_kind(kind) / check_dataset(dataset)

    def version_dir(self, ref: StoreRef) -> Path:
        return self.dataset_dir(ref.kind, ref.dataset) / VERSIONS / ref.version

    # ---- reading ----------------------------------------------------------------

    def current(self, kind: str, dataset: str) -> StoreRef:
        """The version a dataset's CURRENT names. A dataset with no CURRENT is fatal.

        Inside :meth:`reading`, the read is recorded, so the guard can tell at the end
        whether this CURRENT moved while the build was using it.
        """
        path = self.dataset_dir(kind, dataset) / CURRENT
        if not path.is_file():
            raise NoSuchDataset(f"no such dataset (no {CURRENT}): {kind}/{dataset}")
        retired = self.retirement(kind, dataset)
        if retired is not None:
            raise DatasetRetired(
                f"{kind}/{dataset} is retired ({retired.get('created')}, was"
                f" {retired.get('version')}): {retired.get('decided')}. Its versions still"
                " resolve by id; publishing it again ends the retirement.",
                retired,
            )
        version = path.read_text().strip()
        busy.record_current(self.root, kind, dataset, version)
        manifest_path = self.dataset_dir(kind, dataset) / VERSIONS / version / MANIFEST
        if not manifest_path.is_file():
            raise StoreError(f"{kind}/{dataset}: CURRENT names missing version {version}")
        return StoreRef(
            kind, dataset, version, Manifest.from_bytes(manifest_path.read_bytes()).sha256()
        )

    def retirement(self, kind: str, dataset: str) -> dict[str, Any] | None:
        """The ``retired`` event in force, or None.

        HISTORY is the only record of a retirement, so a store merge (and af.ops.fetch, which
        merges) carries it, and its end, with the rest of the history. A dataset is retired
        from a ``retired`` event until a later event makes a version current again.
        """
        return retirement_in(self.history(kind, dataset))

    def retire(self, kind: str, dataset: str, decided: str) -> dict[str, Any]:
        """Retire a dataset: :meth:`current` refuses it until it is published again (Sarah,
        Q464: "Retire (can be re-run later)"). Nothing is deleted or moved: every version, the
        CURRENT file and the history stay, and versions still resolve by id. One ``retired``
        line is added to HISTORY.jsonl; it is returned."""
        if not decided.strip():
            raise StoreError("a retirement needs --decided: who decided it, when and why")
        dataset_dir = self.dataset_dir(kind, dataset)
        if not (dataset_dir / CURRENT).is_file():
            raise NoSuchDataset(f"no such dataset (no {CURRENT}): {kind}/{dataset}")
        busy.check_write(self.root, kind, dataset)
        with _locked(dataset_dir):
            if self.retirement(kind, dataset) is not None:
                raise StoreError(f"{kind}/{dataset} is already retired")
            record: dict[str, Any] = {
                "event": RETIRED,
                "version": self._current_id(kind, dataset),
                "created": _utc(datetime.datetime.now(datetime.UTC)),
                "decided": decided,
                "af_version": af.__version__,
                "af": running_af(),
            }
            with critical():
                _append_history(dataset_dir, record)
        return record

    def _current_id(self, kind: str, dataset: str) -> str | None:
        """CURRENT's version id, unrecorded (for the read guard's own check)."""
        path = self.dataset_dir(kind, dataset) / CURRENT
        return path.read_text().strip() if path.is_file() else None

    # ---- batches of publishes, and reads that must not see half of one ------------

    def batch(
        self,
        name: str,
        datasets: Iterable[str],
        *,
        max_age_hours: float = busy.DEFAULT_MAX_AGE_HOURS,
    ) -> AbstractContextManager[busy.Marker]:
        """Hold ``BUSY/<name>.json`` while publishing datasets meant to land together.

        Readers in :meth:`reading` refuse to start while it is held. Use it for any batch
        (a sweep, a rebuild of several datasets); a single publish is atomic already.
        ``max_age_hours`` bounds how long a reader on another host waits on the marker if
        this process dies without removing it. See :mod:`af.store.busy`.
        """
        return busy.batch(self.root, name, datasets, max_age_hours=max_age_hours)

    def reading(
        self, name: str, *, kinds: Collection[str] | None = None, override: bool = False
    ) -> AbstractContextManager[busy.ReadGuard]:
        """Guard a build that reads the store (a map, a report).

        It refuses to start while a batch holds the store. It fails at the end if a dataset
        whose CURRENT it read (through any :class:`Store` on this root in this process) has
        moved since. ``override`` reads anyway, for diagnosis: pass it only from an explicit
        command-line flag, and put ``guard.to_json()`` in the build's provenance.

        ``kinds`` (e.g. ``{"tables", "serology"}``) declares the store kinds the read uses:
        then only a batch naming a dataset of one of those kinds holds it off, and a read of
        any other kind fails at once. A guard that wraps another sees its reads too, so it
        declares their kinds as well. Without ``kinds`` every batch holds it off.
        """
        declared = None
        if kinds is not None:
            declared = frozenset(check_kind(kind) for kind in kinds)
            if not declared:
                raise StoreError(f"{name}: kinds is empty; name the kinds this read uses")
        return busy.reading(
            self.root, name, override=override, kinds=declared, current=self._current_id
        )

    def list_datasets(self, kind: str) -> list[StoreRef]:
        """Every dataset of ``kind`` with its CURRENT ref, sorted by dataset key.

        Retired datasets have no current version: they are left out, and each is logged by
        name with the count, so a sweep never drops one silently (:meth:`retired_datasets`).
        """
        base = self.root / check_kind(kind)
        if not base.is_dir():
            return []
        keys = _dataset_keys(base)
        retired = self.retired_datasets(kind)
        for key in retired:
            log.warning("skipping retired dataset %s/%s", kind, key)
        if retired:
            log.warning("%d retired %s dataset(s) skipped", len(retired), kind)
        return [self.current(kind, key) for key in keys if key not in retired]

    def retired_datasets(self, kind: str) -> list[str]:
        """The retired datasets of ``kind``, by key, sorted."""
        base = self.root / check_kind(kind)
        if not base.is_dir():
            return []
        return [key for key in _dataset_keys(base) if self.retirement(kind, key) is not None]

    def resolve(self, ref: StoreRef, *, verify: bool = False) -> Path:
        """The directory of ``ref``'s version, after checking its manifest hash.

        The manifest check re-hashes only MANIFEST.json, so it is cheap and always done.
        ``verify=True`` also re-hashes every file (see :meth:`verify`), which is slow
        for large versions: use it at report-manifest time, not on every access.
        """
        directory = self.version_dir(ref)
        manifest_path = directory / MANIFEST
        if not manifest_path.is_file():
            raise StoreError(f"{ref}: version not in this store ({directory})")
        actual = Manifest.from_bytes(manifest_path.read_bytes()).sha256()
        if actual != ref.manifest_sha256:
            raise StoreError(f"{ref}: manifest hash {actual} does not match the reference")
        if verify:
            self.verify(ref)
        return directory

    def verify(self, ref: StoreRef) -> None:
        """Re-hash every file of a version against its manifest; raise on any mismatch.

        In a round copy (af.store.roundcopy, Q709) a file the copy lists as held elsewhere may
        be missing; every present file is still re-hashed, and an extra file still fails."""
        from af.store.roundcopy import held_elsewhere

        directory = self.version_dir(ref)
        manifest = Manifest.from_bytes((directory / MANIFEST).read_bytes())
        problems = verify_files(directory, manifest, deep=True)
        absent = held_elsewhere(self.root, ref)
        if absent:
            problems = [p for p in problems if p.removeprefix("missing: ") not in absent]
        if problems:
            raise StoreError(f"{ref} does not match its manifest:\n  " + "\n  ".join(problems))

    def head(self, kind: str, dataset: str) -> str | None:
        """The dataset's CURRENT version id, or None if it has none: what a long job reads when it
        starts, and names as its ``parent`` when it publishes (Q713)."""
        path = self.dataset_dir(kind, dataset) / CURRENT
        return path.read_text().strip() if path.is_file() else None

    def history(self, kind: str, dataset: str) -> list[dict[str, Any]]:
        path = self.dataset_dir(kind, dataset) / HISTORY
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    # ---- writing a version --------------------------------------------------------

    @contextmanager
    def build(self, kind: str, dataset: str) -> Iterator[VersionBuilder]:
        """Build a new version in a temporary directory; discarded unless published."""
        dataset_dir = self.dataset_dir(kind, dataset)
        self._refuse_nesting(kind, dataset)
        staging = _new_tmp_dir(dataset_dir / VERSIONS)
        builder = VersionBuilder(self, kind, dataset, staging)
        try:
            yield builder
        finally:
            if staging.exists():
                _remove_tree(staging)

    def _refuse_nesting(self, kind: str, dataset: str) -> None:
        """A dataset may not sit inside another dataset's directory, nor contain one."""
        parts = dataset.split("/")
        for depth in range(1, len(parts)):
            parent = "/".join(parts[:depth])
            if (self.dataset_dir(kind, parent) / CURRENT).exists():
                raise StoreError(f"{kind}/{dataset} would be nested inside dataset {parent!r}")
        inner = [key for key in _dataset_keys(self.root / kind) if key.startswith(dataset + "/")]
        if inner:
            raise StoreError(f"{kind}/{dataset} would contain dataset {inner[0]!r}")

    # DORMANT (commented out 5 Dec 2026): the write-once store cache. Never switched on: nothing in
    # af calls either method, and none of the ~70 stores under ~/AC/eu holds a cache/ directory.
    # The CACHE name stays live (list_datasets and merge still skip or carry a cache/ directory).
    # # ---- write-once cache ---------------------------------------------------------
    #
    # def cache_entry(self, kind: str, dataset: str, key: str) -> Path | None:
    #     """A published cache entry, or None. Entries are looked up by an input key."""
    #     path = self.dataset_dir(kind, dataset) / CACHE / check_dataset(key)
    #     return path if path.is_dir() else None
    #
    # @contextmanager
    # def build_cache_entry(self, kind: str, dataset: str, key: str) -> Iterator[Path]:
    #     """Write a cache entry into the yielded directory; it is published on success.
    #
    #     Write-once: if the entry already exists when the block ends, the new one is
    #     discarded and the existing one kept (an entry is a pure function of its key).
    #     An empty entry is an error.
    #     """
    #     check_dataset(key)
    #     self._refuse_nesting(kind, dataset)
    #     cache = self.dataset_dir(kind, dataset) / CACHE
    #     staging = _new_tmp_dir(cache)
    #     try:
    #         yield staging
    #         if not any(path.is_file() for path in staging.rglob("*")):
    #             raise StoreError(f"cache entry {kind}/{dataset}:{key} is empty")
    #         target = cache / key
    #         if not target.exists():
    #             target.parent.mkdir(parents=True, exist_ok=True)
    #             _make_read_only(staging)
    #             staging.rename(target)
    #     finally:
    #         if staging.exists():
    #             _remove_tree(staging)


class BuiltOn(enum.Enum):
    """``publish(parent=BuiltOn.CURRENT)``: the dataset's CURRENT when :meth:`Store.build` began."""

    CURRENT = 0


class VersionBuilder:
    """Writes one new version. Use via :meth:`Store.build`, then call :meth:`publish`."""

    def __init__(self, store: Store, kind: str, dataset: str, path: Path) -> None:
        self.store = store
        self.kind = kind
        self.dataset = dataset
        self.path = path
        self.published: StoreRef | None = None
        # the head this version is built on: publish refuses if CURRENT has moved from it
        self.base = self._current_version()

    def link(self, source: Path, relative: str) -> Path:
        """Put ``source`` (a file, or a directory tree) at ``relative`` without copying.

        Hard links when the filesystem allows, else copies. Use it for files unchanged
        since an earlier version, or for cache entries. Linked files are read-only, and
        must be replaced, never edited in place.

        ``source`` must be inside this store. A hard link shares its permissions with the
        original, and publishing makes a version read-only, so linking a file from outside
        the store would silently make the original read-only (it did, to preserved tree
        data). Use :meth:`copy` for anything from outside.
        """
        store_root = self.store.root.resolve()
        if not source.resolve().is_relative_to(store_root):
            raise StoreError(
                f"link() only takes files already in the store ({store_root}); "
                f"{source} is outside it. Use copy(): linking would make the original read-only"
            )
        target = self.path / relative
        if source.is_dir():
            for file in sorted(path for path in source.rglob("*") if path.is_file()):
                self.link(file, (Path(relative) / file.relative_to(source)).as_posix())
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)
        return target

    def copy(self, source: Path, relative: str) -> Path:
        """Put a copy of ``source`` (a file, or a directory tree) at ``relative``.

        For files from outside the store: the original stays independent and writable.
        """
        target = self.path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, symlinks=False, dirs_exist_ok=True)
        else:
            shutil.copy2(source, target)
        return target

    def link_unchanged(self, relative: str) -> Path:
        """Hard-link ``relative`` from the dataset's CURRENT version."""
        current = self.store.current(self.kind, self.dataset)
        return self.link(self.store.version_dir(current) / relative, relative)

    def publish(
        self,
        provenance: Provenance,
        summary: Mapping[str, Any] | None = None,
        *,
        parent: str | None | BuiltOn = BuiltOn.CURRENT,
    ) -> StoreRef:
        """Freeze the staged files as a version, make it CURRENT, and return its ref.

        If identical files are already a version of this dataset, nothing new is
        written; the existing version becomes (or stays) CURRENT and HISTORY records it.

        ``parent``: the version this one was made from (None: the dataset must have none). It is
        checked against CURRENT under the dataset's lock, so of two jobs made from one head
        only the first publishes; the second is refused, not recorded as the first one's child
        (one main store for every job, Q713). By default, the CURRENT when the build began.
        """
        if self.published is not None:
            raise StoreError("this builder has already published")
        manifest = build_manifest(self.path)
        if not manifest.files:
            raise StoreError(f"{self.kind}/{self.dataset}: refusing to publish an empty version")
        ref = StoreRef(self.kind, self.dataset, manifest.version(), manifest.sha256())
        busy.check_write(self.store.root, self.kind, self.dataset)
        dataset_dir = self.store.dataset_dir(self.kind, self.dataset)
        with _locked(dataset_dir):
            self._publish_locked(ref, manifest, provenance, summary, parent)
        self.published = ref
        return ref

    def _publish_locked(
        self,
        ref: StoreRef,
        manifest: Manifest,
        provenance: Provenance,
        summary: Mapping[str, Any] | None,
        parent: str | None | BuiltOn,
    ) -> None:
        dataset_dir = self.store.dataset_dir(self.kind, self.dataset)
        previous = self._current_version()
        want = self.base if parent is BuiltOn.CURRENT else parent
        if previous != want:
            raise StoreError(
                f"{self.kind}/{self.dataset}: CURRENT is {previous}, not {want}, the version this"
                " one was made from: another publish landed first; nothing published"
            )
        target = dataset_dir / VERSIONS / ref.version
        if target.exists():
            self.store.verify(ref)
        else:
            (self.path / MANIFEST).write_bytes(manifest.to_bytes())
            (self.path / PROVENANCE).write_text(
                json.dumps(provenance.to_json(), indent=2, sort_keys=True) + "\n"
            )
            _make_read_only(self.path)
        # After the parent check, before any write: a holder killed mid-publish must not leave a
        # marker that says nothing was published (it would then count as stale, not partial),
        # and a refused publish must not be recorded as one (07's review, 11 Dec 2026).
        busy.record_publish(self.store.root, self.kind, self.dataset)
        # Rename, HISTORY and CURRENT go together: a driver told to stop (af.run.job) lets
        # this finish rather than leave HISTORY naming a version CURRENT doesn't point to.
        with critical():
            self._commit(ref, target, previous, provenance, summary, dataset_dir)

    def _commit(
        self,
        ref: StoreRef,
        target: Path,
        previous: str | None,
        provenance: Provenance,
        summary: Mapping[str, Any] | None,
        dataset_dir: Path,
    ) -> None:
        if target.exists():
            event = "reconfirmed" if previous == ref.version else "restored"
        else:
            self.path.rename(target)
            event = "published"
        ended = self.store.retirement(self.kind, self.dataset)
        if ended is not None:  # publishing again ends a retirement: HISTORY says which
            _append_history(
                dataset_dir,
                {
                    "event": UNRETIRED,
                    "version": ref.version,
                    "created": _utc(datetime.datetime.now(datetime.UTC)),
                    "retirement": ended,
                },
            )
        _append_history(
            dataset_dir,
            {
                "event": event,
                "version": ref.version,
                "parent": previous,
                "created": _utc(datetime.datetime.now(datetime.UTC)),
                "af_version": af.__version__,
                "af": running_af(),
                "step": provenance.step,
                "inputs": [input_to_json(item) for item in provenance.inputs],
                "summary": dict(summary or {}),
            },
        )
        _write_atomically(dataset_dir / CURRENT, ref.version + "\n")
        write_version_link(dataset_dir, ref.version)

    def _current_version(self) -> str | None:
        path = self.store.dataset_dir(self.kind, self.dataset) / CURRENT
        return path.read_text().strip() if path.is_file() else None


# ---- helpers ------------------------------------------------------------------------


def _new_tmp_dir(parent: Path) -> Path:
    """A unique work directory. Host and pid in the name say who left it, if one is left."""
    parent.mkdir(parents=True, exist_ok=True)
    name = f"{TMP_PREFIX}{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    path = parent / name
    path.mkdir()
    return path


def _make_read_only(directory: Path) -> None:
    for path in directory.rglob("*"):
        if path.is_file():
            mode = path.stat().st_mode
            path.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def _remove_tree(directory: Path) -> None:
    """Remove a work directory. Files in it may be read-only hard links: unlink, never chmod,
    because chmod would also change the published file the link points at."""
    shutil.rmtree(directory)


def _append_history(dataset_dir: Path, entry: Mapping[str, Any]) -> None:
    with (dataset_dir / HISTORY).open("a") as stream:
        stream.write(json.dumps(entry, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


CURRENT_LINK = "CURRENT.version"
"""A symlink to ``versions/<CURRENT>``, for people browsing a store (Q714: Sarah asked for one).
af never reads it: CURRENT stays the one truth. Not ``current``: on a case-insensitive disk (the
laptop's) that name IS the CURRENT file, and writing the link would replace it."""


def write_version_link(dataset_dir: Path, version: str) -> None:
    """Point CURRENT.version at ``versions/<version>``, atomically (a new link, renamed over)."""
    tmp = dataset_dir / f".{CURRENT_LINK}.{os.getpid()}"
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    tmp.symlink_to(f"{VERSIONS}/{version}")
    tmp.replace(dataset_dir / CURRENT_LINK)


def _write_atomically(path: Path, text: str) -> None:
    write_atomic(path, text)


def _utc(moment: datetime.datetime) -> str:
    if moment.tzinfo is None:
        raise ValueError("store times must be timezone-aware")
    return moment.astimezone(datetime.UTC).isoformat()


def _dataset_keys(base: Path) -> list[str]:
    """Dataset keys under a kind directory: directories holding a CURRENT file.

    Does not descend into versions/, cache/ or work directories, which can be large.
    """
    keys = []
    for directory, subdirectories, files in os.walk(base):
        subdirectories[:] = sorted(
            name
            for name in subdirectories
            if name not in (VERSIONS, CACHE) and not name.startswith(TMP_PREFIX)
        )
        if CURRENT in files:
            keys.append(Path(directory).relative_to(base).as_posix())
    return sorted(keys)


@contextmanager
def _locked(dataset_dir: Path) -> Iterator[None]:
    """Serialise publishes to one dataset (advisory flock on <dataset>/.lock).

    flock works on local filesystems and most modern NFS; on a filesystem where it
    doesn't, run one publisher per dataset.
    """
    dataset_dir.mkdir(parents=True, exist_ok=True)
    with (dataset_dir / ".lock").open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
