"""A round's copy of a store: only the files the round reads of each version (Q709).

A round reads its pinned versions from the server (af.round.download), and copies only what it
reads: a chain version is every step's charts, but a round draws one step. Such a store holds
``ROUND-COPY.json`` at its root, naming per version every manifest file it does NOT hold:

    {"site": "o", "site_store": "/…/store",
     "versions": {"<kind>/<dataset>@<version>": {"manifest_sha256": "…", "absent": [...],
                                                  "from": "…"}}}

:meth:`af.store.store.Store.verify` then accepts a missing file only if it is listed here for
that version: MANIFEST.json still hashes to the id, every present file is deep-checked, and an
extra file still fails. A version not listed is checked as in any store. A round copy has no
CURRENT and no HISTORY: the round names its versions by pin.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from af.store.manifest import MANIFEST, Manifest
from af.store.ref import StoreError, StoreRef

ROUND_COPY = "ROUND-COPY.json"
VERSIONS = "versions"


def entry_key(kind: str, dataset: str, version: str) -> str:
    return f"{kind}/{dataset}@{version}"


def read(root: Path) -> dict[str, Any] | None:
    """The round-copy record at ``root``, or None for a full store."""
    path = Path(root) / ROUND_COPY
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text())
        if not isinstance(doc.get("versions"), dict):
            raise ValueError("no versions object")
    except (OSError, ValueError) as error:
        raise StoreError(f"{path}: unreadable round-copy record ({error})") from error
    return doc


def held_elsewhere(root: Path, ref: StoreRef) -> frozenset[str]:
    """The manifest paths of ``ref`` this round copy does not hold (empty for a full store,
    or a version it lists in full). A record for another manifest of the same id is refused."""
    doc = read(root)
    if doc is None:
        return frozenset()
    entry = doc["versions"].get(entry_key(ref.kind, ref.dataset, ref.version))
    if entry is None:
        return frozenset()
    if entry.get("manifest_sha256") != ref.manifest_sha256:
        raise StoreError(
            f"{Path(root) / ROUND_COPY}: {ref} is listed with manifest "
            f"{entry.get('manifest_sha256')}, not {ref.manifest_sha256}"
        )
    return frozenset(entry.get("absent") or ())


@dataclass
class RoundCopy:
    """A round copy being added to: versions are written whole or not at all."""

    root: Path
    doc: dict[str, Any] = field(default_factory=dict)

    @property
    def versions(self) -> dict[str, Any]:
        versions: dict[str, Any] = self.doc["versions"]
        return versions

    @classmethod
    def open_or_create(cls, root: Path, *, site: str, site_store: str) -> RoundCopy:
        from af.store.store import Store

        root = Path(root)
        if not root.exists():
            Store.create(root)
            doc: dict[str, Any] = {"site": site, "site_store": site_store, "versions": {}}
        else:
            Store.open(root)
            found = read(root)
            if found is None:
                raise StoreError(f"{root} is a full store, not a round copy: nothing is added")
            if (found.get("site"), found.get("site_store")) != (site, site_store):
                raise StoreError(
                    f"{root} copies {found.get('site')}:{found.get('site_store')}, "
                    f"not {site}:{site_store}"
                )
            doc = found
        return cls(root, doc)

    def add(self, versions: Mapping[str, Mapping[str, Any]], sources: Mapping[str, Path]) -> None:
        """Copy each version's fetched files from its source store (already checked by the
        caller), then record it. A version already here gains only files it lacked."""
        from af.store.store import Store

        for k, e in sorted(versions.items()):
            self._add_one(k, e, Path(sources[k]))
        tmp = self.root / f".{ROUND_COPY}.tmp"
        tmp.write_text(json.dumps(self.doc, indent=1, sort_keys=True) + "\n")
        tmp.replace(self.root / ROUND_COPY)
        store = Store.open(self.root)
        for e in versions.values():
            store.verify(StoreRef(e["kind"], e["dataset"], e["version"], e["manifest_sha256"]))

    def _add_one(self, k: str, e: Mapping[str, Any], source: Path) -> None:
        rel = Path(e["kind"]) / e["dataset"] / VERSIONS / e["version"]
        target, origin = self.root / rel, source / rel
        fetched = set(e["fetch"])
        if target.exists():
            old = self.versions.get(k)
            if old is None or old["manifest_sha256"] != e["manifest_sha256"]:
                raise StoreError(f"{target} exists but is not the round copy's {k}")
            new = sorted(p for p in fetched if not (target / p).exists())
            target.chmod(0o755)
            try:
                for p in new:
                    _copy(origin / p, target / p)
            finally:
                _read_only(target)
            absent = sorted(set(old["absent"]) - fetched)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = Path(tempfile.mkdtemp(prefix=".tmp-", dir=target.parent))
            for p in sorted(fetched):
                _copy(origin / p, tmp / p)
            data = (tmp / MANIFEST).read_bytes()
            if Manifest.from_bytes(data).sha256() != e["manifest_sha256"]:
                shutil.rmtree(tmp)
                raise StoreError(f"{k}: MANIFEST.json is not the one walked")
            _read_only(tmp)
            tmp.rename(target)
            absent = sorted(e["absent"])
        self.versions[k] = {"manifest_sha256": e["manifest_sha256"], "absent": absent,
                            "from": str(source)}  # fmt: skip


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def _read_only(directory: Path) -> None:
    for path in sorted(directory.rglob("*"), reverse=True):
        path.chmod(0o555 if path.is_dir() else 0o444)
    directory.chmod(0o555)
