"""What ``af place`` would place: the versions ``af fetch`` staged, finished and not yet held.

``af fetch`` (af.ops.remote fetch) stages each published version as
``<staging>/<kind>/<dataset>@<version>``, and writes ``DONE`` there only after its checks; a
directory without ``DONE`` is a fetch cut short and is listed as such, never placed. A version
the store already holds is listed as held. The placing itself is af.ops.fetch place, one
version at a time, unchanged.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

from af.ops.fetch import COPY
from af.ops.remote import DONE
from af.store.manifest import MANIFEST
from af.store.store import VERSIONS


@dataclass(frozen=True)
class Staged:
    kind: str
    dataset: str
    version: str
    path: Path
    done: bool
    manifest_sha256: str | None  # of the staged copy's MANIFEST.json; None when absent

    @property
    def label(self) -> str:
        return f"{self.kind}/{self.dataset}@{self.version}"


def staged(staging: Path) -> list[Staged]:
    """Every ``<kind>/<dataset>@<version>`` directory under ``staging``, by label."""
    found = []
    staging = Path(staging)
    if not staging.is_dir():
        return []
    for folder, dirs, _ in os.walk(staging):
        here = Path(folder)
        if "@" not in here.name or here == staging:
            continue
        dirs.clear()  # the staged copy itself is not searched
        rel = here.relative_to(staging).parts
        if len(rel) < 3:
            continue
        kind = rel[0]
        dataset, _, version = "/".join(rel[1:]).rpartition("@")
        manifest = here / COPY / kind / dataset / VERSIONS / version / MANIFEST
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.is_file() else None
        found.append(Staged(kind, dataset, version, here, (here / DONE).is_file(), digest))
    return sorted(found, key=lambda s: s.label)


def held(store_root: Path, item: Staged) -> bool:
    return (Path(store_root) / item.kind / item.dataset / VERSIONS / item.version).is_dir()
