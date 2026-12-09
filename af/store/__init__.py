"""Store layout: raw, sequences, clades, tables, trees, chains, serology; snapshots, manifests.

Generated data lives in one store root outside git (path from config). Each kind holds
datasets; each dataset holds immutable, content-addressed versions, a CURRENT pointer,
an append-only HISTORY (the write-once cache is DORMANT since 5 Dec 2026).
See :mod:`af.store.store`.
"""

from af.store.busy import ReadGuard, StoreBusy
from af.store.manifest import Manifest
from af.store.ref import (
    KINDS,
    DatasetRetired,
    ExternalInput,
    NoSuchDataset,
    StoreError,
    StoreRef,
)
from af.store.snapshot import (
    check_refs,
    read_manifest,
    # read_snapshot,  DORMANT (5 Dec 2026): snapshots, never switched on
    write_manifest,
    # write_snapshot,  DORMANT (5 Dec 2026)
)
from af.store.store import Provenance, Store, VersionBuilder
from af.store.work import DatasetWork, PathsConfig, Work

__all__ = [
    "DatasetRetired",
    "NoSuchDataset",
    "DatasetWork",
    "PathsConfig",
    "ReadGuard",
    "StoreBusy",
    "Work",
    "KINDS",
    "ExternalInput",
    "Manifest",
    "Provenance",
    "Store",
    "StoreError",
    "StoreRef",
    "VersionBuilder",
    "check_refs",
    "read_manifest",
    # "read_snapshot",  # DORMANT (5 Dec 2026)
    "write_manifest",
    # "write_snapshot",  # DORMANT (5 Dec 2026)
]
