"""Where a comparison's numbers came from: the provenance sidecar beside ``COMPARISON.json``.

Written by :func:`af.report.compare.run.main`, read by :mod:`af.report.compare.aggregate`. It knows
nothing about checks on purpose: the comparison must never fail because the cross-round view has
not yet learnt a new check (27 Nov 2026: an import-time check here stopped every comparison).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

PROVENANCE_FILE = "COMPARISON.provenance.json"
PROVENANCE_FORMAT = 1


class ProvenanceError(ValueError):
    """A reference that cannot be pinned by hash."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_tree(root: Path) -> str:
    """One hash for every file under ``root``: relative path and content, in parsed path order.

    A reference snapshot is a directory, so hashing it file by file pins exactly what was compared
    against, whether or not it carries its own SHA256SUMS.
    """
    files = sorted(
        (p for p in root.rglob("*") if p.is_file()), key=lambda p: p.relative_to(root).parts
    )
    if not files:
        raise ProvenanceError(f"{root}: no files to hash")
    digest = hashlib.sha256()
    for p in files:
        digest.update("/".join(p.relative_to(root).parts).encode() + b"\0")
        digest.update(sha256_file(p).encode() + b"\n")
    return digest.hexdigest()


def provenance(
    comparison: Path,
    record_path: Path,
    record: dict[str, Any],
    reference: Path,
    limits_path: Path,
    adoption_status: str,
    match: str,
    compared_by: dict[str, Any],
) -> dict[str, Any]:
    """What a round's number came from: reference, build, limits and the comparing af.

    ``SHA256SUMS`` beside or above the reference (the freeze's own manifest) is recorded too, so the
    snapshot can be traced to the freeze that made it. Paths are recorded resolved: a relative
    ``limits/validation/limits.toml`` would not say whose round it belongs to, which
    :func:`af.report.compare.aggregate.read_round` checks.
    """
    sums = next(
        (d / "SHA256SUMS" for d in (reference, reference.parent) if (d / "SHA256SUMS").is_file()),
        None,
    )
    return {
        "format": PROVENANCE_FORMAT,
        "comparison_sha256": sha256_file(comparison),
        "reference": {
            "path": str(reference.resolve()),
            "tree_sha256": sha256_tree(reference),
            "sha256sums": str(sums.resolve()) if sums else None,
            "sha256sums_sha256": sha256_file(sums) if sums else None,
        },
        "build": {
            "record": str(record_path.resolve()),
            "sha256": sha256_file(record_path),
            "report": record.get("report"),
            "built": record.get("built"),
            "af_commit": (record.get("af") or {}).get("commit"),
            "af_dirty": (record.get("af") or {}).get("dirty"),
            "af_release": ((record.get("af") or {}).get("release") or {}).get("commit"),
        },
        "limits": {
            "path": str(limits_path.resolve()),
            "sha256": sha256_file(limits_path),
            "adoption_status": adoption_status,
        },
        "match": match,
        "compared_by": {k: compared_by.get(k) for k in ("version", "commit", "dirty", "release")},
    }


def write_provenance(out: Path, prov: dict[str, Any]) -> Path:
    path = out / PROVENANCE_FILE
    path.write_text(json.dumps(prov, indent=1) + "\n")
    return path
