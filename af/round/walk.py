"""Which files of a store a round needs, walked from its pins (Q709: a round reads the server).

Standard library only, on purpose: the server runs this file under whatever python it has,
including a release older than this module, so it imports nothing from af. af.round.download
runs the same walk over a laptop store for versions the server does not hold (Q711: tables and
sequences are made on the laptop).

A version id is the first 16 hex of the sha256 of its stored MANIFEST.json, so a copy found
anywhere is checked by hashing that one file: a MANIFEST.json that does not hash to the id it
is filed under is refused, never walked past.

The request (JSON) names the pins:

    {"pins": [{"kind": "chains", "dataset": "lab/h3-x/main", "version": "<16 hex>",
               "until_table": null, "nearest_sequences": false}, ...]}

What is wanted, per version:
- every version (pins and everything upstream, via PROVENANCE.json ``inputs[].store``, which
  also names chain seeds and continuations): MANIFEST.json and PROVENANCE.json; chains also
  chain.json;
- a chain pin: the drawn step's step.json and chosen chart (its last step, or the step whose
  table is ``until_table``) and the last step's step.json and chosen chart (af.report.howmade);
- a tree pin: tree.json, nodes.parquet, and tree.nwk where the version has one;
- ``nearest_sequences``: every sequences/*.parquet of the nearest sequences version upstream
  (af.tree.draw.ae_weekly).

Usage (server or laptop): python3 walk.py <store root> <request.json> <out dir>
Writes <out>/walk.json and <out>/files.txt (paths relative to the store root, for rsync
--files-from). Exit 0 with versions the store does not hold listed under "not_held" (walk.json):
the caller decides whether that is fatal. Exit 1 on anything malformed.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import deque
from pathlib import Path
from typing import Any

MANIFEST = "MANIFEST.json"
PROVENANCE = "PROVENANCE.json"
CHAIN = "chain.json"
STEP = "step.json"
RESERVED = (MANIFEST, PROVENANCE)  # in every version, listed in no manifest
TREE_FILES = ("tree.json", "nodes.parquet")
TREE_OPTIONAL = ("tree.nwk",)
VERSION_HEX = 16


class WalkError(Exception):
    """The request or a stored record is not what the walk can trust: nothing is written."""


def key(kind: str, dataset: str, version: str) -> str:
    return f"{kind}/{dataset}@{version}"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Walk:
    """The walk over one store: ``held`` maps each version key to its wanted files."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.held: dict[str, dict[str, Any]] = {}
        self.not_held: dict[str, dict[str, str]] = {}

    def vdir(self, kind: str, dataset: str, version: str) -> Path:
        return self.root / kind / dataset / "versions" / version

    def manifest(self, kind: str, dataset: str, version: str) -> dict[str, Any] | None:
        """The version's manifest, checked against its id; None if this store lacks it."""
        path = self.vdir(kind, dataset, version) / MANIFEST
        if not path.is_file():
            return None
        data = path.read_bytes()
        digest = _sha256(data)
        if digest[:VERSION_HEX] != version:
            raise WalkError(f"{path}: hashes to {digest[:VERSION_HEX]}, not {version}")
        doc = json.loads(data)
        return {"sha256": digest, "files": {f["path"]: f for f in doc["files"]}}

    def want(self, k: str, paths: list[str]) -> None:
        """Add ``paths`` to what is fetched of ``k``, each with the sha256 it must have: the
        manifest's line, or for MANIFEST.json and PROVENANCE.json (listed in no manifest) the
        file's own hash here, which the copy is checked against."""
        entry = self.held[k]
        vdir = self.vdir(entry["kind"], entry["dataset"], entry["version"])
        for p in paths:
            if p in entry["fetch"]:
                continue
            if p in RESERVED:
                path = vdir / p
                if not path.is_file():
                    raise WalkError(f"{k}: has no {p}")
                entry["fetch"][p] = _sha256(path.read_bytes())
            elif p in entry["manifest_files"]:
                entry["fetch"][p] = entry["manifest_files"][p]["sha256"]
            else:
                raise WalkError(f"{k}: wants {p}, which its manifest does not list")

    def visit(self, kind: str, dataset: str, version: str, expect_sha: str | None) -> bool:
        """Record a version's always-wanted files; False if this store does not hold it."""
        k = key(kind, dataset, version)
        if k in self.held:
            return True
        if k in self.not_held:
            return False
        found = self.manifest(kind, dataset, version)
        if found is None:
            self.not_held[k] = {"kind": kind, "dataset": dataset, "version": version,
                                "manifest_sha256": expect_sha or ""}  # fmt: skip
            return False
        if expect_sha is not None and found["sha256"] != expect_sha:
            raise WalkError(f"{k}: manifest sha256 {found['sha256']}, cited as {expect_sha}")
        self.held[k] = {"kind": kind, "dataset": dataset, "version": version,
                        "manifest_sha256": found["sha256"], "manifest_files": found["files"],
                        "fetch": {}}  # fmt: skip
        self.want(k, [*RESERVED] + ([CHAIN] if kind == "chains" else []))
        return True

    def upstream(self, k: str) -> list[dict[str, str]]:
        e = self.held[k]
        record = json.loads(
            (self.vdir(e["kind"], e["dataset"], e["version"]) / PROVENANCE).read_text()
        )
        refs = []
        for item in record.get("inputs", []):
            ref = item.get("store") if isinstance(item, dict) else None
            if ref is None:
                continue
            if not all(isinstance(ref.get(f), str) for f in ("kind", "dataset", "version")):
                raise WalkError(f"{k}: PROVENANCE input with a malformed store ref: {ref!r}")
            refs.append(ref)
        return refs

    def chain_steps(self, k: str, until_table: str | None) -> None:
        e = self.held[k]
        doc = json.loads((self.vdir(e["kind"], e["dataset"], e["version"]) / CHAIN).read_text())
        steps = doc.get("steps") or []
        if not steps:
            raise WalkError(f"{k}: chain.json has no steps")
        drawn = steps[-1]
        if until_table is not None:
            found = [s for s in steps if s.get("table_id") == until_table]
            if len(found) != 1:
                raise WalkError(f"{k}: until_table {until_table!r} matches {len(found)} steps")
            drawn = found[0]
        for step in (drawn, steps[-1]):
            directory = step["directory"]
            self.want(k, [f"{directory}/{STEP}", f"{directory}/{step['chosen_file']}"])

    def tree_files(self, k: str) -> None:
        files = self.held[k]["manifest_files"]
        self.want(k, list(TREE_FILES) + [p for p in TREE_OPTIONAL if p in files])

    def sequences_tables(self, k: str) -> None:
        files = self.held[k]["manifest_files"]
        tables = sorted(p for p in files if p.startswith("sequences/") and p.endswith(".parquet"))
        if not tables:
            raise WalkError(f"{k}: a sequences version with no sequences/*.parquet")
        self.want(k, tables)


def check_pin(pin: Any) -> dict[str, Any]:
    if not isinstance(pin, dict):
        raise WalkError(f"a pin is not an object: {pin!r}")
    for field in ("kind", "dataset", "version"):
        if not isinstance(pin.get(field), str) or not pin[field]:
            raise WalkError(f"pin {pin!r}: no {field}")
    if len(pin["version"]) != VERSION_HEX:
        raise WalkError(f"pin {pin!r}: version is not {VERSION_HEX} hex")
    return pin


def walk(root: Path, pins: list[dict[str, Any]]) -> Walk:
    """Every version reachable from ``pins`` in the store at ``root``, with its wanted files."""
    w = Walk(root)
    queue: deque[tuple[str, str, str, str | None]] = deque()
    for pin in map(check_pin, pins):
        if not w.visit(pin["kind"], pin["dataset"], pin["version"], None):
            continue
        k = key(pin["kind"], pin["dataset"], pin["version"])
        if pin["kind"] == "chains":
            w.chain_steps(k, pin.get("until_table"))
        elif pin["kind"] == "trees":
            w.tree_files(k)
        queue.append((pin["kind"], pin["dataset"], pin["version"], None))
    seen: set[str] = set()
    while queue:
        kind, dataset, version, _ = queue.popleft()
        k = key(kind, dataset, version)
        if k in seen or k not in w.held:
            continue
        seen.add(k)
        for ref in w.upstream(k):
            if w.visit(ref["kind"], ref["dataset"], ref["version"], ref.get("manifest_sha256")):
                queue.append((ref["kind"], ref["dataset"], ref["version"], None))
    for pin in pins:
        if (
            pin.get("nearest_sequences")
            and key(pin["kind"], pin["dataset"], pin["version"]) in w.held
        ):
            nearest = nearest_sequences(w, key(pin["kind"], pin["dataset"], pin["version"]))
            if nearest is None:
                raise WalkError(f"{pin['kind']}/{pin['dataset']}@{pin['version']}: no sequences "
                                "version upstream is held here")  # fmt: skip
            w.sequences_tables(nearest)
    return w


def nearest_sequences(w: Walk, start: str) -> str | None:
    """The nearest held sequences version upstream of ``start`` (breadth first)."""
    queue, seen = deque([start]), {start}
    while queue:
        k = queue.popleft()
        if w.held[k]["kind"] == "sequences" and k != start:
            return k
        for ref in w.upstream(k):
            up = key(ref["kind"], ref["dataset"], ref["version"])
            if up in w.held and up not in seen:
                seen.add(up)
                queue.append(up)
    return None


def versions(w: Walk) -> dict[str, dict[str, Any]]:
    """Each held version: what to fetch (path -> sha256) and what not (``absent``)."""
    return {
        k: {"kind": e["kind"], "dataset": e["dataset"], "version": e["version"],
            "manifest_sha256": e["manifest_sha256"], "fetch": dict(sorted(e["fetch"].items())),
            "absent": sorted(set(e["manifest_files"]) - set(e["fetch"]))}
        for k, e in sorted(w.held.items())
    }  # fmt: skip


def write(w: Walk, out: Path) -> None:
    held = versions(w)
    doc = {"store": str(w.root), "versions": held, "not_held": dict(sorted(w.not_held.items()))}
    out.mkdir(parents=True, exist_ok=False)
    (out / "walk.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    lines = [
        f"{e['kind']}/{e['dataset']}/versions/{e['version']}/{p}"
        for e in held.values()
        for p in e["fetch"]
    ]
    (out / "files.txt").write_text("".join(line + "\n" for line in sorted(lines)))


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: walk.py <store root> <request.json> <out dir (new)>", file=sys.stderr)
        return 1
    root, request, out = Path(argv[0]), Path(argv[1]), Path(argv[2])
    try:
        if not (root / "STORE.toml").is_file():
            raise WalkError(f"{root}: not a store (no STORE.toml)")
        pins = json.loads(request.read_text())["pins"]
        if not isinstance(pins, list) or not pins:
            raise WalkError(f"{request}: no pins")
        w = walk(root, pins)
        write(w, out)
    except (WalkError, OSError, ValueError, KeyError) as error:
        print(f"WALK STOP: {error}", file=sys.stderr)
        return 1
    files = sum(len(e["fetch"]) for e in w.held.values())
    print(f"WALKED {len(w.held)} versions held, {len(w.not_held)} not held, {files} files")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
