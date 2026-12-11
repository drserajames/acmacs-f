"""A round's copy of its pinned versions, read from the server's main store (Q709, Q710, Q713).

Sarah, Q709: "The rounds don't read from local, they read from the server." Chains and trees
live in the server's one store (Q713); a round never reads a laptop store for them. Its copy is
a store at ``<round>/store`` holding only what the round reads of each pinned version and of
every version upstream of it (af.round.walk says which files), with ``ROUND-COPY.json`` naming
every manifest file it does not hold (af.store.roundcopy): af.store verifies such a copy.

Two steps, because agents never log in to the server:

1. ``line``: write a request (the pins), and a line Sarah runs. The line ships af.round.walk
   (standard library only, sha256-pinned) to the server, runs it there as a one-CPU job on the
   site's partition (never a login node), and copies back walk.json, files.txt and exactly the
   files listed, into ``<download>/staging``.
2. ``place``: check every copied file against the sha256 the walk recorded (the manifest's line,
   or for MANIFEST.json and PROVENANCE.json the server's own hash), and each MANIFEST.json
   against its version id; then add the versions to the round copy. A version the server does
   not hold is taken from a laptop store named with ``--laptop-store`` only if its kind is made
   on the laptop (Q711: tables, sequences, clades, serology, raw); a chain or tree the server
   does not hold is fatal (Q713). Nothing is written unless everything checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from af.ops.line import Site, load_site
from af.round import walk as walk_module
from af.store import StoreError
from af.store.roundcopy import RoundCopy

REQUEST = "request.json"
SUMS = "SHA256SUMS"
WALK_FILE = "walk.py"
LINE = "download-line.txt"
STAGING = "staging"
OUT = "out"
SERVER_KINDS = frozenset({"chains", "trees"})  # Q713: these live on the server only
LAPTOP_KINDS = frozenset({"tables", "sequences", "clades", "serology", "raw"})  # Q711


class DownloadError(RuntimeError):
    """A check failed: nothing was added to the round copy."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------- line


def request(pins: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The walk's request: each pin checked as the walk will check it."""
    checked = [walk_module.check_pin(dict(p)) for p in pins]
    if not checked:
        raise DownloadError("no pins: nothing to download")
    return {"pins": checked}


def round_pins(pins: dict[str, str], maps_configs: Sequence[Path]) -> list[dict[str, Any]]:
    """A round's pins as the walk takes them: each chain with every ``chain_until`` table a map
    of the round draws it at (its last step otherwise; the walk always adds the last step)."""
    from af.map.roundconfig import load_maps_config

    until: dict[str, set[str | None]] = {}
    for path in maps_configs:
        config, _ = load_maps_config(path)
        for m in config.maps:
            if m.chain:
                table = m.chain_until.table if m.chain_until else None
                until.setdefault(m.chain, set()).add(table)
    out: list[dict[str, Any]] = []
    for dataset, version in sorted(pins.items()):
        kind, _, name = dataset.partition("/")
        tables = sorted(until.get(name, {None}), key=lambda t: (t is not None, t or ""))
        for table in tables if kind == "chains" else [None]:
            out.append({"kind": kind, "dataset": name, "version": version, "until_table": table})
    return out


def write_line(pins: Sequence[dict[str, Any]], site: Site, out: Path, name: str) -> Path:
    """Write ``out`` (new): the request, the walk, their sums and the line. Returns the line."""
    if site.store is None:
        raise DownloadError("the site names no store (Q713: the download reads its one store)")
    if not name.replace("-", "").isalnum():
        raise DownloadError(f"name {name!r}: letters, digits and '-' only")
    if out.exists():
        raise DownloadError(f"{out} exists")
    out.mkdir(parents=True)
    (out / REQUEST).write_text(
        json.dumps({**request(pins), "site": site.host}, indent=1, sort_keys=True) + "\n"
    )
    shutil.copyfile(walk_module.__file__, out / WALK_FILE)
    sums = "".join(f"{_sha256(out / f)}  {f}\n" for f in (REQUEST, WALK_FILE))
    (out / SUMS).write_text(sums)
    remote = f"{site.root}/downloads/{name}"
    python = f"{site.root}/releases/{site.release}/bin/python"
    host, q = site.host, shlex.quote
    srun = shlex.join(["srun", "-p", site.partition, "-N1", "-n1", "-c1",
                       f"--exclude={','.join(site.exclude)}"])  # fmt: skip
    guard = "; ".join([
        f"test -f {q(site.store + '/STORE.toml')} || {{ echo 'STOP: not a store'; exit 4; }}",
        f"test -x {q(python)} || {{ echo 'STOP: no release {site.release}'; exit 2; }}",
        f"test ! -e {q(remote)} || {{ echo 'STOP: {remote} exists'; exit 3; }}",
        f"mkdir -p {q(remote)}",
    ])  # fmt: skip
    run = (
        f"cd {q(remote)} && sha256sum -c --quiet {SUMS} && cd /tmp && "
        f"{srun} {q(python)} -I {q(remote + '/' + WALK_FILE)} {q(site.store)} "
        f'{q(remote + "/" + REQUEST)} {q(remote + "/" + OUT)}; echo "== WALK EXIT=$?"'
    )
    ssh = "ssh -o ServerAliveInterval=30"
    steps = [
        f"cd {q(str(out))}",
        f"shasum -a 256 -c --quiet {SUMS}",
        f"{ssh} {host} {q(guard)} </dev/null",
        f"rsync -a -e {q(ssh)} {REQUEST} {WALK_FILE} {SUMS} {host}:{q(remote + '/')}",
        f"{ssh} {host} {q(run)} </dev/null | tee walk.log",
        "grep -qx '== WALK EXIT=0' walk.log",
        f"rsync -a -e {q(ssh)} {host}:{q(remote + '/' + OUT + '/')} {OUT}/",
        f"rsync -a -e {q(ssh)} --files-from={OUT}/files.txt "
        f"{host}:{q(site.store + '/')} {STAGING}/",
        "echo '== DOWNLOADED'",
    ]
    text = (
        f"# DOWNLOAD line ({name}): {len(pins)} pin(s) from {host}:{site.store}, walked on a\n"
        f"# compute node ({site.partition}, 1 CPU, excluding {','.join(site.exclude)}).\n"
        f"# Then: python -m af.round.download place {out} --into <round>/store\n"
        "{ " + " && ".join(steps) + "; } 2>&1 | tee " + q(str(out / "download.log")) + "\n"
    )
    line = out / LINE
    line.write_text(text)
    return line


# ---------------------------------------------------------------------------------- place


def _check_copied(staging: Path, entry: dict[str, Any]) -> list[str]:
    vdir = staging / entry["kind"] / entry["dataset"] / "versions" / entry["version"]
    problems = []
    manifest = vdir / walk_module.MANIFEST
    if not manifest.is_file() or _sha256(manifest) != entry["manifest_sha256"]:
        problems.append(f"{walk_module.key(entry['kind'], entry['dataset'], entry['version'])}: "
                        "MANIFEST.json missing or not the walked one")  # fmt: skip
    for path, sha in entry["fetch"].items():
        copy = vdir / path
        if not copy.is_file():
            problems.append(
                f"{entry['kind']}/{entry['dataset']}@{entry['version']}: {path} not copied"
            )
        elif _sha256(copy) != sha:
            problems.append(
                f"{entry['kind']}/{entry['dataset']}@{entry['version']}: {path} differs"
            )
    return problems


def _laptop_walk(
    not_held: dict[str, dict[str, str]], stores: Sequence[Path]
) -> tuple[dict[str, Path], dict[str, Any]]:
    """The versions the server does not hold, and their upstream, from laptop stores (Q711).
    Each store is tried for what is still missing until nothing is, or no store adds one."""
    found: dict[str, Path] = {}
    got: dict[str, Any] = {}
    pending = dict(not_held)
    progress = True
    while pending and progress:
        progress = False
        for root in stores:
            if not pending:
                break
            w = walk_module.walk(Path(root), [
                {"kind": v["kind"], "dataset": v["dataset"], "version": v["version"]}
                for v in pending.values()
            ])  # fmt: skip
            for k, e in walk_module.versions(w).items():
                if k in got:
                    continue
                cited = pending.get(k, {}).get("manifest_sha256")
                if cited and cited != e["manifest_sha256"]:
                    raise DownloadError(
                        f"{k}: {root} holds manifest {e['manifest_sha256']}, cited {cited}"
                    )
                got[k], found[k] = e, Path(root)
                progress = True
            pending = {k: v for k, v in {**pending, **w.not_held}.items() if k not in got}
    server_only = sorted(k for k in {**not_held, **got} if k.split("/", 1)[0] in SERVER_KINDS)
    if server_only:
        raise DownloadError("not in the server's store (Q713: chains and trees live there): "
                            + ", ".join(server_only))  # fmt: skip
    if pending:
        raise DownloadError(
            "held neither by the server nor by a laptop store: " + ", ".join(sorted(pending))
        )
    return found, got


def place(download: Path, into: Path, laptop_stores: Sequence[Path]) -> RoundCopy:
    """Check the download in ``download`` and add its versions to the round copy ``into``."""
    doc = json.loads((download / OUT / "walk.json").read_text())
    staging = download / STAGING
    problems = [p for e in doc["versions"].values() for p in _check_copied(staging, e)]
    if problems:
        raise DownloadError("the copy is not the server's:\n  " + "\n  ".join(problems))
    sources: dict[str, Path] = {k: staging for k in doc["versions"]}
    versions = dict(doc["versions"])
    if doc["not_held"]:
        found, laptop = _laptop_walk(doc["not_held"], laptop_stores)
        sources |= found
        versions |= laptop
    asked = download / REQUEST
    site = json.loads(asked.read_text()).get("site", "server") if asked.is_file() else "server"
    copy = RoundCopy.open_or_create(into, site=site, site_store=doc["store"])
    copy.add(versions, sources)
    return copy


# ---------------------------------------------------------------------------------- main


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m af.round.download", description=__doc__.split("\n")[0]
    )
    commands = parser.add_subparsers(dest="command", required=True)
    line = commands.add_parser("line", help="write the request and the line that downloads it")
    line.add_argument("--site", type=Path, required=True)
    line.add_argument("--request", type=Path, required=True, help='JSON: {"pins": [...]}')
    line.add_argument("--out", type=Path, required=True, help="a new directory")
    line.add_argument("--name", required=True, help="the server-side directory name")
    put = commands.add_parser("place", help="check a download and add it to the round copy")
    put.add_argument("download", type=Path)
    put.add_argument("--into", type=Path, required=True)
    put.add_argument("--laptop-store", type=Path, action="append", default=[])
    args = parser.parse_args(argv)
    try:
        if args.command == "line":
            pins = json.loads(args.request.read_text())["pins"]
            path = write_line(pins, load_site(args.site), args.out, args.name)
            print(f"LINE {path}")
        else:
            copy = place(args.download, args.into, args.laptop_store)
            print(f"PLACED into {copy.root}: {len(copy.versions)} versions")
    except (DownloadError, StoreError, walk_module.WalkError, OSError, ValueError, KeyError) as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
