"""Bring one published version from a site's store into a local store, checked at every step.

    python -m af.ops.fetch line --site SITE --site-store PATH --kind KIND --dataset D
                                --version V --staging DIR [--job STEM] [--also PATH ...]
    python -m af.ops.fetch place DIR --into STORE (--marker NAME | --live)

Two steps, because only a person connects to a site:

1. ``line`` prints a command for a person to run. It makes the staging directory (which must
   not exist), records what is fetched in ``FETCH.json``, has the site hash every file of the
   version, and copies the version, the dataset's HISTORY.jsonl and CURRENT, the job's
   directory (``--job``: its spec, run config and ``job-<id>.out``) and any ``--also`` files
   (a work area's build.json, say) into it. Nothing here connects.
2. ``place`` runs locally, on the staging directory, and writes only after every check:

   - every copied file's sha256 is the site's, and the site listed no file that is missing
     (the only check on PROVENANCE.json, which the manifest does not cover; the input
     check below reads it);
   - the manifest hashes to the version id, and every file matches the manifest (deep);
   - the site's HISTORY has exactly one ``published`` line for the version;
   - with ``--job``: the job's output says ``PUBLISHED <kind>/<dataset>@<version>`` and
     ``JOB EXIT=0``;
   - the target store holds ``--marker`` (a fidelity store's FIDELITY-STORE); writing to a
     store with no marker takes ``--live``, said on purpose;
   - no batch holds the target store (BUSY), and the version is not there already;
   - the target dataset is absent and the version is a first version (parent None), or the
     target dataset's CURRENT is the version's parent. Anything else is refused;
   - the dataset would not still read as retired once the version's lines join its HISTORY
     (a retirement made here after the site published the version sorts after it, and only
     publishing here ends it).

   Then the version is copied in with :func:`af.store.merge.merge_dataset` (re-hashed
   after the copy), its published line joins the dataset's HISTORY, and CURRENT moves to it.
   When the site retired the parent and then published this version into the dataset, the
   site's ``retired <parent>`` and ``unretired <version>`` lines come too, so this HISTORY
   says what the site's does.
   Before any write, every store input of the version's own kind (a seed tree: the chain
   it grew from, 05) must be held here with the same manifest, unless
   ``--allow-missing-inputs``; inputs of other kinds are listed, held or not.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Any

from af.ops.line import load_site
from af.store import Store, StoreError, busy
from af.store.manifest import MANIFEST, Manifest, verify_files
from af.store.merge import PUBLISHED, history_order, merge_dataset
from af.store.ref import StoreRef, check_dataset, check_kind
from af.store.store import (
    CURRENT,
    HISTORY,
    LAYOUT_VERSION,
    RETIRED,
    STORE_FILE,
    UNRETIRED,
    VERSIONS,
    retirement_in,
)
from af.util.artefacts import sha256_path

FETCH = "FETCH.json"
SITE_HASHES = "site/sha256.txt"
SITE_HISTORY = "site/HISTORY.jsonl"
SITE_CURRENT = "site/CURRENT"
COPY = "store"
"""The staged version, laid out as a store of one dataset (what the merge reads)."""


class FetchError(RuntimeError):
    """A check failed: nothing was written to the target store."""


def fetch_line(
    site_path: Path,
    site_store: str,
    kind: str,
    dataset: str,
    version: str,
    staging: Path,
    *,
    job: str | None = None,
    also: tuple[str, ...] = (),
) -> str:
    site = load_site(site_path)
    check_kind(kind)
    check_dataset(dataset)
    if len(version) != 16 or any(c not in "0123456789abcdef" for c in version):
        raise ValueError(f"version must be 16 hex digits, not {version!r}")
    if not site_store.startswith("/") or any(not p.startswith("/") for p in also):
        raise ValueError("site paths must be absolute")
    staging = Path(staging).resolve()
    remote = f"{site_store}/{kind}/{dataset}"
    local = staging / COPY / kind / dataset / VERSIONS / version
    record: dict[str, Any] = {
        "site": site.host,
        "site_store": site_store,
        "kind": kind,
        "dataset": dataset,
        "version": version,
        "job": None if job is None else f"{site.root}/ops/{job}",
        "also": list(also),
    }
    hashes = (
        f"cd {shlex.quote(remote)}/versions/{version} || exit 2; "
        "find . -type f -print0 | sort -z | xargs -0 sha256sum"
    )
    ssh = "ssh -o ServerAliveInterval=30"
    rsync = f"rsync -a -e {shlex.quote(ssh)}"
    q = shlex.quote
    steps = [
        f"{{ test ! -e {q(str(staging))} || {{ echo 'STOP: {staging} exists'; false; }}; }}",
        f"mkdir -p {q(str(local.parent))} {q(str(staging / 'site'))} {q(str(staging / 'meta'))}",
        f"printf '%s\\n' {q(json.dumps(record, sort_keys=True))} > {q(str(staging / FETCH))}",
        f"{ssh} {site.host} {q(hashes)} </dev/null > {q(str(staging / SITE_HASHES))}",
        f"{rsync} {site.host}:{q(f'{remote}/versions/{version}/')} {q(str(local))}/",
        f"{rsync} {site.host}:{q(f'{remote}/{HISTORY}')} {site.host}:{q(f'{remote}/{CURRENT}')} "
        f"{q(str(staging / 'site'))}/",
    ]
    if job is not None:
        job_dir = f"{site.root}/ops/{job}/"
        steps.append(f"{rsync} {site.host}:{q(job_dir)} {q(str(staging / 'job'))}/")
    for path in also:
        steps.append(f"{rsync} {site.host}:{q(path)} {q(str(staging / 'meta'))}/")
    steps.append(f"echo 'FETCHED to {staging}: now af.ops.fetch place it'")
    comment = [
        f"# af.ops fetch of {kind}/{dataset}@{version} from {site.host}:{site_store}: read-only "
        "on the site.",
        f"# Into the new staging directory {staging} (refused if it exists), with the site's "
        "hash of every file" + (f", job {job}'s directory" if job else "") + ".",
        "# Nothing reaches a store until: python -m af.ops.fetch place "
        f"{staging} --into STORE --marker NAME",
    ]
    return "\n".join([*comment, " && ".join(steps)]) + "\n"


def _site_hashes(staging: Path) -> dict[str, str]:
    hashes = {}
    for line in (staging / SITE_HASHES).read_text().splitlines():
        sha, _, path = line.partition("  ")
        hashes[path.removeprefix("./")] = sha
    if not hashes:
        raise FetchError(f"{staging / SITE_HASHES} lists no file: the site step failed")
    return hashes


def _published_line(staging: Path, version: str) -> dict[str, Any]:
    lines = [
        json.loads(line)
        for line in (staging / SITE_HISTORY).read_text().splitlines()
        if line.strip()
    ]
    published = [
        line for line in lines if line.get("event") == PUBLISHED and line.get("version") == version
    ]
    if len(published) != 1:
        raise FetchError(f"the site's history has {len(published)} published lines for {version}")
    return published[0]


def _job_says(staging: Path, kind: str, dataset: str, version: str) -> None:
    outs = sorted((staging / "job").glob("job-*.out"))
    text = "\n".join(path.read_text() for path in outs)
    lines = set(text.splitlines())
    if f"PUBLISHED {kind}/{dataset}@{version}" not in lines:
        raise FetchError(f"no job output says PUBLISHED {kind}/{dataset}@{version} ({len(outs)})")
    if "JOB EXIT=0" not in lines:
        raise FetchError("no job output says JOB EXIT=0")


def check_staging(staging: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Everything about the staged copy; returns FETCH.json and the version's published line."""
    record = json.loads((staging / FETCH).read_text())
    kind, dataset, version = record["kind"], record["dataset"], record["version"]
    directory = staging / COPY / kind / dataset / VERSIONS / version
    site = _site_hashes(staging)
    here = {
        str(path.relative_to(directory)): sha256_path(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }
    missing = sorted(set(site) - set(here))
    extra = sorted(set(here) - set(site))
    differ = sorted(p for p in set(site) & set(here) if site[p] != here[p])
    if missing or extra or differ:
        raise FetchError(
            f"the copy is not the site's: missing {missing}, extra {extra}, differ {differ}"
        )
    data = (directory / MANIFEST).read_bytes()
    if Manifest.from_bytes(data).sha256()[:16] != version:
        raise FetchError(f"{MANIFEST} does not hash to {version}")
    problems = verify_files(directory, Manifest.from_bytes(data), deep=True)
    if problems:
        raise FetchError("the copy does not match its manifest:\n  " + "\n  ".join(problems))
    published = _published_line(staging, version)
    if record.get("job") is not None:
        _job_says(staging, kind, dataset, version)
    return record, published


def _target_state(store: Store, kind: str, dataset: str, version: str, parent: str | None) -> str:
    here = store.dataset_dir(kind, dataset)
    if (here / VERSIONS / version).exists():
        raise FetchError(f"{kind}/{dataset}@{version} is in {store.root} already")
    if not here.exists():
        if parent is not None:
            raise FetchError(
                f"{kind}/{dataset} is not in {store.root}, and {version} is not a first "
                f"version (parent {parent}): fetch its parent first"
            )
        return "new dataset"
    current = (here / CURRENT).read_text().strip() if (here / CURRENT).is_file() else None
    if current is None or current != parent:
        raise FetchError(
            f"{kind}/{dataset} CURRENT in {store.root} is {current}, not {version}'s "
            f"parent {parent}"
        )
    return f"supersedes {current}"


def place(
    staging: Path,
    into: Path,
    *,
    marker: str | None,
    live: bool = False,
    allow_missing_inputs: bool = False,
) -> StoreRef:
    if (marker is None) == (not live):
        raise FetchError("name the target's --marker, or say --live for a store without one")
    staging = Path(staging).resolve()
    record, published = check_staging(staging)
    kind, dataset, version = record["kind"], record["dataset"], record["version"]
    store = Store.open(into)
    if marker is not None and not (store.root / marker).is_file():
        raise FetchError(f"{store.root} has no {marker}: not the store this fetch is for")
    held = [m.name for m in busy.live_markers(store.root)]
    if held:
        raise FetchError(f"{store.root} is held by batch(es) {', '.join(held)} (BUSY)")
    state = _target_state(store, kind, dataset, version, published.get("parent"))
    directory = staging / COPY / kind / dataset / VERSIONS / version
    inputs = _inputs_held(store, directory)
    missing = [line for line, here in inputs if not here and line.startswith(f"{kind}/")]
    if missing and not allow_missing_inputs:
        raise FetchError(
            f"{kind} input(s) not held in {store.root} with the same manifest: "
            f"{', '.join(missing)} (--allow-missing-inputs to place it anyway)"
        )
    lines = [*_site_retirement(staging, version, published.get("parent")), published]
    _not_left_retired(store, kind, dataset, version, lines)  # before the first write
    source = staging / COPY
    (source / STORE_FILE).write_text(f'layout = {LAYOUT_VERSION}\ncreated_by = "af.ops.fetch"\n')
    copy_dir = source / kind / dataset
    (copy_dir / HISTORY).write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in lines))
    (copy_dir / CURRENT).write_text(version + "\n")
    merge_dataset(  # re-checks _target_state's CURRENT under the dataset's lock
        store,
        [Store.open(source)],
        kind,
        dataset,
        current_from=Store.open(source),
        copy=True,
        expect_current=published.get("parent"),
    )
    ref = store.current(kind, dataset)
    if ref.version != version:
        raise FetchError(f"placed, but CURRENT is {ref.version}, not {version}")
    store.verify(ref)
    print(f"PLACED {kind}/{dataset}@{version} in {store.root} ({state}); verifies")
    for line, here in inputs:
        print(f"  input {line}: {'held here' if here else 'NOT HELD here'}")
    return ref


def _site_retirement(staging: Path, version: str, parent: str | None) -> list[dict[str, Any]]:
    """The site's retirement of the parent that this version ended, as its HISTORY says it:
    ``retired <parent>`` and ``unretired <version>``. Placed with the version, so the local
    HISTORY says what the site's does (a site that retired a dataset and then published into it
    again writes the pair). Nothing when the site wrote no such pair."""
    site = [
        json.loads(line)
        for line in (staging / SITE_HISTORY).read_text().splitlines()
        if line.strip()
    ]
    ended = [x for x in site if x.get("event") == UNRETIRED and x.get("version") == version]
    if parent is None or not ended:
        return []
    retired = [x for x in site if x.get("event") == RETIRED and x.get("version") == parent]
    return [*retired, *ended]


def _not_left_retired(
    store: Store, kind: str, dataset: str, version: str, lines: list[dict[str, Any]]
) -> None:
    """Refuse, before anything is written, a place whose merged HISTORY would still read as
    retired: the version would land and CURRENT move, and then reading it would fail (a local
    retirement dated after the version's publication sorts after it)."""
    merged = sorted([*store.history(kind, dataset), *lines], key=history_order)
    still = retirement_in(merged)
    if still is not None:
        raise FetchError(
            f"{kind}/{dataset} would still be retired after placing {version}: retired"
            f" {still.get('created')} (was {still.get('version')}): {still.get('decided')}."
            " Nothing written. A retirement made here, after the site published the version,"
            " ends only by publishing here."
        )


def _inputs_held(store: Store, version_dir: Path) -> list[tuple[str, bool]]:
    """Each store input in the version's PROVENANCE, and whether this store holds it."""
    path = version_dir / "PROVENANCE.json"
    if not path.is_file():
        return []
    found = []
    for item in json.loads(path.read_text()).get("inputs", []):
        if "store" not in item:
            continue
        other = StoreRef.from_json(item["store"])
        try:
            store.resolve(other)  # present, and the manifest hash is the one recorded
            held = True
        except StoreError:
            held = False
        found.append((f"{other.kind}/{other.dataset}@{other.version}", held))
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    line = commands.add_parser("line", help="print the command that copies from the site")
    line.add_argument("--site", type=Path, required=True)
    line.add_argument("--site-store", required=True)
    line.add_argument("--kind", required=True)
    line.add_argument("--dataset", required=True)
    line.add_argument("--version", required=True)
    line.add_argument("--staging", type=Path, required=True)
    line.add_argument("--job", help="the af.ops job's spec stem, to copy its directory too")
    line.add_argument("--also", action="append", default=[], help="another site file to copy")
    put = commands.add_parser("place", help="check the staged copy and place it in a store")
    put.add_argument("staging", type=Path)
    put.add_argument("--into", type=Path, required=True)
    target = put.add_mutually_exclusive_group(required=True)
    target.add_argument("--marker", help="a file the target store must hold")
    target.add_argument("--live", action="store_true", help="a store with no marker, on purpose")
    put.add_argument(
        "--allow-missing-inputs", action="store_true", help="place it without its seed held here"
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "line":
            text = fetch_line(
                args.site, args.site_store, args.kind, args.dataset, args.version, args.staging,
                job=args.job, also=tuple(args.also),
            )  # fmt: skip
            sys.stdout.write(text)
        else:
            place(
                args.staging, args.into, marker=args.marker, live=args.live,
                allow_missing_inputs=args.allow_missing_inputs,
            )  # fmt: skip
    except (ValueError, FetchError, StoreError) as error:
        print(f"STOP: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
