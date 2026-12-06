"""``python -m af.store retire STORE KIND DATASET --decided TEXT [--dry-run]``.

Retire a dataset (:meth:`af.store.store.Store.retire`): from then on ``Store.current`` refuses
it, so nothing builds from it by accident, and ``Store.list_datasets`` leaves it out, naming it
and counting it. Nothing is deleted or moved: its versions, CURRENT file and history stay, a
version still resolves by id (old provenance and report manifests keep working), and a later
publish of the dataset ends the retirement. The one write is a ``retired`` line in
HISTORY.jsonl, so a store merge carries it.

``--dry-run`` writes nothing and prints what would happen.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from af.store.ref import check_dataset, check_kind
from af.store.store import RETIRED, Store


def describe(store: Store, kind: str, dataset: str) -> list[str]:
    """What the dataset holds now: CURRENT, the number of versions, the last history event."""
    directory = store.dataset_dir(kind, dataset)
    current = store._current_id(kind, dataset)
    versions = directory / "versions"
    count = sum(1 for v in versions.iterdir() if v.is_dir()) if versions.is_dir() else 0
    history = store.history(kind, dataset)
    last = history[-1] if history else {}
    return [
        f"store    {store.root}",
        f"dataset  {kind}/{dataset}",
        f"CURRENT  {current}",
        f"versions {count} (all kept)",
        f"history  {len(history)} event(s); last: {last.get('event')} {last.get('version')}"
        f" {last.get('created')}",
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m af.store retire", description=__doc__.split("\n\n")[1]
    )
    parser.add_argument("store", type=Path)
    parser.add_argument("kind")
    parser.add_argument("dataset")
    parser.add_argument("--decided", required=True, help="who decided it, when and why")
    parser.add_argument("--dry-run", action="store_true", help="write nothing; say what it does")
    args = parser.parse_args(argv)
    store = Store.open(args.store)
    kind, dataset = check_kind(args.kind), check_dataset(args.dataset)
    for line in describe(store, kind, dataset):
        print(line)
    in_force = store.retirement(kind, dataset)
    if in_force is not None:
        print(f"STOP: already retired: {json.dumps(in_force, sort_keys=True)}")
        return 1
    if store._current_id(kind, dataset) is None:
        print(f"STOP: no such dataset (no CURRENT): {kind}/{dataset}")
        return 1
    if args.dry_run:
        print(f"DRY RUN: would append one {RETIRED!r} event to HISTORY.jsonl, decided:")
        print(f"  {args.decided}")
        print("  then current() refuses it; @version refs still resolve; nothing else changes")
        return 0
    record = store.retire(kind, dataset, args.decided)
    print(f"RETIRED {kind}/{dataset} (was {record['version']}) at {record['created']}")
    return 0
