"""Relabel a published tree at another nomenclature pin, without rebuilding it.

    python -m af.tree.relabel <spec.toml> [--dry-run]

A clade rename (a nomenclature commit that only renames, or adds a clade) changes no topology and
no ancestral state, so it must not cost a CMAPLE build and an ASR. This reads a published tree
version back (af.tree.io.i6.read, the same path as af.tree.report_stage), runs the clade step
alone (af.tree.populate.assign_clades_to, the one copy of it) at the spec's pin, and publishes
the result as the next version of the **same** dataset, so the store's ``parent`` is the
relabelled version.

What it refuses, before anything is written:

- a source that is not its dataset's CURRENT (named by id; the child's parent is exactly it),
  except that a CURRENT which is itself a ``trees.relabel`` child of the source is superseded
  (a relabel redone with corrected code; recorded as ``supersedes``). Nothing else is;
- a store without the spec's marker, or a dataset a batch of another process holds (the store's
  publish check);
- a clone not at ``clade_pin``, or with local changes (as af.ops.job checks a build);
- a pin equal to the one the source was labelled at (nothing to relabel);
- an export that is not the one the source records (af.tree.report_stage.checked_alignment);
- a source that does not name exactly one sequences version, the export's, among its inputs.

Gates, on the relabelled files before publish:

- **relabel-only**: tree.nwk byte-identical; ancestral.parquet, excluded.json and every
  nodes.parquet column but the four clade columns equal to the source's; tree.json equal but
  for the clade fields (``clade_set_version``, ``clade_parents`` and the counts the clade step
  owns, :data:`af.tree.populate.CLADE_COUNTS`). Anything else that moved stops it.
- the populate gate af.ops.job runs (af.tree.gates.gate_populate): leaf total, the clade pin,
  clock slope, placement against its limit, the clade review and the sibling-conflict limits;
- the spec's trunk pairs (af.tree.gates.trunk_check) on the new labels;
- the child can be report-staged: it carries a populate step record with clock settings
  (af.tree.report_stage.source_clock_settings).

What it carries over from the source: the step record (``<file>.provenance.json``) of every file
it leaves byte-identical (``tree.nwk``), since that record still describes how the file was made;
and the source's sequences version, as an input, so the child's leaf ids are checked against the
sequence store as any tree's are (af.clades.from_tree.check_tree_identities).

PROVENANCE: step ``trees.relabel``; inputs the source version, its sequences version, the
nomenclature at the pin and the export's files; parameters say which stages were reused, both
clade set versions and any version superseded.
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from af.store import Provenance, Store, StoreRef
from af.store.ref import ExternalInput
from af.tree import gates
from af.tree.asr import get_backend
from af.tree.asr.base import Backend
from af.tree.io import i6
from af.tree.placement import limit_for, load_placement_limits
from af.tree.populate import (
    CLADE_COUNTS,
    CladeAssigner,
    PopulatedTree,
    af_clades_assigner,
    assign_clades_to,
)
from af.tree.report_stage import ReportStageError, checked_alignment, pinned, source_clock_settings
from af.tree.stages import CladeSource
from af.util.artefacts import PROVENANCE_SUFFIX
from af.util.config import load_config
from af.util.launch import launch_record

log = logging.getLogger(__name__)

KIND = "trees"
STEP = "trees.relabel"
LAUNCHER = "af.tree.relabel"
CLADE_COLUMNS = ("clade", "clade_support", "clade_unobservable", "clade_inherited")
"""The nodes.parquet columns the clade step writes; a relabel may change these and no other."""
CLADE_META = ("clade_set_version", "clade_parents")
"""The tree.json keys the clade step writes, besides its counts (CLADE_COUNTS)."""
REUSED = ["build", "asr", "populate (everything but the clade step)"]


class RelabelError(ValueError):
    pass


@dataclass(frozen=True)
class Trunk:
    """A clade and its parent, states its leaves carry, and how many may contradict one."""

    parent: str
    child: str
    states: list[str]
    limit: int


@dataclass(frozen=True)
class RelabelSpec:
    store: Path
    source: str
    """``<subtype>/<purpose>@<version>``: the published version to relabel, by id."""
    export: Path
    """The export directory the source was built from (alignment, leaves, export.json)."""
    nomenclature: Path
    """The directory holding the nomenclature clones; the clone is the one the source names."""
    clade_set: str
    """As in the run config (``A(H1N1)``): which clade set to load from the clone."""
    clade_pin: str
    clade_conflicts: Path
    placement_limits: Path
    trunk: list[Trunk] = field(default_factory=list)
    store_marker: str | None = None
    """A file the store must hold (``FIDELITY-STORE``), so a spec cannot write elsewhere."""
    notes: list[str] = field(default_factory=list)


def load_spec(path: Path) -> RelabelSpec:
    spec = load_config(Path(path), RelabelSpec)
    if len(spec.clade_pin) != 40:
        raise RelabelError(f"clade_pin {spec.clade_pin!r}: name the full commit (40 hex digits)")
    return spec


def clade_repository(meta: dict[str, Any]) -> tuple[str, str]:
    """The source's ``<repository>@<commit>`` (as af.tree.stages.CladeSource.version writes it)."""
    version = meta.get("clade_set_version")
    repository, at, commit = str(version).partition("@")
    if not at or not repository or not commit:
        raise RelabelError(f"the source records no clade set version ({version!r})")
    return repository, commit


def check_clone(clone: Path, pin: str) -> list[str]:
    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", "-C", str(clone), *args], capture_output=True, text=True, check=False
        )
        if done.returncode != 0:
            return f"(git failed: {done.stderr.strip()})"
        return done.stdout.strip()

    failed = []
    head = git("rev-parse", "HEAD")
    if head != pin:
        failed.append(f"{clone} is at {head}, not the clade pin {pin}")
    if git("status", "--porcelain"):
        failed.append(f"{clone} has local changes")
    return failed


def relabel(
    populated: PopulatedTree, assigner: CladeAssigner, backend: Backend | None
) -> PopulatedTree:
    """``populated`` with every clade call made again by ``assigner``. Nothing else changes.

    ``backend``: the ASR backend the source's states came from, for the gap-capability check
    (as populate passes it)."""
    states = populated.states
    if states is None:
        raise RelabelError("the source has no ancestral states, so its nodes cannot be labelled")
    leaves = populated.leaves

    def sequence_of(node: Any) -> str | None:
        if node.is_leaf:
            return leaves[node.name or ""].nucleotides
        return states.nucleotides.get(node.node_id)

    populated.clades = {}
    populated.clade_parents = {}
    populated.clade_set_version = None
    assign_clades_to(populated, assigner, sequence_of, backend=backend)
    return populated


def _table(path: Path, drop: Sequence[str] = ()) -> Any:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    return table.drop_columns([name for name in drop if name in table.column_names])


def _meta_without_clades(path: Path) -> dict[str, Any]:
    meta: dict[str, Any] = json.loads(path.read_text())
    for key in CLADE_META:
        meta.pop(key, None)
    counts = dict(meta.get("counts") or {})
    for key in CLADE_COUNTS:
        counts.pop(key, None)
    meta["counts"] = counts
    return meta


def _version_files(directory: Path) -> set[str]:
    """The I6 files; the store's own (MANIFEST, PROVENANCE, per-file provenance) are not."""
    return {
        p.name
        for p in directory.iterdir()
        if not p.name.startswith(("MANIFEST", "PROVENANCE")) and ".provenance" not in p.name
    }


def relabel_only(parent: Path, child: Path) -> list[str]:
    """What differs between the two versions' files beyond the clade fields (empty: nothing)."""
    moved: list[str] = []
    names = _version_files(parent)
    for name in sorted(names ^ _version_files(child)):
        moved.append(f"{name}: in only one of the two versions")
    if (parent / i6.TREE_FILE).read_bytes() != (child / i6.TREE_FILE).read_bytes():
        moved.append(f"{i6.TREE_FILE}: the topology or branch lengths changed")
    ancestral = parent / i6.ANCESTRAL_FILE, child / i6.ANCESTRAL_FILE
    if (
        i6.ANCESTRAL_FILE in names
        and ancestral[1].exists()
        and not _table(ancestral[0]).equals(_table(ancestral[1]))
    ):
        moved.append(f"{i6.ANCESTRAL_FILE}: the ancestral states changed")
    if i6.EXCLUDED_FILE in names and (child / i6.EXCLUDED_FILE).exists():
        before_excluded = json.loads((parent / i6.EXCLUDED_FILE).read_text())
        if before_excluded != json.loads((child / i6.EXCLUDED_FILE).read_text()):
            moved.append(f"{i6.EXCLUDED_FILE}: changed")
    before = _table(parent / i6.NODES_FILE, CLADE_COLUMNS)
    after = _table(child / i6.NODES_FILE, CLADE_COLUMNS)
    if before.schema != after.schema:
        moved.append(f"{i6.NODES_FILE}: the columns changed")
    else:
        for column in before.column_names:
            if not before[column].equals(after[column]):
                moved.append(f"{i6.NODES_FILE}: column {column!r} changed")
    old, new = (
        _meta_without_clades(parent / i6.META_FILE),
        _meta_without_clades(child / i6.META_FILE),
    )
    for key in sorted(set(old) | set(new)):
        if old.get(key) != new.get(key):
            moved.append(f"{i6.META_FILE}: {key!r} changed")
    return moved


def leaf_clades(populated: PopulatedTree) -> dict[str, str | None]:
    """Each leaf's clade by node id (None: no call, or no clade)."""
    calls = populated.clades
    return {
        node.id_hex: calls[node.id_hex].clade if node.id_hex in calls else None
        for node in populated.tree.leaves()
    }


def label_changes(
    before: Mapping[str, str | None], after: Mapping[str, str | None]
) -> Counter[tuple[str | None, str | None]]:
    """(old, new) -> leaves, over the leaves of both: what a relabel did, rename by rename."""
    if before.keys() != after.keys():
        raise RelabelError("the relabelled tree does not hold the same leaves")
    return Counter((before[key], after[key]) for key in before)


def _relabel_of(store: Store, current: StoreRef, ref: StoreRef) -> bool:
    """Is ``current`` a version this tool published from ``ref``?"""
    provenance = json.loads((store.version_dir(current) / "PROVENANCE.json").read_text())
    source = (provenance.get("parameters") or {}).get("relabelled_from") or {}
    return (
        provenance.get("step") == STEP
        and source.get("version") == ref.version
        and source.get("manifest_sha256") == ref.manifest_sha256
    )


def check_source(store: Store, source: str) -> tuple[StoreRef, StoreRef | None]:
    """``source`` (dataset@version) as a verified ref, and the version the child supersedes.

    The source must be CURRENT; or CURRENT must be a relabel of it, which the new child then
    supersedes (returned second). Any other CURRENT is refused.
    """
    ref = pinned(store, KIND, source)
    current = store.current(KIND, ref.dataset)
    if current is not None and current.version == ref.version:
        return ref, None
    if current is not None and _relabel_of(store, current, ref):
        return ref, current
    raise RelabelError(
        f"{KIND}/{ref.dataset}@{ref.version} is not the dataset's CURRENT "
        f"({None if current is None else current.version}), and CURRENT is not a relabel of it: "
        "a relabel publishes the next version, so it starts from the newest one"
    )


def parent_sequences(version: Path, meta: dict[str, Any]) -> StoreRef:
    """The one sequences version the source names as an input, which must be its export's."""
    provenance = json.loads((version / "PROVENANCE.json").read_text())
    named = [
        StoreRef.from_json(item["store"])
        for item in provenance.get("inputs", [])
        if isinstance(item, dict) and item.get("store", {}).get("kind") == "sequences"
    ]
    if len(named) != 1:
        raise RelabelError(
            f"{version}: the source names {len(named)} sequences inputs, not exactly one; "
            "its relabel could not say which sequences its leaves are"
        )
    recorded = (meta.get("source") or {}).get("sequences")
    if named[0].to_json() != recorded:
        raise RelabelError(
            f"{version}: its sequences input {named[0].dataset}@{named[0].version} is not the "
            f"export's ({recorded})"
        )
    return named[0]


def carry_step_records(parent: Path, child: Path) -> list[str]:
    """Copy the source's step record of each file the relabel left byte-identical.

    The record says how that file was made (and, for the populate step, with which clock
    thresholds, which the report stage reads back); for an unchanged file it is still true.
    A changed file's record would not be, so it is not carried.
    """
    carried = []
    for record in sorted(parent.glob("*" + PROVENANCE_SUFFIX)):
        name = record.name[: -len(PROVENANCE_SUFFIX)]
        same = (child / name).is_file() and (child / name).read_bytes() == (
            parent / name
        ).read_bytes()
        if same:
            shutil.copyfile(record, child / record.name)
            carried.append(record.name)
    return carried


def write_version(
    result: PopulatedTree, directory: Path, meta: dict[str, Any], source: Path
) -> list[str]:
    """The child's files in ``directory``; returns the step records carried from ``source``."""
    i6.write(result, directory, meta["purpose"], meta.get("source"))
    return carry_step_records(source, directory)


def publish(
    store: Store,
    result: PopulatedTree,
    ref: StoreRef,
    meta: dict[str, Any],
    inputs: Sequence[StoreRef | ExternalInput],
    parameters: dict[str, Any],
    started: datetime.datetime,
    launch: dict[str, Any] | None,
    check: Callable[[Path], None],
    source_dir: Path,
) -> StoreRef:
    """Write the relabelled version, run ``check`` on its files, and publish it as the child of
    ``ref``. If ``check`` raises, nothing is published (the store discards the build)."""
    with store.build(KIND, ref.dataset) as builder:
        write_version(result, builder.path, meta, source_dir)
        check(builder.path)
        leaves, internal = result.tree.count()
        summary = {
            "leaves": leaves,
            "internal_nodes": internal,
            "branch_scale": result.branch_scale,
            "relabelled_from": ref.to_json(),
            "clade_set_version": result.clade_set_version,
        }
        provenance = Provenance(
            step=STEP,
            inputs=(ref, *inputs),
            parameters=parameters,
            started=started,
            finished=datetime.datetime.now(datetime.UTC),
            launch=launch,
        )
        child = builder.publish(provenance, summary=summary)
    if child.version == ref.version:
        raise RelabelError(f"the relabelled tree is identical to {ref.version}: nothing changed")
    return child


def run(spec_path: Path, *, dry_run: bool) -> StoreRef | None:
    started = datetime.datetime.now(datetime.UTC)
    spec = load_spec(spec_path)
    for note in spec.notes:
        log.info("NOTE: %s", note)
    store = Store.open(spec.store)
    if spec.store_marker is not None and not (store.root / spec.store_marker).is_file():
        raise RelabelError(f"{store.root} has no {spec.store_marker}: not the store this is for")
    ref, superseded = check_source(store, spec.source)
    version = store.version_dir(ref)
    meta = i6.read_metadata(version)
    repository, old_pin = clade_repository(meta)
    if old_pin == spec.clade_pin:
        raise RelabelError(f"{ref} is already labelled at {old_pin}: nothing to relabel")
    clades = CladeSource(spec.clade_set, spec.nomenclature / repository, spec.clade_pin)
    failed = check_clone(clades.clone, spec.clade_pin)
    if failed:
        raise RelabelError("; ".join(failed))
    alignment, _ = checked_alignment(meta, spec.export)
    sequences = parent_sequences(version, meta)
    if superseded is not None:
        print(f"supersedes {superseded} (a relabel of {ref.version})", flush=True)
    log.info("reading %s", ref)
    populated = i6.read(version, alignment)
    log.info("labelling %d nodes at %s", sum(1 for _ in populated.tree.preorder()), clades.version)
    assert populated.states is not None  # i6.read gives states whenever tree.json has an asr
    before = leaf_clades(populated)
    result = relabel(
        populated, af_clades_assigner(clades.load()), get_backend(populated.states.backend)
    )
    changes = label_changes(before, leaf_clades(result))
    moved_leaves = sum(n for (old, new), n in changes.items() if old != new)
    print(f"leaves relabelled: {moved_leaves:,} of {len(before):,}", flush=True)
    for (old, new), n in sorted(changes.items(), key=lambda item: -item[1]):
        if old != new:
            print(f"  {old} -> {new}: {n:,}", flush=True)
    placement = limit_for(load_placement_limits(spec.placement_limits), meta["subtype"])
    export_json = spec.export / "export.json"

    def check(directory: Path) -> None:
        moved = relabel_only(version, directory)
        print(f"relabel-only: {'PASS' if not moved else 'FAIL'}", flush=True)
        for line in moved:
            print(f"  {line}", flush=True)
        problems = [f"relabel-only: {line}" for line in moved]
        report = gates.gate_populate(
            directory,
            export_json,
            spec.clade_conflicts,
            spec.clade_pin,
            placement=placement.min_correlation,
        )
        print(report.text().rstrip(), flush=True)
        if not report.passed:
            problems.append(report.verdict)
        for pair in spec.trunk:
            trunk = gates.trunk_check(
                directory,
                pair.parent,
                pair.child,
                gates.parse_states(pair.states),
                limit=pair.limit,
            )
            print(trunk.text().rstrip(), flush=True)
            if not trunk.passed:
                problems.append(f"trunk {pair.parent} > {pair.child}: {trunk.verdict}")
        try:
            source_clock_settings(directory)
            print("report-stage clock record: PASS", flush=True)
        except ReportStageError as error:
            print(f"report-stage clock record: FAIL ({error})", flush=True)
            problems.append(f"no clock record for the report stage: {error}")
        if problems:
            raise RelabelError("not published:\n  " + "\n  ".join(problems))

    inputs: list[StoreRef | ExternalInput] = [sequences, clades.provenance()]
    inputs += [ExternalInput.of(spec.export / name) for name in EXPORT_FILES]
    parameters = {
        "relabelled_from": ref.to_json(),
        "reused": REUSED,
        "clade_set_version": {"from": meta["clade_set_version"], "to": clades.version},
        "trunk": [vars(pair) for pair in spec.trunk],
        "leaves_relabelled": moved_leaves,
        "supersedes": None if superseded is None else superseded.to_json(),
    }
    if dry_run:
        # Written and gated outside the store: a dry run writes nothing there, not even a build.
        with tempfile.TemporaryDirectory(prefix="af-relabel-") as scratch:
            carried = write_version(result, Path(scratch), meta, version)
            print(f"step records carried: {carried}", flush=True)
            check(Path(scratch))
        parent = ref if superseded is None else superseded
        print(f"dry run: all gates pass; nothing published (relabels {ref}; parent {parent})")
        return None
    child = publish(
        store,
        result,
        ref,
        meta,
        inputs,
        parameters,
        started,
        launch_record(LAUNCHER, spec_path),
        check,
        version,
    )
    if superseded is not None and child.version == superseded.version:
        raise RelabelError(f"the relabel is identical to {superseded.version}: nothing superseded")
    parent = ref if superseded is None else superseded
    print(f"published {child} (relabels {ref.version}, parent {parent.version}, {clades.version})")
    return child


EXPORT_FILES = ("alignment.fasta", "leaves.parquet", "export.json")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m af.tree.relabel", description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="label and gate; do not publish")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        run(args.spec, dry_run=args.dry_run)
    except RelabelError as error:
        print(f"STOP: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
