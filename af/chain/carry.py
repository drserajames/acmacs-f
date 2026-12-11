"""Carry a published chain's finished steps into an empty work area, so no step runs twice.

Sarah, 8 Dec 2026: "A chain should not re-run already run steps"; Q489 (6 Dec): "Resuming a
chain should be the default behaviour". A step is skipped when its work area holds a record
saying its inputs, parameters and outputs are unchanged (af.pipeline.record). That record
lives in the work area, so a chain continued on another machine, or after its work area was
cleared, used to remake every step. A published version holds the same key per step: each
output's provenance (af.util.artefacts) records the step's parameters and the sha256 of its
inputs in role order, and the version's MANIFEST.json the sha256 of every file. So:

- :func:`adopt` walks the published steps in order. For each it computes today's key (the
  inputs' hashes, by role, and the canonical parameters) exactly as the pipeline does, and
  compares it with the published step's. On an exact match it copies the step's files into
  the work area, checks each against the MANIFEST and parses it, and writes the pipeline record,
  so the pipeline's own skip path then finds the step up to date. The first mismatch ends the
  walk, and the pipeline makes that step and every later one. A published version that lacks
  what a step's check needs is refused, saying what is missing: nothing is recomputed silently.

- :func:`plan` compares the tables first, before anything runs (Sarah, 8 Dec 2026: "give a
  warning before starting a chain earlier if a table has been revised as that revision might
  not always be significant, or there may not be time to run it for the meeting if the revision
  is late"). If the first difference from the published steps is a prefix table (revised,
  dropped, inserted or moved) rather than new tables at the end, the chain STOPS
  (:class:`EarlierStartError`) with the table, its step, how many steps a re-run makes, those
  published steps' recorded wall time and what changed in the table. It goes on only with a
  `[[tables.rerun_from]]` acknowledgement naming that table (af.chain.append.Rerun), recorded
  in the chain record. New tables at the end need nothing.
"""

from __future__ import annotations

import datetime
import json
import logging
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from af.pipeline.driver import Step
from af.pipeline.record import (
    Fingerprint,
    StepInputMissing,
    canonical,
    input_roles,
    output_roles,
    save_record,
)
from af.util.artefacts import check_artefacts, provenance_path, sha256_path

log = logging.getLogger(__name__)

KIND = "chains"
MANIFEST = "MANIFEST.json"
STEP_RECORD = "step.json"


class CarryError(RuntimeError):
    """The published version cannot be carried: it lacks what checking a step needs."""


@dataclass(frozen=True)
class PublishedChain:
    """A published chain version, as carrying its steps needs it."""

    dataset: str
    version: str
    directory: Path
    steps: list[dict[str, Any]]  # chain.json steps, in order
    config: dict[str, Any]  # chain.json config
    manifest: dict[str, str]  # path in the version -> sha256

    @property
    def seeded(self) -> bool:
        """Step 0 is a seed map, not a table (first_map)."""
        return self.config.get("first_map") is not None

    @property
    def ref(self) -> dict[str, str]:
        return {"dataset": self.dataset, "version": self.version}

    @classmethod
    def open(
        cls, store_root: Path, dataset: str, version: str | None = None
    ) -> PublishedChain | None:
        """`chains/<dataset>@version` (default: its CURRENT); None when the dataset has no
        version (a new chain) or holds a merge_all map (one step: nothing to carry)."""
        from af.store.ref import DatasetRetired, NoSuchDataset
        from af.store.store import Store

        store = Store.open(store_root)
        try:
            ref = store.current(KIND, dataset)
        except (NoSuchDataset, DatasetRetired):
            if version is not None:
                raise CarryError(f"chains/{dataset} has no version {version}") from None
            return None
        version = version or ref.version
        directory = store.dataset_dir(KIND, dataset) / "versions" / version
        for name in ("chain.json", MANIFEST):
            if not (directory / name).is_file():
                raise CarryError(
                    f"chains/{dataset}@{version} has no {name}: its steps cannot be checked, so"
                    " none can be carried; nothing was run"
                )
        doc = json.loads((directory / "chain.json").read_text())
        if doc.get("mode", "chain") != "chain":
            return None
        manifest = {
            f["path"]: f["sha256"] for f in json.loads((directory / MANIFEST).read_text())["files"]
        }
        return cls(dataset, version, directory, doc["steps"], doc["config"], manifest)

    def table_steps(self) -> list[tuple[str, str]]:
        """(table id, table chart sha256) of each step holding a table, in order: every step,
        or every one after step 0 for a seeded chain."""
        first = 1 if self.seeded else 0
        return [(s["table_id"], self._table_sha(s)) for s in self.steps[first:]]

    def _table_sha(self, step: Mapping[str, Any]) -> str:
        d = self.directory / step["directory"]
        record = json.loads((d / STEP_RECORD).read_text())
        if record.get("table_sha256"):
            return str(record["table_sha256"])
        # a first step without one (no seed): its build's one input
        inputs = self._provenance(step["index"], step)["inputs"]
        return str(inputs[-1]["sha256"])

    def seed_sha(self) -> str | None:
        """The seed chart step 0 was built from, if the chain has one."""
        if not self.seeded:
            return None
        inputs = self._provenance(0, self.steps[0])["inputs"]
        return str(inputs[0]["sha256"]) if inputs else None

    def _provenance(self, index: int, step: Mapping[str, Any]) -> dict[str, Any]:
        path = provenance_path(self.directory / step["directory"] / STEP_RECORD)
        if not path.is_file():
            raise CarryError(
                f"chains/{self.dataset}@{self.version} step {index}: no"
                f" {path.relative_to(self.directory)} (the step's inputs and parameters): it cannot"
                " be checked, so it cannot be carried; nothing was run"
            )
        record: dict[str, Any] = json.loads(path.read_text())
        return record

    def wall_seconds(self, first: int) -> float | None:
        """The recorded wall time of steps `first`.. (provenance started/finished). None if a
        step has no times. CPU is not recorded."""
        total = 0.0
        for s in self.steps[first:]:
            path = provenance_path(self.directory / s["directory"] / STEP_RECORD)
            if not path.is_file():
                return None
            p = json.loads(path.read_text())
            try:
                started = datetime.datetime.fromisoformat(p["started"])
                finished = datetime.datetime.fromisoformat(p["finished"])
            except (KeyError, ValueError):
                return None
            total += (finished - started).total_seconds()
        return total


# ----------------------------------------------------------------------
# the plan: where today's tables first part from the published steps


@dataclass(frozen=True)
class Divergence:
    """The first published step whose table is not today's."""

    kind: str  # revised | dropped | inserted | moved
    step: int  # the chain step it is (seeded chains: tables start at step 1)
    table_id: str  # the table an acknowledgement names
    new_sha256: str  # today's chart hash for revised/inserted/moved; "" when dropped
    rerun_steps: int  # steps a re-run from it makes: it and every later one, new ones included
    published_steps: int  # of those, steps the published version already holds
    wall_seconds: float | None  # recorded wall of those published steps
    changes: Mapping[str, Any] = field(default_factory=dict)

    def describe(self) -> str:
        if self.kind == "revised":
            what = ", ".join(f"{k} {v}" for k, v in self.changes.items()) or "the chart"
            head = f"table {self.table_id} (step {self.step}) was REVISED; changed: {what}"
        elif self.kind == "dropped":
            head = f"table {self.table_id} (step {self.step}) is no longer selected"
        elif self.kind == "inserted":
            head = f"table {self.table_id} is new but falls at step {self.step}, inside the chain"
        else:
            head = f"table {self.table_id} has moved to step {self.step}"
        wall = (
            "not recorded"
            if self.wall_seconds is None
            else f"{self.wall_seconds / 3600:.2f} h ({self.wall_seconds:.0f} s) wall as recorded"
            " (CPU is not recorded)"
        )
        return (
            f"{head}. A re-run from it makes {self.rerun_steps} step(s), {self.published_steps}"
            f" of them already published; those took {wall}"
        )

    def acknowledgement(self) -> str:
        if self.kind == "dropped":
            return (
                f'  {{ table = "{self.table_id}", dropped = "excluded",'
                ' decided = "<who, date: why>" },'
            )
        return (
            f'  {{ table = "{self.table_id}", table_sha256 = "{self.new_sha256}",'
            ' decided = "<who, date: why>" },'
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "step": self.step,
            "table_id": self.table_id,
            "new_table_sha256": self.new_sha256,
            "rerun_steps": self.rerun_steps,
            "published_steps": self.published_steps,
            "published_wall_seconds": self.wall_seconds,
            "changes": dict(self.changes),
        }


class EarlierStartError(RuntimeError):
    """Today's tables part from the published steps before their end: the chain would start
    earlier than its new tables. Nothing runs until that is acknowledged."""

    def __init__(self, dataset: str, version: str, divergence: Divergence) -> None:
        self.divergence = divergence
        super().__init__(
            f"{dataset}: the chain would remake published steps of {version}; nothing was run."
            f" {divergence.describe()}.\nTo re-run from it, acknowledge it under [tables]:"
            f"\nrerun_from = [\n{divergence.acknowledgement()}\n]"
        )


@dataclass(frozen=True)
class Plan:
    """What today's tables keep of the published steps (by tables only; :func:`adopt` then
    checks every key)."""

    published: PublishedChain
    kept_tables: int  # leading table steps whose table is today's
    new_tables: int  # tables after the published ones
    divergence: Divergence | None
    acknowledged: dict[str, Any] | None  # the rerun_from that allows the divergence
    seed_changed: bool = False

    def to_json(self) -> dict[str, Any]:
        return {
            **self.published.ref,
            "kept_tables": self.kept_tables,
            "new_tables": self.new_tables,
            "divergence": None if self.divergence is None else self.divergence.to_json(),
            "acknowledged": self.acknowledged,
            "seed_changed": self.seed_changed,
        }


def plan(
    published: PublishedChain,
    today: Sequence[tuple[str, str]],
    acks: Sequence[Any],
    changes_of: Callable[[str], Mapping[str, Any]],
    seed_sha256: str | None = None,
) -> Plan:
    """Compare today's table steps (`today`: (table id, chart sha256), in step order) with the
    published ones. Raises :class:`EarlierStartError` if they part before the published end and
    no acknowledgement in `acks` (af.chain.append.Rerun) names that table. A seeded chain whose
    seed changed is a new chain: nothing to keep, nothing to stop (it is logged)."""
    first = 1 if published.seeded else 0
    if published.seeded and seed_sha256 is not None and seed_sha256 != published.seed_sha():
        return Plan(published, 0, 0, None, None, seed_changed=True)
    old = published.table_steps()
    kept = 0
    while kept < min(len(old), len(today)) and old[kept] == tuple(today[kept]):
        kept += 1
    if kept == len(old):
        return Plan(published, kept, len(today) - kept, None, None)
    old_ids = {tid for tid, _ in old}
    today_ids = {tid for tid, _ in today}
    if kept < len(today) and today[kept][0] == old[kept][0]:
        tid, sha = today[kept]
        kind, changes = "revised", dict(changes_of(tid))
    elif old[kept][0] not in today_ids:
        tid, sha, kind, changes = old[kept][0], "", "dropped", {}
    elif kept < len(today) and today[kept][0] not in old_ids:
        tid, sha = today[kept]
        kind, changes = "inserted", {}
    else:
        tid, sha = today[kept] if kept < len(today) else old[kept]
        kind, changes = "moved", {}
    div = Divergence(
        kind,
        first + kept,
        tid,
        sha,
        max(len(today) - kept, 0),
        len(old) - kept,
        published.wall_seconds(first + kept),
        changes,
    )
    for a in acks:
        if a.table != tid:
            continue
        if (kind == "dropped" and a.dropped) or (kind != "dropped" and a.table_sha256 == sha):
            ack = {"table": a.table, "decided": a.decided, **div.to_json()}
            log.warning("ACKNOWLEDGED, re-running from step %d: %s", div.step, div.describe())
            return Plan(published, kept, 0, div, ack)
    raise EarlierStartError(f"chains/{published.dataset}", published.version, div)


def unused_acks(acks: Sequence[Any], plan_: Plan | None) -> list[str]:
    """Acknowledgements that match nothing pending (design rule 1: an error)."""
    used = None if plan_ is None or plan_.acknowledged is None else plan_.acknowledged["table"]
    return sorted(a.table for a in acks if a.table != used)


# ----------------------------------------------------------------------
# adopting the published steps into the work area


SEED_KEYS = ("seed_chart", "previous_chart")  # af.chain.config.SeedChart.key_json


def as_compared(built: Mapping[str, Any], now: Mapping[str, Any]) -> tuple[dict, dict]:
    """A published step's parameters and today's, as compared (canonical both).

    Steps keep a file by content, never by where it was read (Q694: a chain run from a renamed
    folder must carry its published steps). Versions published before that recorded two paths:
    `[seed_chart|previous_chart] source_dates_from` as a path alone, and the non-ferret markers
    as path + sha256. The markers compare by their sha256; the dates chart, for which no hash
    was recorded, by file name (as af.chain.individual has compared it since 7 Dec 2026)."""
    was, today = canonical(built), canonical(now)
    for key in SEED_KEYS:
        w, t = was.get(key), today.get(key)
        if isinstance(w, dict) and isinstance(w.get("source_dates_from"), str):
            was[key] = {**w, "source_dates_from": {"file": Path(w["source_dates_from"]).name}}
            if isinstance(t, dict) and isinstance(t.get("source_dates_from"), dict):
                today[key] = {**t, "source_dates_from": {"file": t["source_dates_from"]["file"]}}
    sera = was.get("non_ferret_sera")
    if isinstance(sera, dict) and isinstance(sera.get("markers"), dict):
        was["non_ferret_sera"] = {
            **sera, "markers": {k: v for k, v in sera["markers"].items() if k != "path"}
        }  # fmt: skip
    return was, today


def changed_keys(built: Mapping[str, Any], now: Mapping[str, Any]) -> list[str]:
    """The parameter keys a published step and today's differ in, as compared."""
    was, today = as_compared(built, now)
    return sorted(k for k in set(was) | set(today) if was.get(k) != today.get(k))


def _key_stop(
    index: int,
    step: Step,
    root: Path,
    prov: Mapping[str, Any],
    skip: frozenset[Path] = frozenset(),
) -> tuple[str | None, dict[str, str]]:
    """(why step `index` cannot be carried or None, the inputs' sha256 by role). `skip`: earlier
    steps' declared outputs, left out of a prediction (check_keys): carrying copies those checked
    against the published MANIFEST, so they match once the step before carried. Every other input
    is hashed once, and adopt builds the step record from these hashes."""
    inputs = input_roles(step.name, step.inputs, root)
    recorded = [x["sha256"] for x in prov.get("inputs", [])]
    if len(recorded) != len(inputs):
        return f"step {index}: inputs changed (their number)", {}
    hashes: dict[str, str] = {}
    changed = []
    for k, (role, path) in enumerate(inputs.items()):
        if path in skip:
            continue
        if not path.exists():
            raise StepInputMissing(step.name, path)  # design rule 4, as fingerprint() does
        hashes[role] = sha256_path(path)
        if hashes[role] != recorded[k]:
            changed.append(role)
    if changed:
        return f"step {index}: inputs changed ({', '.join(changed)})", hashes
    keys = changed_keys(prov.get("parameters", {}), step.parameters)
    if keys:
        return f"step {index}: parameters changed ({', '.join(keys)})", hashes
    return None, hashes


def _published_step(published: PublishedChain, index: int) -> dict[str, Any]:
    pub = published.steps[index]
    if pub["index"] != index:
        raise CarryError(
            f"chains/{published.dataset}@{published.version}: chain.json step {index} is"
            f" numbered {pub['index']}"
        )
    return published._provenance(index, pub)


def check_keys(
    steps: Sequence[Step], root: Path, published: PublishedChain, limit: int
) -> tuple[int, str]:
    """(steps adopt would carry, why it would stop), without copying anything: the same key
    comparison as :func:`adopt`, so a plan says what the run then does (af.ops.chainjob's
    preflight). `root` need not exist."""
    earlier: set[Path] = set()  # what carrying the steps before this one puts in the work area
    for index, step in enumerate(steps):
        if index >= min(len(published.steps), limit):
            if index < len(published.steps):
                return index, f"step {index}: re-run from here, as acknowledged"
            return index, "every published step carried"
        prov = _published_step(published, index)
        stop, _ = _key_stop(index, step, root, prov, frozenset(earlier))
        if stop is not None:
            return index, stop
        earlier.update(a.path for a in step.outputs)
    return min(len(steps), len(published.steps), limit), "every published step carried"


@dataclass(frozen=True)
class Adoption:
    published: PublishedChain
    adopted: int  # steps carried, from step 0
    stopped: str  # why the walk ended

    def to_json(self) -> dict[str, Any]:
        return {**self.published.ref, "steps": self.adopted, "stopped": self.stopped}


def adopt(
    steps: Sequence[Step], root: Path, state_dir: Path, published: PublishedChain, limit: int
) -> Adoption:
    """Carry published steps 0.. into `root` while each step's key is today's, at most `limit`
    steps (the plan's: an acknowledged re-run stops before its table)."""
    adopted = 0
    stopped = "every published step carried"
    for index, step in enumerate(steps):
        if index >= min(len(published.steps), limit):
            if index < len(published.steps):
                stopped = f"step {index}: re-run from here, as acknowledged"
            break
        prov = _published_step(published, index)
        stop, hashes = _key_stop(index, step, root, prov)
        if stop is not None:
            stopped = stop
            break
        inputs = input_roles(step.name, step.inputs, root)
        current = Fingerprint(  # as fingerprint() makes it, from the hashes just taken
            inputs=hashes,
            parameters=canonical(step.parameters),
            paths={role: str(path) for role, path in inputs.items()},
        )
        outputs = output_roles(step.name, step.outputs, root)
        missing = [role for role in outputs if role not in published.manifest]
        if missing:
            raise CarryError(
                f"chains/{published.dataset}@{published.version} step {index}: its MANIFEST has"
                f" no {', '.join(missing)}: the step cannot be checked, so it cannot be carried;"
                " nothing was run"
            )
        for role, target in outputs.items():
            _copy_checked(published, role, target)
            p_role = str(Path(role).with_name(Path(role).name + ".provenance.json"))
            if p_role in published.manifest:
                _copy_checked(published, p_role, provenance_path(target))
        checked = check_artefacts(step.name, step.outputs)
        started = datetime.datetime.fromisoformat(prov["started"])
        finished = datetime.datetime.fromisoformat(prov["finished"])
        save_record(
            state_dir,
            step.name,
            current,
            dict(zip(outputs, checked, strict=True)),
            started,
            finished,
        )
        adopted += 1
    return Adoption(published, adopted, stopped)


def _copy_checked(published: PublishedChain, role: str, target: Path) -> None:
    """Copy one file of the version, then check it against the MANIFEST."""
    source = published.directory / role
    if not source.is_file():
        raise CarryError(f"chains/{published.dataset}@{published.version}: {role} is missing")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".carry-tmp")
    shutil.copyfile(source, tmp)
    tmp.replace(target)
    if sha256_path(target) != published.manifest[role]:
        target.unlink()
        raise CarryError(
            f"chains/{published.dataset}@{published.version}: {role} does not match its MANIFEST"
            " sha256; nothing carried from it"
        )


# ----------------------------------------------------------------------
# which published version a run continues


@dataclass(frozen=True)
class Continuation:
    """The published version a chain run continues, and how to say what changed in a table."""

    published: PublishedChain
    changes_of: Callable[[str], Mapping[str, Any]]


def continuation(
    store_root: Path, dataset: str, cfg: Any, *, head: str | None
) -> Continuation | None:
    """The version this run continues: an append-to-published chain's published version (the
    one its order was read from, by version), else ``head``, the dataset's CURRENT as the run
    read it ONCE at its start (Store.head), which a chain job's checks have already pinned to
    the spec's `previous`. Not CURRENT read again here: a version landing between two reads
    would be carried from while the run publishes onto the other (07's review, 11 Dec 2026).
    None for a new dataset or a merge_all map."""
    if cfg.options.merge_all:
        return None
    version = head if cfg.append_published is None else cfg.append_published.version
    if version is None:
        return None  # no CURRENT when the run started: a new dataset
    published = PublishedChain.open(store_root, dataset, version)
    if published is None:
        return None
    return Continuation(published, _changes_reader(store_root, published, cfg.tables_source))


def _changes_reader(
    store_root: Path, published: PublishedChain, today_source: Mapping[str, Any] | None
) -> Callable[[str], Mapping[str, Any]]:
    """What changed in a table between the tables version the published chain read and
    today's (af.chain.append.table_changes); 'the chart' when either cannot be read."""

    def changes(table_id: str) -> Mapping[str, Any]:
        from af.chain.append import table_changes
        from af.store.ref import StoreRef
        from af.store.store import Store
        from af.tables.model import Table

        old_source = published.config.get("tables_source")
        if not old_source or not today_source:
            return {"chart (tables from files: no table record to compare)": 1}
        store = Store.open(store_root)
        try:
            old, new = (
                Table.from_json(
                    json.loads(
                        (
                            store.resolve(StoreRef.from_json(dict(src)))
                            / "tables"
                            / f"{table_id}.json"
                        ).read_text(encoding="utf-8")
                    )
                )
                for src in (old_source, today_source)
            )
        except (OSError, ValueError, KeyError) as error:
            return {f"chart (table records not readable: {error})": 1}
        got = table_changes(old, new)
        return got or {"chart (map content the same: an af chart-format change)": 1}

    return changes
