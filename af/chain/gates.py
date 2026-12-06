"""Gates on a finished chain, read from its artefacts, never from a step's status.

A chain that publishes nothing new, or publishes an empty or short chart, still "runs": four
false passes in this project came from gates that trusted a status line or compared two
empty outputs. So each check here opens what the chain wrote.

Two entry points, one set of content checks:

- :func:`finished` runs on the chain's working area before it is published (af.ops runs it
  between the chain and the publish), and also checks the selection against the digest the job
  pinned;
- :func:`published` runs on the published version: the version is not the one that was CURRENT
  before the job (a gate can otherwise pass while reading the old CURRENT, so a job that
  published nothing looks green), it is CURRENT now, and its files re-hash to its manifest.

The content checks, each its own failure line:

- the chain ran to its last step (chain.json ``complete``);
- ``sources`` is ``len(config.tables)``: the resolved selection, **not** the step count, which
  differs from it on every seeded chain and every merge;
- the first and last steps' chosen charts open; the last has antigens and sera;
- **not degenerate**: the last chart holds at least the first one's antigens and sera (a chain
  adds tables; it never ends smaller than it began);
- **layers, from the chain's own step records**: the last chart's layers equal step 0's plus
  the tables every later step consumed (a ``sources`` or ``merge_all`` list in its step.json,
  else its one ``table_id``), and step 0's chart holds what step 0 records (a seed's recorded
  layers, or its list, or one table). A chart of one table stores no layers and counts as one.
  Neither shortcut works: ``layers == sources`` (or seed + sources) overcounts a bridged seed,
  which already holds most of the sources, and step 0 + (steps − 1) undercounts a round merge,
  whose one step consumes every source;
- for an incremental chain with a bridged seed, the bridge accounts for every source: tables in
  the seed + af-only tables + tables after the seed = ``len(config.tables)``. Not asked of a
  round merge, whose bridge record counts the whole dataset rather than the selection.

All of these were measured before they were written, on every published chain on the
maintainer's machine (184 CURRENT versions in five stores, seven shapes: unseeded incremental,
merge-all, seeded with and without a bridge, seed only, and round merges with and without a
seed), and hold on every one; the bridge accounting holds on all 32 bridged incremental chains
and fails on all 6 bridged round merges, which is why it is limited to the first.

Reported, not failed: layers carrying no titre. Some published chains have one (a table whose
every titre was removed by selection), so a zero limit would refuse chains that are correct.

**Not checked: pairing equality.** The de-dup work gates on the pairing of the same chart
pairs under old and new code; a single chain has no reference pairing to compare against, and
a pairing *count* cannot stand in for one (a one-cycle passage drift leaves 25 of 27 points
paired, each to a different point than before, and reports a high count throughout).

A check that cannot be made (a missing record, a chart that does not read) fails as MISSING:
an unmeasured condition is not a satisfied one.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from af.chart.ace import read_chart
from af.chart.model import Chart
from af.store import Store
from af.store.ref import StoreError, StoreRef
from af.tree.gates import Report

CHAIN_JSON = "chain.json"
STEP_JSON = "step.json"
KIND = "chains"
PASS, FAIL = "CHAIN GATE PASS", "CHAIN GATE FAIL"


def selection_digest(table_ids: list[str]) -> str:
    """The sha256 of the sorted table ids, one per line: one value that changes with the set."""
    return hashlib.sha256("\n".join(sorted(table_ids)).encode()).hexdigest()


def finished(root: Path, *, sources: int, digest: str) -> Report:
    """Check the chain in its working area ``root`` (``<work>/chains/<dataset>``)."""
    report = Report()
    report.say(f"CHAIN GATE {root}")
    chain = _chain_json(root, report)
    if chain is not None:
        ids = _sources(chain, sources, report)
        if ids is not None:
            actual = selection_digest(ids)
            report.check("selection digest", actual[:16], actual == digest, digest[:16])
        _contents(root, chain, report)
    return _end(report)


def published(store: Store, ref: StoreRef, *, sources: int, previous: str | None) -> Report:
    """The published chain version ``ref``, against what the job's spec said it would be.

    ``previous`` is the version that was CURRENT before the job ran, or None for a new chain.
    """
    report = Report()
    report.say(f"CHAIN GATE {ref.kind}/{ref.dataset}@{ref.version}")
    if previous is None:
        report.say("  INFO     no previous version (a new chain)")
    else:
        report.check("published version", ref.version, ref.version != previous, f"not {previous}")
    try:
        current: str | None = store.current(KIND, ref.dataset).version
    except StoreError:
        current = None
    report.check("CURRENT", current, current == ref.version, ref.version)
    try:
        store.verify(ref)
    except (StoreError, OSError) as error:
        _missing(report, "manifest", str(error).splitlines()[0] if str(error) else repr(error))
    else:
        report.say("  PASS     every file re-hashes to its manifest")
    directory = store.version_dir(ref)
    chain = _chain_json(directory, report)
    if chain is not None:
        _sources(chain, sources, report)
        _contents(directory, chain, report)
    return _end(report)


# ----------------------------------------------------------------------


def _end(report: Report) -> Report:
    report.verdict = PASS if report.passed else f"{FAIL}: {len(report.failed)} check(s)"
    return report


def _missing(report: Report, name: str, why: str) -> None:
    report.say(f"  MISSING  {name}: {why}")
    report.failed.append(f"{name}: {why}")


def _read_json(path: Path, report: Report) -> dict[str, Any] | None:
    try:
        loaded = json.loads(path.read_text())
    except FileNotFoundError:
        _missing(report, path.name, f"missing at {path}")
        return None
    except (OSError, json.JSONDecodeError) as error:
        _missing(report, path.name, f"{path} does not read: {error}")
        return None
    if not isinstance(loaded, dict):
        _missing(report, path.name, f"{path} is not an object")
        return None
    return loaded


def _chain_json(directory: Path, report: Report) -> dict[str, Any] | None:
    return _read_json(directory / CHAIN_JSON, report)


def _sources(chain: dict[str, Any], sources: int, report: Report) -> list[str] | None:
    """The selection's table ids, after checking how many there are."""
    tables = (chain.get("config") or {}).get("tables")
    if not isinstance(tables, list):
        _missing(report, "sources", "chain.json has no config.tables list")
        return None
    report.check("sources", len(tables), len(tables) == sources, str(sources))
    return [str(t.get("table_id")) for t in tables]


def _layers(chart: Chart) -> int:
    """Source tables a chart holds: one per layer, and one for a chart that stores none."""
    return len(chart.titres.layers) or 1


def _consumed(step: dict[str, Any]) -> int:
    """Tables a step merged: its round-merge or merge-all list, else its one table."""
    for key in ("sources", "merge_all"):
        if isinstance(step.get(key), list):
            return len(step[key])
    return 1


def _recorded_first(step: dict[str, Any]) -> int:
    """Tables step 0 says its chart holds: a seed's recorded layers, else what it merged."""
    layers = step.get("layers")
    if isinstance(layers, dict) and isinstance(layers.get("layers"), int):
        return max(layers["layers"], 1)
    return _consumed(step)


def _steps(
    directory: Path, chain: dict[str, Any], report: Report
) -> list[tuple[dict[str, Any], Path]] | None:
    """Each step's step.json and chosen chart path, or None (and a failure) if any is missing."""
    steps = chain.get("steps")
    if not isinstance(steps, list) or not steps:
        _missing(report, "steps", "chain.json lists none")
        return None
    out = []
    for step in steps:
        try:
            where = directory / step["directory"]
            chosen = where / step["chosen_file"]
        except (KeyError, TypeError) as error:
            _missing(report, "steps", f"a step has no directory/chosen_file: {error}")
            return None
        record = _read_json(where / STEP_JSON, report)
        if record is None:
            return None
        out.append((record, chosen))
    return out


def _chart(path: Path, which: str, report: Report) -> Chart | None:
    if not path.is_file():
        _missing(report, f"{which} chosen map", f"missing at {path}")
        return None
    try:
        return read_chart(path)
    except Exception as error:  # a corrupt or truncated chart is a gate failure, not a crash
        _missing(report, f"{which} chosen map", f"does not read: {type(error).__name__}: {error}")
        return None


def _contents(directory: Path, chain: dict[str, Any], report: Report) -> None:
    report.check("complete", chain.get("complete"), chain.get("complete") is True, "True")
    steps = _steps(directory, chain, report)
    if steps is None:
        return
    first = _chart(steps[0][1], "first", report)
    last = first if len(steps) == 1 else _chart(steps[-1][1], "last", report)
    if first is None or last is None:
        return
    report.check("antigens", last.n_antigens, last.n_antigens > 0, "> 0")
    report.check("sera", last.n_sera, last.n_sera > 0, "> 0")
    report.check(
        "antigens, last vs first step",
        f"{last.n_antigens} vs {first.n_antigens}",
        last.n_antigens >= first.n_antigens,
        "last >= first",
    )
    report.check(
        "sera, last vs first step",
        f"{last.n_sera} vs {first.n_sera}",
        last.n_sera >= first.n_sera,
        "last >= first",
    )

    held, recorded = _layers(first), _recorded_first(steps[0][0])
    report.check("step 0 tables", held, held == recorded, f"{recorded} (its step record)")
    later = sum(_consumed(record) for record, _ in steps[1:])
    want, got = held + later, _layers(last)
    report.check("layers", got, got == want, f"{held} at step 0 + {later} consumed after = {want}")

    bridge = ((steps[0][0].get("bridge") or {}).get("tables")) or None
    tables = (chain.get("config") or {}).get("tables")
    if chain.get("mode") == "chain" and isinstance(bridge, dict) and isinstance(tables, list):
        parts = [bridge.get(k) for k in ("in_seed", "af_only", "post_seed")]
        if not all(isinstance(p, int) for p in parts):
            _missing(report, "bridge accounting", "step 0's bridge record lacks a table count")
        else:
            total = sum(p for p in parts if isinstance(p, int))
            report.check(
                "bridge accounting",
                " + ".join(str(p) for p in parts),
                total == len(tables),
                f"= {len(tables)} sources (in seed + af-only + after the seed)",
            )

    empty = sum(1 for layer in last.titres.layers if not layer)
    report.say(f"  INFO     layers carrying no titre = {empty} (reported, no limit)")
