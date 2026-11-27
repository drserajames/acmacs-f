"""The cross-round view: several rounds' comparisons, side by side (FIDELITY-PLAN §6.1 item 7).

Each round's ``af.report.compare.run`` writes ``COMPARISON.json`` and, beside it,
``COMPARISON.provenance.json`` (:func:`write_provenance`). This module reads one such pair per
round and shows, for every (slot, check) and every round, one of four states:

- ``pass``: within the round's own limit;
- ``expected``: outside it, but covered by an approved ``[[expected]]`` row (tier T3);
- ``failing``: outside it with no approval, or a STALE approval (the known difference changed);
- ``UNMEASURED``: no limit, not tested, no value, no reference, a placeholder or not compared.

Why a check with no value can never be a pass: a reader of a cross-round table cannot see *why* a
cell is empty, and an empty cell counted as a pass flatters af (FIDELITY-PLAN §3.4).

Every count carries its unit (:class:`Count`), and counts of different units refuse to add: a
figure is not a check result, and summing them gives a number nobody can interpret. No value is
ever averaged across checks or rounds.

Every round's column names the reference snapshot, the build and the limits it came from, read from
the provenance sidecar. The sidecar's hash of ``COMPARISON.json`` must match the file, so a stale
or swapped sidecar is refused rather than misattributed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from af.report.compare.run import GEO_CHECKS, MAP_CHECKS, TREE_CHECKS

PROVENANCE_FILE = "COMPARISON.provenance.json"
COMPARISON_FILE = "COMPARISON.json"
PROVENANCE_FORMAT = 1
OUT_FORMAT = 1

STATES = ("pass", "expected", "failing", "UNMEASURED")
ABSENT = "absent"  # the slot is not in this round's report at all: not a measurement
CHECK_LISTS = ("checks", "tree_checks", "geo_checks")
EXCUSED = "excused points"

# FIDELITY-PLAN §1: T1 = numerically identical within a calibrated floor; T2 = equivalent on an
# agreed measure within an agreed limit; T3 = a declared, approved difference (an "expected" cell,
# whatever the check). T0 (byte-identical) is never a COMPARISON check. Each check's unit is what
# its value counts or measures, so a table never sets two different quantities side by side as one.
ANTIGENIC = "antigenic units (1 = two-fold)"
FLAG = "flag (1 = yes)"
CHECK_META: dict[str, tuple[str, str]] = {
    # maps
    "antigens jaccard": ("Jaccard index over antigens", "T2"),
    "sera jaccard": ("Jaccard index over sera", "T2"),
    "clade ARI": ("adjusted Rand index over antigens", "T2"),
    "p95 displacement": (ANTIGENIC, "T2"),
    "frac moved > 1": ("fraction of common points", "T2"),
    "clade centroid max diff": (ANTIGENIC, "T2"),
    "rotation deg": ("degrees", "T2"),
    "reflected": (FLAG, "T2"),
    "vaccine marks differ": ("antigens", "T2"),
    "colour loss": ("fraction of reference-coloured antigens", "T2"),
    "stress rel diff": ("relative stress difference", "T2"),
    "serum base differences": ("sera", "T2"),
    "p95 displ, bases agree (not gated)": (ANTIGENIC, "T2"),
    "RMSD (not gated)": (ANTIGENIC, "T2"),
    # trees
    "leaves jaccard": ("Jaccard index over leaves", "T2"),
    "order spearman": ("Spearman rho over common leaves", "T2"),
    "clade ARI (tree)": ("adjusted Rand index over leaves", "T2"),
    "section min jaccard": ("Jaccard index over leaves, worst section", "T2"),
    "time series same": (FLAG, "T2"),
    "sections resolved": (FLAG, "T2"),
    "depth scale (not gated)": ("ratio of tree depths, new / reference", "T1"),
    "depth p95 abs diff (not gated)": ("tree depth units", "T1"),
    "depth p95 abs diff scaled (not gated)": ("reference tree depth units", "T1"),
    # geo
    "dots by location, frac diff": ("fraction of dots", "T2"),
    "dots by clade, frac diff": ("fraction of dots", "T2"),
    "same month": (FLAG, "T2"),
    # not a check in run.py: a slot's [[excused]] points, so a stale excuse (which fails the figure
    # with every check passing) shows in the cross-round view (Sep report B: bvic-vidrl, 27 Nov)
    EXCUSED: ("excused points no longer one-sided (stale)", "T3"),
}
KIND_CHECKS = {"map": MAP_CHECKS, "tree": TREE_CHECKS, "geo": GEO_CHECKS}

_missing = sorted({*MAP_CHECKS, *TREE_CHECKS, *GEO_CHECKS} - set(CHECK_META))
if _missing:  # a new check in run.py must be given its unit and tier here before anything runs
    raise RuntimeError(f"aggregate.CHECK_META lacks {_missing}")


class AggregateError(ValueError):
    """An input that cannot be aggregated honestly: refused, never guessed around."""


@dataclass(frozen=True)
class Count:
    """A count with its unit. Adding two different units is an error, not a number."""

    n: int
    unit: str

    def __add__(self, other: Count) -> Count:
        if not isinstance(other, Count):
            return NotImplemented
        if other.unit != self.unit:
            raise AggregateError(f"refusing to add {other.unit!r} to {self.unit!r}")
        return Count(self.n + other.n, self.unit)

    def as_json(self) -> dict[str, Any]:
        return {"n": self.n, "unit": self.unit}


FIGURES = "figures"
CHECK_RESULTS = "check results"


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
        raise AggregateError(f"{root}: no files to hash")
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
    snapshot can be traced to the freeze that made it.
    """
    sums = next(
        (d / "SHA256SUMS" for d in (reference, reference.parent) if (d / "SHA256SUMS").is_file()),
        None,
    )
    return {
        "format": PROVENANCE_FORMAT,
        "comparison_sha256": sha256_file(comparison),
        "reference": {
            "path": str(reference),
            "tree_sha256": sha256_tree(reference),
            "sha256sums": str(sums) if sums else None,
            "sha256sums_sha256": sha256_file(sums) if sums else None,
        },
        "build": {
            "record": str(record_path),
            "sha256": sha256_file(record_path),
            "report": record.get("report"),
            "built": record.get("built"),
            "af_commit": (record.get("af") or {}).get("commit"),
            "af_dirty": (record.get("af") or {}).get("dirty"),
            "af_release": ((record.get("af") or {}).get("release") or {}).get("commit"),
        },
        "limits": {
            "path": str(limits_path),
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


def cell_state(check: dict[str, Any]) -> str:
    """One check result as one of :data:`STATES`."""
    ok, value = check.get("ok"), check.get("value")
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "UNMEASURED"  # no value is never a pass, whatever ``ok`` says
    if ok is True:
        return "pass"
    if ok == "expected":
        return "expected"
    if ok is False or ok == "stale":
        return "failing"
    if ok is None:
        return "UNMEASURED"
    raise AggregateError(f"check {check.get('check')!r}: unknown ok value {ok!r}")


def slot_kind(slot: str) -> str:
    kind = slot.split("/", 1)[0]
    if kind not in KIND_CHECKS:
        raise AggregateError(f"slot {slot!r}: unknown kind {kind!r}; known {sorted(KIND_CHECKS)}")
    return kind


@dataclass(frozen=True)
class Round:
    label: str
    directory: Path
    provenance: dict[str, Any]
    rows: list[dict[str, Any]]


def read_round(label: str, directory: Path) -> Round:
    """A round's comparison and its provenance, refusing a missing, stale or unreadable sidecar."""
    comparison, prov_path = directory / COMPARISON_FILE, directory / PROVENANCE_FILE
    for path in (comparison, prov_path):
        if not path.is_file():
            raise AggregateError(f"round {label}: {path} missing")
    prov = json.loads(prov_path.read_text())
    if prov.get("format") != PROVENANCE_FORMAT:
        raise AggregateError(
            f"round {label}: {prov_path} format {prov.get('format')!r}, "
            f"expected {PROVENANCE_FORMAT}"
        )
    actual = sha256_file(comparison)
    if prov.get("comparison_sha256") != actual:
        raise AggregateError(
            f"round {label}: {prov_path} names COMPARISON.json sha256 "
            f"{prov.get('comparison_sha256')}, but the file is {actual}: a stale or swapped sidecar"
        )
    rows = json.loads(comparison.read_text())
    if not isinstance(rows, list):
        raise AggregateError(f"round {label}: {comparison} is not a list of rows")
    return Round(label, directory, prov, rows)


def round_cells(rnd: Round) -> dict[tuple[str, str], dict[str, Any]]:
    """Every (slot, check) of one round, as a cell; a slot with no checks gets UNMEASURED cells
    for every check of its kind, so its absence of numbers shows rather than vanishes."""
    cells: dict[tuple[str, str], dict[str, Any]] = {}
    seen: set[str] = set()
    for row in rnd.rows:
        slot = row["slot"]
        if slot in seen:
            raise AggregateError(f"round {rnd.label}: slot {slot!r} twice in COMPARISON.json")
        seen.add(slot)
        checks = [c for key in CHECK_LISTS for c in row.get(key, [])]
        if not checks:
            for name in KIND_CHECKS[slot_kind(slot)]:
                cells[(slot, name)] = {
                    "state": "UNMEASURED",
                    "value": None,
                    "limit": None,
                    "tier": CHECK_META[name][1],
                    "note": row["status"],
                }
            continue
        slot_kind(slot)
        for check in checks:
            name = check["check"]
            if name not in CHECK_META:
                raise AggregateError(
                    f"round {rnd.label}, {slot}: unknown check {name!r} "
                    "(give it a unit and tier in aggregate.CHECK_META)"
                )
            state = cell_state(check)
            value = check.get("value")
            cells[(slot, name)] = {
                "state": state,
                "value": None
                if value is None or (isinstance(value, float) and math.isnan(value))
                else value,
                "limit": check.get("limit"),
                "tier": "T3" if state == "expected" else CHECK_META[name][1],
                "note": check.get("not_tested")
                or check.get("expected")
                or ("no bulk" if check.get("no_bulk") else None),
            }
        if row.get("excused"):
            cells[(slot, EXCUSED)] = excused_cell(row["excused"])
        if row["status"] == "FAIL" and not any(
            c["state"] == "failing" for (s, _), c in cells.items() if s == slot
        ):
            raise AggregateError(
                f"round {rnd.label}, {slot}: the figure FAILs but no check or excuse explains it; "
                "a failure path the aggregator does not know"
            )
    return cells


def excused_cell(notes: list[dict[str, Any]]) -> dict[str, Any]:
    """A slot's excused points as one cell: an approved excuse still holding is "expected" (T3);
    any stale point fails the figure (``run.compare_report``), so it must fail here too."""
    stale = sum(int(n["stale"]) for n in notes)
    points = sum(int(n["points"]) for n in notes)
    return {
        "state": "failing" if stale else "expected",
        "value": stale,
        "limit": 0,
        "tier": "T3",
        "note": f"{stale} of {points} excused points stale"
        + "".join(f"; {n['note']}" for n in notes if n["stale"]),
    }


def totals(rnd: Round, cells: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    """Per round: figures by status and check results by state, each in its own unit."""
    figures: dict[str, Count] = {}
    for row in rnd.rows:
        figures[row["status"]] = figures.get(row["status"], Count(0, FIGURES)) + Count(1, FIGURES)
    checks = {s: Count(0, CHECK_RESULTS) for s in STATES}
    for cell in cells.values():
        checks[cell["state"]] = checks[cell["state"]] + Count(1, CHECK_RESULTS)
    return {
        "figures": {k: v.as_json() for k, v in figures.items()},
        "checks": {k: v.as_json() for k, v in checks.items()},
    }


def aggregate(rounds: list[Round]) -> dict[str, Any]:
    labels = [r.label for r in rounds]
    if not rounds:
        raise AggregateError("no rounds given")
    if len(set(labels)) != len(labels):
        raise AggregateError(f"round labels repeat: {labels}")
    per_round = {r.label: round_cells(r) for r in rounds}
    # First-seen order: rounds as given, rows as each round has them.
    keys: list[tuple[str, str]] = []
    for r in rounds:
        keys += [k for k in per_round[r.label] if k not in keys]
    cells = []
    for slot, check in keys:
        unit, tier = CHECK_META[check]
        cells.append(
            {
                "slot": slot,
                "check": check,
                "unit": unit,
                "tier": tier,
                "rounds": {
                    lab: per_round[lab].get((slot, check), {"state": ABSENT}) for lab in labels
                },
            }
        )
    slots = {lab: {s for s, _ in per_round[lab]} for lab in labels}
    every = set.intersection(*slots.values())
    return {
        "format": OUT_FORMAT,
        "states": [*STATES, ABSENT],
        "rounds": [
            {
                "label": r.label,
                "dir": str(r.directory),
                "provenance": r.provenance,
                **totals(r, per_round[r.label]),
            }
            for r in rounds
        ],
        "slots_not_in_every_round": {lab: sorted(slots[lab] - every) for lab in labels},
        "cells": cells,
    }


def _fmt(cell: dict[str, Any]) -> str:
    state = cell["state"]
    if state in (ABSENT, "UNMEASURED") or cell.get("value") is None:
        return state if state == ABSENT else "UNMEASURED"
    mark = {"pass": "", "expected": " (expected, T3)", "failing": " ✗"}[state]
    return f"{cell['value']:.4g}{mark}"


def markdown(view: dict[str, Any]) -> str:
    labels = [r["label"] for r in view["rounds"]]
    out = [
        "# Cross-round comparison",
        "",
        "States: pass / expected (approved, T3) / failing / UNMEASURED (no limit, not tested, "
        "no value, no reference); `absent` = not in that round's report. A cell with no value "
        "is never a pass. Counts are per unit and are never added across units.",
        "",
    ]
    out += ["## Rounds", ""]
    for r in view["rounds"]:
        p = r["provenance"]
        ref, build, lim = p["reference"], p["build"], p["limits"]
        out += [
            f"### {r['label']}",
            "",
            f"- reference: `{ref['path']}` (tree sha256 {ref['tree_sha256'][:12]}; "
            f"SHA256SUMS {(ref['sha256sums_sha256'] or 'none')[:12]})",
            f"- build: `{build['record']}` (sha256 {build['sha256'][:12]}), report "
            f"{build['report']}, af {str(build['af_commit'])[:12]} dirty {build['af_dirty']}, "
            f"release {str(build['af_release'])[:12]}",
            f"- limits: `{lim['path']}` (sha256 {lim['sha256'][:12]}, {lim['adoption_status']})",
            f"- compared by af {str(p['compared_by'].get('commit'))[:12]}, match {p['match']}",
        ]
        if p.get("reconstructed"):
            out.append(f"- **RECONSTRUCTED provenance:** {p['reconstructed']}")
        figs = ", ".join(f"{k} {v['n']}" for k, v in r["figures"].items())
        checks = ", ".join(f"{k} {v['n']}" for k, v in r["checks"].items())
        out += [f"- {FIGURES}: {figs}", f"- {CHECK_RESULTS}: {checks}", ""]
    out += [
        "## Check results by round",
        "",
        "| slot | check | unit | tier | " + " | ".join(labels) + " |",
        "|---|---|---|---|" + "---|" * len(labels),
    ]
    for c in view["cells"]:
        row = [c["slot"], c["check"], c["unit"], c["tier"]] + [
            _fmt(c["rounds"][lab]) for lab in labels
        ]
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out) + "\n"


def parse_round(text: str) -> tuple[str, Path]:
    label, sep, path = text.partition("=")
    if not sep or not label or not path:
        raise argparse.ArgumentTypeError(f"--round wants LABEL=DIR, got {text!r}")
    return label, Path(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate several rounds' comparisons.")
    parser.add_argument(
        "--round",
        dest="rounds",
        type=parse_round,
        action="append",
        required=True,
        help="LABEL=DIR holding COMPARISON.json and its provenance; in column order",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        view = aggregate([read_round(label, path) for label, path in args.rounds])
    except AggregateError as err:
        print(f"aggregate: {err}", file=sys.stderr)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "CROSS-ROUND.json").write_text(json.dumps(view, indent=1) + "\n")
    (args.out / "CROSS-ROUND.md").write_text(markdown(view))
    for r in view["rounds"]:
        print(
            f"{r['label']}: "
            + ", ".join(f"{k} {v['n']} {v['unit']}" for k, v in r["checks"].items()),
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
