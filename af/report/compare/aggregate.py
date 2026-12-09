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
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Any

from af.report.compare.provenance import PROVENANCE_FILE, PROVENANCE_FORMAT
from af.report.compare.run import GEO_CHECKS, MAP_CHECKS, STAT_CHECKS, TABLE_CHECKS, TREE_CHECKS
from af.util.artefacts import sha256_path

COMPARISON_FILE = "COMPARISON.json"
OUT_FORMAT = 1

STATES = ("pass", "expected", "failing", "UNMEASURED")
ABSENT = "absent"  # the slot is not in this round's report at all: not a measurement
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
    # added with the check itself (08, Q391); same quantity and tier as the other displacements
    "median displacement (not gated)": (ANTIGENIC, "T2"),
    "p95 displacement": (ANTIGENIC, "T2"),
    "max displacement": (ANTIGENIC, "T2"),
    "frac moved > 1": ("fraction of common points", "T2"),
    "clade centroid max diff": (ANTIGENIC, "T2"),
    "rotation deg": ("degrees", "T2"),
    "reflected": (FLAG, "T2"),
    "vaccine marks differ": ("antigens", "T2"),
    "colour loss": ("fraction of reference-coloured antigens", "T2"),
    "outline widths differ": ("antigens", "T2"),  # Q456; missing until 7 Dec 2026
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
    "large split transfer min": ("transfer support, worst large split", "T2"),
    "large split exact recovery (not gated)": ("fraction of large splits recovered exactly", "T2"),
    # reference / new, NOT new / reference: the factor that maps the new depths onto the
    # reference's, which is the direction compare_depths fits and subtracts. The label said the
    # other way round until 30 Nov 2026, and Feb's B/Vic 0.449 was read as af's depths being half
    # the shipped tree's when they are 1/0.449 = 2.2x it (05; the sign of the per-leaf difference
    # is the independent check). Below 1 means af is DEEPER.
    "depth scale (not gated)": ("ratio of tree depths, reference / new", "T1"),
    "depth p95 abs diff (not gated)": ("tree depth units", "T1"),
    "depth p95 abs diff scaled (not gated)": ("reference tree depth units", "T1"),
    # the drawn page's shape (compare.treepage; Q574)
    "tree right margin (pt)": ("points, |new - reference| right margin", "T2"),
    "tree fill x extent (frac)": ("fraction of the reference tree's drawn width", "T2"),
    "tree depth p25 (frac)": ("fraction of the deepest drawn leaf", "T2"),
    "tree top bare run (pt)": ("points longer than the reference's", "T2"),
    # geo
    "dots by location, frac diff": ("fraction of dots", "T2"),
    "dots by clade, frac diff": ("fraction of dots", "T2"),
    "same month": (FLAG, "T2"),
    # stat
    "same window": (FLAG, "T2"),
    "antigens by lab and month, frac diff": ("fraction of antigens, by lab and month", "T2"),
    "antigens by month, frac diff": ("fraction of antigens, by month", "T2"),
    "antigens window total, rel diff": ("relative difference in antigens", "T2"),
    "antigens by region, frac diff": ("fraction of antigens, by region", "T2"),
    "sera (legacy rule), frac diff": ("fraction of sera", "T2"),
    # titre tables (af.report.compare.tables): rows matched as shipped; cells are (antigen,
    # serum) positions of matched rows with a titre on either side
    "antigen rows unmatched": ("antigens", "T2"),
    "serum columns unmatched": ("sera", "T2"),
    "cells differ": ("cells", "T2"),
    "cells numeric": ("cells", "T2"),
    "cells threshold": ("cells", "T2"),
    "cells one side only": ("cells", "T2"),
    # not a check in run.py: a slot's [[excused]] points, so a stale excuse (which fails the figure
    # with every check passing) shows in the cross-round view (Sep report B: bvic-vidrl, 27 Nov)
    EXCUSED: ("excused points no longer one-sided (stale)", "T3"),
}
# A check's name is stored in every COMPARISON.json, so renaming a check leaves the records
# written before the rename naming something this module no longer knows. They are read under the
# new name, NOT given a second CHECK_META entry: cells are keyed (slot, check), so two names for
# one quantity would put two half-empty rows in the cross-round table and read as two different
# measurements. "max displacement" was "max displacement (not gated)" until a round could gate it
# (Q398 a, 30 Nov 2026). Add a line here, never a rename in place, when a check is renamed.
LEGACY_CHECK_NAMES = {"max displacement (not gated)": "max displacement"}


def check_name(stored: str) -> str:
    """The current name of a check as a record stores it; see :data:`LEGACY_CHECK_NAMES`."""
    return LEGACY_CHECK_NAMES.get(stored, stored)


# For a slot with no checks at all (no reference, placeholder): which checks it would have had.
KIND_CHECKS = {
    "map": MAP_CHECKS, "tree": TREE_CHECKS, "geo": GEO_CHECKS, "stat": STAT_CHECKS,
    "table": TABLE_CHECKS,
}  # fmt: skip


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


# A figure compared against two references (Feb's two colourings) is two comparisons.
FIGURES = "figure comparisons"
CHECK_RESULTS = "check results"


def cell_state(check: dict[str, Any]) -> str:
    """One check result as one of :data:`STATES`.

    A failure needs no value: run.py fails a gated check it could not make (a tree topology whose
    trees cannot be found), and that must stay a failure. Only a pass needs a value.
    """
    ok, value = check.get("ok"), check.get("value")
    if ok is False or ok == "stale":
        return "failing"
    if ok == "expected":
        return "expected"
    if ok not in (True, None):
        raise AggregateError(f"check {check.get('check')!r}: unknown ok value {ok!r}")
    if ok is None or value is None or (isinstance(value, float) and math.isnan(value)):
        return "UNMEASURED"  # no value is never a pass, whatever ``ok`` says
    return "pass"


def slot_kind(slot: str) -> str:
    kind = slot.split("/", 1)[0]
    if kind not in KIND_CHECKS:
        raise AggregateError(f"slot {slot!r}: unknown kind {kind!r}; known {sorted(KIND_CHECKS)}")
    return kind


@dataclass(frozen=True)
class Round:
    """One run: one COMPARISON.json of round ``label``. A round compared against several
    references (Feb 2026's two colourings) has one run per reference, told apart by ``variant``,
    a name that means the same in every round (e.g. ``clades-v1``) so rows line up across rounds."""

    label: str
    directory: Path
    provenance: dict[str, Any]
    rows: list[dict[str, Any]]
    variant: str = ""

    @property
    def name(self) -> str:
        return f"{self.label}:{self.variant}" if self.variant else self.label


NEVER_MERGE = (
    "a round's reference directories for different colourings (e.g. Feb 2026 +bases and "
    "+bases+clades-v1, whose slot names are identical) are compared in SEPARATE runs, one "
    "--round LABEL:VARIANT=DIR each, and must never be merged into one reference or one "
    "COMPARISON.json"
)


def read_round(label: str, directory: Path, variant: str = "") -> Round:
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
    actual = sha256_path(comparison)
    if prov.get("comparison_sha256") != actual:
        raise AggregateError(
            f"round {label}: {prov_path} names COMPARISON.json sha256 "
            f"{prov.get('comparison_sha256')}, but the file is {actual}: a stale or swapped sidecar"
        )
    own_limits(label, prov)
    rows = json.loads(comparison.read_text())
    if not isinstance(rows, list):
        raise AggregateError(f"round {label}: {comparison} is not a list of rows")
    return Round(label, directory, prov, rows, variant)


def own_limits(label: str, prov: dict[str, Any]) -> None:
    """Refuse a run compared against another round's limits file.

    Each round keeps its own copy of the limits and its approved rows, so approving one round
    cannot change what another accepts (FIDELITY-PLAN §6.1 item 7). The round label is the round's
    name (``2026-0805-tc1``), and its limits live in that round's own tree, so the resolved limits
    path must have the label as one of its directories. A run against Feb's file under a TC1 label
    would otherwise sit in TC1's column looking like TC1's verdict.
    """
    path = str((prov.get("limits") or {}).get("path") or "")
    if label not in PurePath(path).parts[:-1]:
        raise AggregateError(
            f"round {label}: compared against limits {path or '(none recorded)'}, which is not in "
            f"this round's own tree (no directory named {label!r}); approving another round's "
            "rows would change what this round accepts. Compare against the round's own limits "
            "file (a relative path is recorded resolved only from this af on)"
        )


def row_checks(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Every check of a row, from ``checks`` and every ``<kind>_checks`` list, so a new kind of
    figure in run.py is read without a change here; its check names still need
    :data:`CHECK_META`."""
    return [
        c
        for key, value in row.items()
        if (key == "checks" or key.endswith("_checks")) and isinstance(value, list)
        for c in value
    ]


def round_cells(rnd: Round) -> dict[tuple[str, str], dict[str, Any]]:
    """Every (slot, check) of one round, as a cell; a slot with no checks gets UNMEASURED cells
    for every check of its kind, so its absence of numbers shows rather than vanishes."""
    cells: dict[tuple[str, str], dict[str, Any]] = {}
    seen: set[str] = set()
    for row in rnd.rows:
        slot = row["slot"]
        if slot in seen:
            raise AggregateError(
                f"round {rnd.name}: slot {slot!r} twice in COMPARISON.json; {NEVER_MERGE}"
            )
        seen.add(slot)
        checks = row_checks(row)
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
        for check in checks:
            name = check_name(check["check"])
            if name not in CHECK_META:
                raise AggregateError(
                    f"round {rnd.name}, {slot}: unknown check {name!r} "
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
                f"round {rnd.name}, {slot}: the figure FAILs but no check or excuse explains it; "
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


def totals(rnd: Round, cells: dict[tuple[str, str], dict[str, Any]]) -> dict[str, dict[str, Count]]:
    """Per run: figure comparisons by status and check results by state, each in its own unit."""
    figures: dict[str, Count] = {}
    for row in rnd.rows:
        figures[row["status"]] = figures.get(row["status"], Count(0, FIGURES)) + Count(1, FIGURES)
    checks = {s: Count(0, CHECK_RESULTS) for s in STATES}
    for cell in cells.values():
        checks[cell["state"]] = checks[cell["state"]] + Count(1, CHECK_RESULTS)
    return {"figures": figures, "checks": checks}


def _summed(parts: list[dict[str, dict[str, Count]]]) -> dict[str, dict[str, Any]]:
    """A round's totals over its runs; Count refuses to add across units."""
    out: dict[str, dict[str, Count]] = {"figures": {}, "checks": {}}
    for part in parts:
        for kind, counts in part.items():
            for key, count in counts.items():
                out[kind][key] = out[kind][key] + count if key in out[kind] else count
    return {kind: {k: v.as_json() for k, v in counts.items()} for kind, counts in out.items()}


def _runs_by_round(runs: list[Round]) -> dict[str, list[Round]]:
    """Runs grouped by round label in the order given, refusing a repeated (round, variant) and
    two runs of one round against the same reference."""
    grouped: dict[str, list[Round]] = {}
    for run in runs:
        grouped.setdefault(run.label, []).append(run)
    for label, group in grouped.items():
        variants = [r.variant for r in group]
        if len(set(variants)) != len(variants):
            raise AggregateError(f"round {label}: variant repeated {variants}")
        refs = [r.provenance["reference"]["tree_sha256"] for r in group]
        if len(set(refs)) != len(refs):
            raise AggregateError(f"round {label}: two runs against one reference; {NEVER_MERGE}")
    return grouped


def aggregate(runs: list[Round]) -> dict[str, Any]:
    """The cross-round view. Columns are rounds; a cell is keyed (slot, variant, check), so a
    round compared against two references contributes two rows per slot, never one merged row."""
    if not runs:
        raise AggregateError("no rounds given")
    grouped = _runs_by_round(runs)
    labels = list(grouped)
    per_run = {(r.label, r.variant): round_cells(r) for r in runs}
    # First-seen order: rounds as given, rows as each run has them.
    keys: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for r in runs:
        for slot, check in per_run[(r.label, r.variant)]:
            key = (slot, r.variant, check)
            if key not in seen:
                seen.add(key)
                keys.append(key)
    cells = []
    for slot, variant, check in keys:
        unit, tier = CHECK_META[check]
        cells.append(
            {
                "slot": slot,
                "variant": variant,
                "check": check,
                "unit": unit,
                "tier": tier,
                "rounds": {
                    lab: per_run.get((lab, variant), {}).get((slot, check), {"state": ABSENT})
                    for lab in labels
                },
            }
        )
    slots = {
        lab: {(s, r.variant) for r in grouped[lab] for s, _ in per_run[(lab, r.variant)]}
        for lab in labels
    }
    every = set.intersection(*slots.values())
    rounds_out = []
    for lab in labels:
        run_totals = [totals(r, per_run[(lab, r.variant)]) for r in grouped[lab]]
        rounds_out.append(
            {
                "label": lab,
                "runs": [
                    {
                        "variant": r.variant,
                        "dir": str(r.directory),
                        "provenance": r.provenance,
                        **{
                            kind: {k: v.as_json() for k, v in counts.items()}
                            for kind, counts in t.items()
                        },
                    }
                    for r, t in zip(grouped[lab], run_totals, strict=True)
                ],
                **_summed(run_totals),
            }
        )
    return {
        "format": OUT_FORMAT,
        "states": [*STATES, ABSENT],
        "rounds": rounds_out,
        "slots_not_in_every_round": {
            lab: [f"{s} [{v}]" if v else s for s, v in sorted(slots[lab] - every)] for lab in labels
        },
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
        out += [f"### {r['label']}", ""]
        for run in r["runs"]:
            p = run["provenance"]
            ref, build, lim = p["reference"], p["build"], p["limits"]
            out += [
                f"- **run{(' ' + run['variant']) if run['variant'] else ''}**: reference "
                f"`{ref['path']}` (tree sha256 {ref['tree_sha256'][:12]}; "
                f"SHA256SUMS {(ref['sha256sums_sha256'] or 'none')[:12]})",
                f"  - build: `{build['record']}` (sha256 {build['sha256'][:12]}), report "
                f"{build['report']}, af {str(build['af_commit'])[:12]} dirty {build['af_dirty']}, "
                f"release {str(build['af_release'])[:12]}",
                f"  - limits: `{lim['path']}` (sha256 {lim['sha256'][:12]}, "
                f"{lim['adoption_status']})",
                f"  - compared by af {str(p['compared_by'].get('commit'))[:12]}, "
                f"match {p['match']}",
            ]
            if p.get("reconstructed"):
                out.append(f"  - **RECONSTRUCTED provenance:** {p['reconstructed']}")
            if len(r["runs"]) > 1:
                figs = ", ".join(f"{k} {v['n']}" for k, v in run["figures"].items())
                out.append(f"  - {FIGURES}: {figs}")
        figs = ", ".join(f"{k} {v['n']}" for k, v in r["figures"].items())
        checks = ", ".join(f"{k} {v['n']}" for k, v in r["checks"].items())
        out += [f"- {FIGURES}: {figs}", f"- {CHECK_RESULTS}: {checks}", ""]
    out += [
        "## Check results by round",
        "",
        "| slot | variant | check | unit | tier | " + " | ".join(labels) + " |",
        "|---|---|---|---|---|" + "---|" * len(labels),
    ]
    for c in view["cells"]:
        row = [c["slot"], c["variant"] or "-", c["check"], c["unit"], c["tier"]] + [
            _fmt(c["rounds"][lab]) for lab in labels
        ]
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out) + "\n"


def parse_round(text: str) -> tuple[str, str, Path]:
    name, sep, path = text.partition("=")
    label, _, variant = name.partition(":")
    if not sep or not label or not path:
        raise argparse.ArgumentTypeError(f"--round wants LABEL[:VARIANT]=DIR, got {text!r}")
    return label, variant, Path(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate several rounds' comparisons.")
    parser.add_argument(
        "--round",
        dest="rounds",
        type=parse_round,
        action="append",
        required=True,
        help="LABEL[:VARIANT]=DIR holding COMPARISON.json and its provenance, in column order; "
        "one per run, and a round compared against several references gives one run per "
        "reference, each with its own VARIANT",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        view = aggregate([read_round(lab, path, var) for lab, var, path in args.rounds])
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
