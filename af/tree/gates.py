"""Gates on a tree built away from the laptop: before publish, and after the copy home.

These were three scripts kept beside the launch kits in the working notes (written by the
trees workstream, 8-13 Oct 2026), copied by sha256 into each wave. They move here unchanged in
what they check, so that the job that builds a tree (af.ops.job) runs them from the same
release as the build, and so that they are tested.

- :func:`gate_populate` runs between ``--until populate`` and ``--until publish``. The
  sibling-conflict limit is otherwise enforced only in the *clades* stage, which a build site
  without sequences never runs: without this gate a tree over the limit publishes and moves
  CURRENT there, and the first thing to notice is the check after the copy home.
- :func:`trunk_check` asks whether a clade's founder sits under its parent clade's founder and
  whether the clade's leaves carry its amino-acid states. Placement, sibling conflicts and the
  Nextclade agreement guard do not look at this: a build once hung a block of one clade's
  leaves on a reversion edge beside its parent and passed every other gate. The states and the
  limit are passed in, never looked up; this is a check on a named region.
- :func:`check_copy` runs on a version copied into another store: Store.verify, then the
  recorded numbers against the limits. A copy that lost a record cannot look like a pass.

Every check that cannot find its number fails (MISSING), so a gate can stop a line. The
sibling-conflict check **delegates** to :func:`af.clades.conflicts.check_conflicts` and must
keep doing so: it follows the current definition of a conflict (the limit is on
``leaves_in_label``, not on ``leaves`` and not on the number of conflicts), and a restatement
here would silently keep an old one.

The printed last lines (``GATE PASS``, ``TRUNK PASS``, ``CLEARED ...``) are what launch
scripts and logs look for; keep them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from af.clades.conflicts import (
    ConflictError,
    check_conflicts,
    conflict_limit_for,
    load_conflict_limits,
)
from af.store import Store
from af.util.subtypes import SubtypeError, subtypes

TREE_JSON = "tree.json"
NODES = "nodes.parquet"


@dataclass
class Report:
    """What a gate printed, and what failed. ``passed`` only when nothing failed."""

    lines: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    verdict: str = ""

    @property
    def passed(self) -> bool:
        return not self.failed

    def say(self, text: str) -> None:
        self.lines.append(text)

    def check(self, name: str, value: object, ok: bool | None, want: str) -> None:
        """One limit: PASS or FAIL, or MISSING when the number was not recorded (a failure)."""
        if ok is None:
            self.failed.append(f"{name}: not recorded")
            self.say(f"  MISSING  {name} (want {want})")
            return
        self.say(f"  {'PASS' if ok else 'FAIL'}     {name} = {value}  (want {want})")
        if not ok:
            self.failed.append(f"{name} = {value}, want {want}")

    def text(self) -> str:
        return "\n".join([*self.lines, self.verdict]) + "\n"


def _subtype_name(meta: dict[str, Any], report: Report) -> str | None:
    """The limits file keys on af's subtype name ("A(H3N2)"); tree.json records the key."""
    try:
        return subtypes().by_key(str(meta.get("subtype"))).name
    except SubtypeError as error:
        report.failed.append(f"sibling conflicts: unknown subtype {meta.get('subtype')!r}")
        report.say(f"  MISSING  sibling conflicts: {error}, so no limit can be looked up")
        return None


def _conflicts(meta: dict[str, Any], limits: Path, tree: str, report: Report) -> None:
    review = meta.get("counts", {}).get("clade_review")
    listed = (review or {}).get("topmost") or []
    largest = max((c.get("leaves_in_label", c["leaves"]) for c in listed), default=0)
    name = _subtype_name(meta, report)
    if name is None:
        return
    try:
        limit = conflict_limit_for(load_conflict_limits(limits), name)
        check_conflicts(review, limit, tree)
    except ConflictError as refusal:
        report.failed.append("sibling conflicts: refused by af.clades.conflicts")
        report.say(f"  FAIL     sibling conflicts: {refusal}")
    else:
        report.say(
            f"  PASS     sibling conflicts: largest covers {largest:,} leaves in its label  "
            f"(want < {limit.max_topmost_conflict_leaves:,} for {name})"
        )


def _review_summary(review: dict[str, Any] | None) -> tuple[int, int, dict[str, Any]]:
    listed = (review or {}).get("topmost") or []
    under = max((c["leaves"] for c in listed), default=0)
    in_label = max((c.get("leaves_in_label", c["leaves"]) for c in listed), default=0)
    return under, in_label, (review or {}).get("counts") or {}


def _cut_removed(meta: dict[str, Any]) -> int | None:
    """Leaves cut after the build to a keep list, or None for a tree that was not cut."""
    cut = (meta.get("build") or {}).get("cut_after_build")
    return None if cut is None else int(cut["removed"])


def gate_populate(
    i6: Path, export: Path, conflict_limits: Path, clade_pin: str, *, placement: float
) -> Report:
    """The populate output in the work area, before publish. ``clade_pin`` is the full
    nomenclature commit the tree must be labelled at; ``placement`` the least correlation."""
    meta = json.loads((i6 / TREE_JSON).read_text())
    selection = json.loads(export.read_text())
    counts = meta.get("counts", {})
    report = Report()
    report.say(f"GATE {i6}")
    sequences = selection["sequences"]
    report.say(
        f"  export {sequences['dataset']}@{sequences['version']}, {selection['leaves']} leaves"
    )

    dropped = meta.get("excluded_before_build")
    dropped_n = len(dropped) if isinstance(dropped, list) else dropped
    total = None if dropped_n is None else meta["leaves"] + int(dropped_n)
    # A build cut to a keep list (af.tree.keep) holds fewer leaves than the export by design; the
    # cut is recorded in the build block, and is counted here so the total still closes.
    removed = _cut_removed(meta)
    if removed is None:
        name, value = "leaves + dropped pre-build", f"{meta['leaves']} + {dropped_n}"
    else:
        name = "leaves + dropped pre-build + cut after build"
        value = f"{meta['leaves']} + {dropped_n} + {removed}"
        total = None if total is None else total + removed
    report.check(
        name,
        value,
        None if total is None else total == selection["leaves"],
        f"= the export's {selection['leaves']}",
    )
    pin = str(meta.get("clade_set_version"))
    report.check("clade pin", pin, pin.endswith("@" + clade_pin), f"...@{clade_pin}")
    slope = (counts.get("clock_direction") or {}).get("slope_ml_per_year")
    report.check("clock slope/yr", slope, None if slope is None else slope > 0, "> 0")
    measured = (counts.get("placement") or {}).get("correlation")
    report.check(
        "placement correlation",
        measured,
        None if measured is None else measured >= placement,
        f">= {placement}",
    )
    report.say(
        f"  INFO     leaves without a clade = {counts.get('leaves_without_clade')} (no limit here)"
    )

    review = counts.get("clade_review")
    under, in_label, review_counts = _review_summary(review)
    listed = (review or {}).get("topmost") or []
    # The current engine records recovered_nodes and leaves_in_label; a review without them was
    # written by an older one, whose numbers would mislead here.
    current = "recovered_nodes" in review_counts and all("leaves_in_label" in c for c in listed)
    report.say(
        f"  INFO     topmost conflicts {review_counts.get('topmost')}; "
        f"largest {under:,} by leaves, {in_label:,} by leaves_in_label; "
        f"recovered_nodes {review_counts.get('recovered_nodes', '(not recorded)')}"
    )
    report.check("review written by the current engine", current, current, "True")
    _conflicts(meta, conflict_limits, str(i6), report)
    report.verdict = (
        "GATE PASS"
        if report.passed
        else f"GATE FAIL: {len(report.failed)} check(s): " + "; ".join(report.failed)
    )
    return report


def parse_states(texts: Sequence[str]) -> list[tuple[int, str]]:
    """``94N`` -> (94, "N"). Anything else is refused: a typo must not check nothing."""
    states = []
    for text in texts:
        match = re.fullmatch(r"(\d+)([A-Z])", text)
        if not match:
            raise ValueError(f"state {text!r} is not <position><amino acid>")
        states.append((int(match[1]), match[2]))
    if not states:
        raise ValueError("no states given")
    return states


def trunk_check(
    directory: Path, parent: str, child: str, states: Sequence[tuple[int, str]], *, limit: int
) -> Report:
    """Is ``child``'s largest founder under a ``parent`` node, and do ``child`` leaves carry
    ``states``? ``limit``: the most leaves allowed to contradict one state (no default: it is
    measured per region, a few times the ordinary background and well under a fault).

    Reads nodes.parquet only, so it runs on a populate directory before publish as well as on
    a published version. A founder is a node labelled with the clade whose parent is not.
    """
    import pyarrow.parquet as pq

    columns = ["node_id", "parent_id", "is_leaf", "n_leaves", "clade", "aa", "aa_subs"]
    rows = pq.read_table(directory / NODES, columns=columns).to_pylist()
    by = {row["node_id"]: row for row in rows}
    report = Report()

    def founders(clade: str) -> list[dict[str, Any]]:
        found = [
            row
            for row in rows
            if row["clade"] == clade
            and not row["is_leaf"]
            and (row["parent_id"] is None or by[row["parent_id"]]["clade"] != clade)
        ]
        return sorted(found, key=lambda row: -row["n_leaves"])

    report.say(f"TRUNK {directory}  {parent} > {child}")
    for clade in (parent, child):
        found = founders(clade)
        if not found:
            report.say(f"  MISSING  no internal founder node for {clade}")
            report.failed.append(f"no founder for {clade}")
            continue
        shown = ", ".join(f"{row['n_leaves']:,} leaves {row['aa_subs']}" for row in found[:3])
        report.say(f"           {clade}: {len(found)} internal founder(s): {shown}")
    if report.failed:
        report.verdict = "TRUNK FAIL: " + "; ".join(report.failed)
        return report

    founder = founders(child)[0]
    above: list[str | None] = []
    node = founder
    while node["parent_id"] is not None and len(above) < 12:
        node = by[node["parent_id"]]
        above.append(node["clade"])
    nested = parent in above
    report.say(
        f"  {'PASS' if nested else 'FAIL':<8} {child} founder ({founder['n_leaves']:,} leaves) "
        f"has an ancestor labelled {parent} = {nested}  (the 12 above: {above})"
    )
    if not nested:
        report.failed.append(f"{child} founder is not under a {parent} node")

    leaves = [row for row in rows if row["is_leaf"] and row["clade"] == child]
    contradicted = 0
    for position, amino in states:
        other = sum(1 for row in leaves if row["aa"][position - 1] not in (amino, "X", "-"))
        contradicted = max(contradicted, other)
        report.say(f"           {child} leaves not {position}{amino}: {other:,} of {len(leaves):,}")
    ok = contradicted <= limit
    report.say(
        f"  {'PASS' if ok else 'FAIL':<8} most {child} leaves contradicting one state = "
        f"{contradicted:,}  (want <= {limit:,})"
    )
    if not ok:
        report.failed.append(f"{contradicted:,} {child} leaves contradict a state of {child}")
    report.verdict = "TRUNK PASS" if report.passed else "TRUNK FAIL: " + "; ".join(report.failed)
    return report


def check_copy(
    store_root: Path,
    dataset: str,
    conflict_limits: Path,
    *,
    placement: float,
    unlabelled: int,
) -> Report:
    """The CURRENT version of ``trees/<dataset>`` in ``store_root``, after a copy: verified,
    then its recorded numbers against the limits. Agreement with Nextclade is measured by the
    clades workstream and is not checked here."""
    store = Store.open(store_root)
    ref = store.current("trees", dataset)
    store.verify(ref)
    version = store.resolve(ref)
    meta = json.loads((version / TREE_JSON).read_text())
    counts = meta.get("counts", {})
    nwk = hashlib.sha256((version / "tree.nwk").read_bytes()).hexdigest()
    # test_only is in the publish event's summary (HISTORY.jsonl), not in tree.json.
    summary: dict[str, Any] = {}
    for event in store.history("trees", dataset):
        if event.get("version") == ref.version and event.get("summary"):
            summary = event["summary"]

    report = Report()
    report.say(
        f"trees/{dataset}@{ref.version}  (Store.verify OK, manifest {ref.manifest_sha256[:12]})"
    )
    report.say(
        f"  purpose {meta['purpose']}  test_only {summary.get('test_only', '(no publish event)')}"
    )
    report.say(
        f"  leaves {meta['leaves']}  internal {meta['internal_nodes']}  "
        f"embargoed {meta['embargoed_leaves']}  dropped pre-build {meta['excluded_before_build']}"
    )
    if (removed := _cut_removed(meta)) is not None:
        cut = meta["build"]["cut_after_build"]
        report.say(
            f"  cut after build to a keep list: {removed} removed, {cut['kept']} kept "
            f"(list sha256 {cut['list_sha256'][:12]})"
        )
    report.say(f"  asr {meta['asr']['version']}  clades {meta.get('clade_set_version')}")
    report.say(f"  tree.nwk sha256 {nwk}")

    clock = counts.get("clock_direction") or {}
    slope = clock.get("slope_ml_per_year")
    report.check("clock slope/yr", slope, None if slope is None else slope > 0, "> 0")
    if (corr := clock.get("correlation")) is not None:
        report.say(f"           clock correlation = {corr:.4f} (reported, no limit)")
    measured = (counts.get("placement") or {}).get("correlation")
    report.check(
        "placement correlation",
        measured,
        None if measured is None else measured >= placement,
        f">= {placement}",
    )
    if (own := ((counts.get("placement") or {}).get("limit") or {}).get("minimum")) is not None:
        report.say(f"           the build's own recorded limit = {own}")
    without = counts.get("leaves_without_clade")
    report.check(
        "leaves without a clade",
        without,
        None if without is None else without <= unlabelled,
        f"<= {unlabelled}",
    )
    review = counts.get("clade_review")
    under, in_label, review_counts = _review_summary(review)
    truncated = " (list truncated)" if (review or {}).get("topmost_truncated") else ""
    report.say(
        f"           topmost conflicts = {review_counts.get('topmost')} nodes{truncated}; "
        f"largest by leaves in the label {in_label:,} (the limit is on this), "
        f"by all leaves under the node {under:,}"
    )
    _conflicts(meta, conflict_limits, f"trees/{dataset}@{ref.version}", report)
    report.verdict = (
        "\nCLEARED on the checks measurable here (Nextclade agreement is measured separately)"
        if report.passed
        else f"\nNOT CLEARED: {len(report.failed)} check(s) failed: " + "; ".join(report.failed)
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    populate = commands.add_parser("populate", help=gate_populate.__doc__)
    populate.add_argument("i6", type=Path)
    populate.add_argument("export", type=Path)
    populate.add_argument("conflict_limits", type=Path)
    populate.add_argument("clade_pin")
    populate.add_argument("--placement", type=float, required=True)
    trunk = commands.add_parser("trunk", help=trunk_check.__doc__)
    trunk.add_argument("directory", type=Path)
    trunk.add_argument("parent")
    trunk.add_argument("child")
    trunk.add_argument("states", nargs="+", help="amino-acid states of the child, e.g. 94N")
    trunk.add_argument("--limit", type=int, required=True)
    copy = commands.add_parser("copy", help=check_copy.__doc__)
    copy.add_argument("store", type=Path)
    copy.add_argument("dataset")
    copy.add_argument("conflict_limits", type=Path)
    copy.add_argument("--placement", type=float, required=True)
    copy.add_argument("--unlabelled", type=int, required=True)
    args = parser.parse_args(argv)
    if args.command == "populate":
        report = gate_populate(
            args.i6, args.export, args.conflict_limits, args.clade_pin, placement=args.placement
        )
    elif args.command == "trunk":
        try:
            states = parse_states(args.states)
        except ValueError as error:
            parser.error(str(error))
        report = trunk_check(args.directory, args.parent, args.child, states, limit=args.limit)
    else:
        report = check_copy(
            args.store,
            args.dataset,
            args.conflict_limits,
            placement=args.placement,
            unlabelled=args.unlabelled,
        )
    sys.stdout.write(report.text())
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
