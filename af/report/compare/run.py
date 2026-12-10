"""Run the same-science comparison for a built report against a set of reference I7s.

Reads the report's build record (``<id>.build.json``: which figures it used), finds the
reference I7 for each slot (``<reference>/<slot with / as .>.i7.json``), compares, applies the
limits file, and writes ``COMPARISON.json`` and ``COMPARISON.md``. Every figure is compared.

**Exit status**: 0, no gated check fails; **1, the comparison ran and found differences** (a
gated check fails, or a page is a STOP): a RESULT, with both files written, and on rounds
still being matched the usual one, so a wrapper must not treat it as a failure of the tool;
2, an error (bad arguments, or an exception: what was written, if anything, is not a finished
comparison).

Every row names the files it compared, as they were (``compared``: resolved path, mtime and
sha256 of each side's file: the I7 figure records, the report PDFs for ``page/`` rows, the
stat files): files here are rebuilt while others read them, and a row copied out of this file
must still say which build it measured.

Known differences are data, not code (design rule 9): an ``[[expected]]`` entry in the limits
file names a slot, a check and the reason (e.g. a deliberate rotation, or a curated arrangement
not yet set as an override). A failing check covered by one is reported as "expected" with its
reason. An expectation whose check passes is **stale** and counts as a failure (design rule 1:
a rule that matches nothing is an error), so the list cannot silently outlive its reason.

Known sets of points can also be excused (``[[excused]]``): taken out of the comparison on
named slots, with the approved reason, so the rest of the check still bites.

Run: ``python -m af.report.compare.run BUILD_RECORD REFERENCE_DIR --limits L.toml --out DIR``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import tomllib
import traceback
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from af.report.compare import (
    ae_hash,
    geo,
    maps,
    pagedraw,
    pagetext,
    provenance,
    sidebyside,
    treepage,
    trees,
)
from af.report.compare import stat as stat_compare
from af.report.compare.tables import (
    TABLE_CHECKS,
    compare_figure,
    figure_charts,
    table_checks,
    table_lines,
    table_slot,
)
from af.report.howmade import figure_warnings
from af.store import Store, StoreRef
from af.store.work import PathsConfig
from af.tables.labs import Lab, read_labs
from af.util.artefacts import sha256_path
from af.util.config import ConfigError, load_config
from af.util.running import running_af


@dataclass(frozen=True)
class MapLimits:
    antigens_jaccard_min: float | None = None
    sera_jaccard_min: float | None = None
    clade_ari_min: float | None = None
    p95_displacement_max: float | None = None
    # The worst single point, gated (Q398 a, Sarah, 30 Nov 2026). It catches the one failure a
    # p95 cannot: with p95 <= 1e-3 and frac > 1 u = 0, a single point moved 0.5 u passes every
    # other gated check. The default stays unset, so a round that has not adopted a value keeps
    # reporting the max and gating nothing -- the limit is per round, like every other one here.
    #
    # A value at or below maps.IDENTICAL_MAX (1e-3) can only read UNMEASURED or FAIL, never "ok":
    # a layout whose worst point is inside that floor is declared identical and every
    # displacement check is then not tested (DISPLACEMENT_CHECKS, below). Consistent -- inside the
    # floor the two layouts count as the same map -- but it means a limit of 1e-3 turns no
    # existing n/t into a pass; it guards against a future move past the floor. A looser value
    # (0.5, say) passes and fails normally.
    max_displacement_max: float | None = None
    frac_moved_gt_1_max: float | None = None
    centroid_diff_max: float | None = None
    rotation_deg_max: float | None = None
    vaccine_differences_max: float | None = None  # antigens marked as a vaccine on one side only
    # |(af stress - reference stress) / reference stress| for the drawn projection on both sides,
    # gated only where the two maps draw the same points (af.report.compare.maps.stress_change)
    stress_rel_diff_max: float | None = None
    # Matched sera whose column base differs (00-v23's ruling, 27 Nov 2026: gate per serum, not
    # per map). 0 gates every base difference; an [[expected]] row excuses a slot with a reason.
    serum_base_differences_max: float | None = None
    colour_loss_max: float | None = (
        None  # share of ref-coloured antigens af leaves uncoloured (Q81)
    )
    # Antigens drawn on both sides with a different outline width (maps.outline_change): the
    # interim reports' new-antigen outlines (Q456, 6 Dec 2026). 0 gates every difference.
    outline_differences_max: float | None = None


@dataclass(frozen=True)
class TreeLimits:
    # Topology (compare.trees.topology): the worst transfer support of the reference's large
    # splits, the reference collapsed at collapse_mutations and the new tree at zero length.
    # Raw RF (rf_normalised_max) was withdrawn on 25 Sep 2026: it measured CMAPLE's seed.
    large_split_transfer_min: float | None = None
    collapse_mutations: int = 1  # measured basis: notes O-5.7 (11 Oct) and 27 Nov 2026
    clade_ari_min: float | None = None
    # tree figures (I7), reported and not gated until limits are agreed:
    leaves_jaccard_min: float | None = None
    order_spearman_min: float | None = None
    section_jaccard_min: float | None = None
    # The drawn page's shape against shipped's (compare.treepage; Q574, 9 Dec 2026): right
    # margin and bare top run in points, x extent and tip depth p25 as fractions. None reports
    # and never gates.
    page_right_margin_diff_max: float | None = None
    page_x_extent_rel_diff_max: float | None = None
    page_tip_depth_p25_diff_max: float | None = None
    page_bare_top_run_excess_max: float | None = None


@dataclass(frozen=True)
class GeoLimits:
    location_frac_diff_max: float | None = None
    clade_frac_diff_max: float | None = None


@dataclass(frozen=True)
class StatLimits:
    """Limits on the stat counts (:mod:`af.report.compare.stat`), per subtype.

    ``regions`` maps each af region to the reference continents it covers (e.g. one af region
    to two legacy continents). It is a declared partition: without it, or when it leaves a
    region out, region counts read unmeasured.
    """

    lab_month_frac_diff_max: float | None = None  # antigens per lab and month
    month_frac_diff_max: float | None = None  # antigens per month, all labs
    total_rel_diff_max: float | None = None  # antigens over the window's months
    region_frac_diff_max: float | None = None  # antigens per region, through ``regions``
    # shipped sera against af's legacy count (af.report.compare.legacy_sera), per measure and
    # lab; the legacy count is for comparison only, not af's serum measure (Q388 (b))
    legacy_sera_frac_diff_max: float | None = None
    regions: dict[str, list[str]] = field(default_factory=dict)


# What af.report.compare.draft writes into a drafted entry. A draft must never load as an
# approved difference, so every one of these is refused when limits are loaded.
DRAFT_APPROVER = "TO BE APPROVED"
DRAFT_DATE = dt.date(1, 1, 1)
DRAFT_REASON = "TO BE WRITTEN"


def draft_problems(approved_by: str, decided: dt.date, reason: str) -> list[str]:
    """Why an entry is still a draft (empty when it is a real, approved entry)."""
    problems = []
    if not approved_by.strip() or approved_by.strip() == DRAFT_APPROVER:
        problems.append(f"approved_by is {approved_by!r}: not approved")
    if decided == DRAFT_DATE:
        problems.append(f"decided is the draft placeholder {DRAFT_DATE.isoformat()}")
    if DRAFT_REASON in reason:
        problems.append(f"reason still contains {DRAFT_REASON!r}")
    return problems


@dataclass(frozen=True)
class Expected:
    """A named, approved known difference. Who approved it and when are required: an
    expectation without them is how exception lists rot. A drafted entry is refused.

    ``items`` names exactly what is excused, for checks that list what they found (the printed-page
    checks: the lines, counts or labels on one side only). With items, the check is excused only
    when everything it found is among them: a second missing sentence on the same page still fails.
    """

    slot: str
    check: str
    reason: str
    approved_by: str
    decided: dt.date
    items: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        problems = draft_problems(self.approved_by, self.decided, self.reason)
        if problems:
            raise ValueError(f"expected {self.slot} / {self.check}: {'; '.join(problems)}")


@dataclass(frozen=True)
class Amendment:
    """One change to an adopted set of limits: a limit added, changed or withdrawn."""

    date: dt.date
    by: str
    change: str


@dataclass(frozen=True)
class Adoption:
    """Who adopted this set of limits, when, and whether it is final.

    Required, and printed at the top of every comparison, so a provisional set cannot quietly
    become permanent: anyone reading a result sees its status without looking elsewhere.
    """

    status: str  # "provisional" or "final"
    adopted_by: str
    adopted: dt.date
    review: str = ""  # what re-tests a provisional set, and when
    amendments: list[Amendment] = field(default_factory=list)  # printed with the status


@dataclass(frozen=True)
class Excused:
    """Named points taken out of the comparison on some slots, with the approved reason.

    For a difference that is a known set of points (e.g. antigens af shows because a legacy hide
    rule was dropped), where excusing a whole check would also hide unrelated differences. The
    point keys (``name|passage_class`` or ``name|serum_id``, one per line) live in a private
    file beside the limits, never in code. Every listed point must still be a one-sided
    difference on every listed slot: one found on both sides, or on neither, makes the entry
    stale, and a stale entry fails.
    """

    slots: list[str]
    points: Path
    reason: str
    approved_by: str
    decided: dt.date

    def __post_init__(self) -> None:
        problems = draft_problems(self.approved_by, self.decided, self.reason)
        if problems:
            raise ValueError(f"excused {self.points}: {'; '.join(problems)}")


@dataclass(frozen=True)
class CladesConfig:
    """Where to read clade definitions for mapping tree-figure labels to canonical names.

    The PIN is not configured: it is taken from the af tree figure being compared
    (provenance.inputs.clade_set, "<repository>@<commit>"), so the comparison cannot use a
    different nomenclature from the tree it compares.
    """

    paths: PathsConfig  # [paths]: nomenclature (the upstream clones) is required here
    local: Path  # acmacs-f-data clades/local.tsv (local sub-groups under their upstream parent)
    # The round's clade-tables snapshot (Q435; af.clades.snapshot): its clades.json gives the
    # local groups' signatures, from the acmacs-data commit the round names, never the tree.
    clade_tables: Path
    subtypes: dict[str, str]  # tree I7 subtype -> clade-set subtype, e.g. h3 = "A(H3N2)"


def load_clades(path: Path) -> CladesConfig:
    """Load a clades config; ``[paths] nomenclature`` must be set, since every mapping reads it."""
    from af.clades.snapshot import REPLACED

    if "clades_json" in tomllib.loads(Path(path).read_text()):
        raise ConfigError(path, [f"clades_json: {REPLACED}"])
    cfg = load_config(path, CladesConfig)
    if cfg.paths.nomenclature is None:
        raise ConfigError(path, ["[paths] nomenclature (the nomenclature clones) is required"])
    return cfg


def clade_set_for(tree_doc: dict[str, Any], cfg: CladesConfig, cache: dict[str, Any]) -> Any:
    """The clade set a tree figure was labelled with: its recorded pin plus the local layer."""
    from af.clades.importer import clades_json_signatures
    from af.clades.local import extend_from_file
    from af.clades.nomenclature import Pin, load_clade_set

    subtype = tree_doc["tree"]["subtype"]
    if subtype not in cfg.subtypes:
        raise ValueError(f"clades config: no clade-set subtype for tree subtype {subtype!r}")
    recorded = tree_doc["provenance"].get("inputs", {}).get("clade_set")
    if not recorded or "@" not in recorded:
        raise ValueError(f"tree figure ({subtype}) records no clade_set '<repository>@<commit>'")
    pin_text = recorded.split("+local", 1)[0]  # the local layer is added here, from local.tsv
    if pin_text in cache:
        return cache[pin_text]
    name = cfg.subtypes[subtype]
    repository, commit = pin_text.rsplit("@", 1)
    assert cfg.paths.nomenclature is not None  # load_clades checks it
    clade_set = load_clade_set(name, cfg.paths.nomenclature, Pin(name, repository, commit))
    from af.clades.local import load_local_clades
    from af.clades.snapshot import CLADES_JSON
    from af.clades.snapshot import load as load_tables

    # only the names local.tsv carries over: the ones whose signature the mapping uses
    used = {name: {row.name for row in load_local_clades(cfg.local).get(name, [])}}
    path = load_tables(cfg.clade_tables).path(CLADES_JSON)
    signatures = clades_json_signatures(path, names=used).get(name, {})
    cache[pin_text] = extend_from_file(clade_set, cfg.local, signatures=signatures)
    return cache[pin_text]


@dataclass(frozen=True)
class Limits:
    adoption: Adoption
    map: MapLimits = field(default_factory=MapLimits)
    tree: TreeLimits = field(default_factory=TreeLimits)
    geo: GeoLimits = field(default_factory=GeoLimits)
    stat: StatLimits = field(default_factory=StatLimits)
    expected: list[Expected] = field(default_factory=list)
    excused: list[Excused] = field(default_factory=list)


ONE_SIDED_LISTED = 25  # per slot, group and side, in COMPARISON.md; the JSON has them all

MAP_CHECKS = (
    "antigens jaccard", "sera jaccard", "clade ARI", "median displacement (not gated)",
    "p95 displacement", "max displacement", "frac moved > 1",
    "clade centroid max diff", "rotation deg", "reflected", "vaccine marks differ",
    "colour loss", "outline widths differ", "stress rel diff", "serum base differences",
    "p95 displ, bases agree (not gated)", "RMSD (not gated)",
)  # fmt: skip
"""Every map check, in the order :func:`map_checks` makes them: COMPARISON.md's map table takes its
headings from here and its cells from the checks, so a check made but not listed here shifts every
cell after it under the wrong heading (7 Dec 2026: "outline widths differ" sat under "stress rel
diff"). :func:`markdown` refuses a row whose checks differ from this list."""


def _check(name: str, value: float, op: str, limit: float | None) -> dict[str, Any]:
    if limit is None or math.isnan(value):  # reported, not gated
        return {"check": name, "value": value, "limit": limit, "ok": None}
    ok = value >= limit if op == ">=" else value <= limit
    return {"check": name, "value": value, "limit": limit, "ok": ok}


def _rotation_check(p: dict[str, Any], rotation: float, limit: float | None) -> dict[str, Any]:
    """The rotation check, or "no bulk": a map with no stable bulk has no orientation to test."""
    if p.get("orientation", {}).get("bulk") is False:
        return {"check": "rotation deg", "value": float("nan"), "limit": limit, "ok": None,
                "no_bulk": True}  # fmt: skip
    return _check("rotation deg", rotation, "<=", limit)


def _stress_check(st: dict[str, Any], limit: float | None) -> dict[str, Any]:
    """The stress check, or "n/t" with the reason: a stress difference is only a test between
    two maps that fit the same titres, and some ae projections record no stress at all (see
    :func:`af.report.compare.maps.stress_change`). The value is reported either way."""
    rel = st.get("rel_diff", float("nan"))
    if not st.get("tested"):
        return {"check": "stress rel diff", "value": rel, "limit": limit, "ok": None,
                "not_tested": st.get("why") or "stress not comparable"}  # fmt: skip
    return _check("stress rel diff", abs(rel), "<=", limit)


def _base_check(cb: dict[str, Any], limit: float | None) -> dict[str, Any]:
    """The column-base check, or UNMEASURED with the reason when no matched serum has a base.

    Design rule 1: a selector that matches nothing is an error, not a pass. ``differ`` is 0 both
    when every matched serum's base agrees and when no base was compared at all -- which is what
    a reference extracted before the bases existed gives -- so gating on the count alone turns an
    unmeasured map into a clean one. Any reference I7 whose sera carry no base therefore reads
    "unmeasured", whatever limit is set, and says how many sera that was.
    """
    compared = cb.get("compared")
    if not cb or not compared:
        sera, unknown = cb.get("sera", 0), cb.get("unknown", 0)
        return {"check": "serum base differences", "value": float("nan"), "limit": limit,
                "ok": None, "not_tested": (
                    f"no column base was compared: {sera} matched sera, {unknown} with no base "
                    "recorded on one or both sides (a reference extracted before the field "
                    "existed records none)")}  # fmt: skip
    return _check("serum base differences", float(cb.get("differ", float("nan"))), "<=", limit)


def _outline_check(antigens: dict[str, Any], limit: float | None) -> dict[str, Any]:
    """Outline widths that differ, or UNMEASURED when either side records none: a reference
    extracted before the field existed would otherwise read as agreeing (design rule 1)."""
    outline = antigens.get("outline")
    if not outline:
        return {"check": "outline widths differ", "value": float("nan"), "limit": limit,
                "ok": None, "not_tested": "no outline width recorded on one or both sides "
                "(an I7 written before the field existed records none)"}  # fmt: skip
    return _check("outline widths differ", float(outline["differ"]), "<=", limit)


def map_checks(res: dict[str, Any], lim: MapLimits) -> list[dict[str, Any]]:
    nan = float("nan")
    a, s = res["antigens"], res["sera"]
    p, c = res.get("procrustes", {}), res.get("clade_centroids", {})
    rotation = abs(p["rotation_deg"]) if "rotation_deg" in p else nan
    reflected = float(p["reflected"]) if "reflected" in p else nan
    checks = [
        _check("antigens jaccard", a["jaccard"], ">=", lim.antigens_jaccard_min),
        _check("sera jaccard", s["jaccard"], ">=", lim.sera_jaccard_min),
        _check("clade ARI", a["clade"]["adjusted_rand"], ">=", lim.clade_ari_min),
        # The typical move, reported and NOT gated (Q391, Sarah, 30 Nov 2026). It is the
        # statistic for the opposite failure to the max: many points drifting slightly. A MEAN was
        # considered and refused, because RMSD is already a column and dominates it -- RMSD >= mean
        # always, equal only when every distance is equal. Measured on synthetic 2,184-point
        # cases: a uniform 0.30 u drift gives mean 0.3003 against RMSD 0.3045, while one point at
        # 4.034 u gives mean 0.0189 against RMSD 0.0881, so the mean is the weaker detector of
        # both failures. The median separates them instead -- 0.3013 against 0.0171 -- in map
        # units, where RMSD confuses a broad drift with a few big movers.
        _check("median displacement (not gated)", p.get("median", nan), "<=", None),
        _check("p95 displacement", p.get("p95", nan), "<=", lim.p95_displacement_max),
        # Gated where a round sets a limit, reported everywhere else (Q389 a reserved the value to
        # Sarah "once Feb shows the distribution"; Q398 a, 30 Nov 2026, set it for Feb at 1e-3,
        # measured against all 76 of its pages lying between 6.5e-05 and 7.3e-05 u). The point it
        # belongs to is in the detail and printed as a note (maps.max_point_text).
        _check("max displacement", p.get("max", nan), "<=", lim.max_displacement_max),
        _check("frac moved > 1", p.get("frac_gt_1", nan), "<=", lim.frac_moved_gt_1_max),
        _check("clade centroid max diff", c.get("max_abs_diff", nan), "<=", lim.centroid_diff_max),
        _rotation_check(p, rotation, lim.rotation_deg_max),
        # A mirrored map is always a difference when orientation is gated at all.
        _check("reflected", reflected, "<=", 0.0 if lim.rotation_deg_max is not None else None),
        _check(
            "vaccine marks differ",
            float(
                len(a.get("vaccine_only_ref_keys", [])) + len(a.get("vaccine_only_new_keys", []))
            ),
            "<=",
            lim.vaccine_differences_max,
        ),  # fmt: skip
        _check("colour loss", a.get("colour", {}).get("lost_frac", nan), "<=", lim.colour_loss_max),
        _outline_check(a, lim.outline_differences_max),
        _stress_check(res.get("stress", {}), lim.stress_rel_diff_max),
        _base_check(res.get("column_bases", {}), lim.serum_base_differences_max),
        # The same displacement with the differing sera left out: reported beside the gated one,
        # so a base difference neither passes as agreement nor condemns the sera that agree.
        _check(
            "p95 displ, bases agree (not gated)",
            res.get("procrustes_bases_agree", {}).get("p95", nan),
            "<=",
            None,
        ),  # fmt: skip
        _check("RMSD (not gated)", p.get("rmsd", nan), "<=", None),
    ]
    if p.get("identical_layout"):
        for check in checks:
            if check["check"] in DISPLACEMENT_CHECKS:
                check.update(ok=None, not_tested="identical layout on both sides")
    if (recorded := p.get("orientation", {}).get("recorded")) is not None:
        why = recorded_orientation_why(recorded)
        for check in checks:
            if check["check"] in ORIENTATION_CHECK_NAMES:
                check.update(ok=None, not_tested=why)  # the fitted value stays
    return checks


ORIENTATION_CHECK_NAMES = ("rotation deg", "reflected")


def recorded_orientation_why(recorded: dict[str, Any]) -> str:
    """Why rotation and reflection are unmeasured when af drew the chart's own orientation
    (00-v25, 30 Nov 2026): the angle was copied from the round's chart, not derived by af, so a
    pass would compare the copy with its source. They never pass (``ok`` None: UNMEASURED); the
    fitted value is kept, because a replay that went wrong (the 76.4 degree bring-up smoke) shows
    there and nowhere else (08, 30 Nov 2026)."""
    return (
        "orientation recorded in the chart and replayed, not fitted by af "
        f"({recorded.get('degrees')} deg, det {recorded.get('transformation_det')}): "
        "rotation and reflection compare the reference with itself and are not evidence"
    )


# Set to UNMEASURED when both sides hold the same layout (maps.IDENTICAL_MAX). "max displacement"
# is deliberately NOT here: 00-v26 ruled (30 Nov 2026) that an identical layout must report the
# maximum and PASS rather than read UNMEASURED, because a check that can never read ok is a clean
# pass over nothing in a new costume. NB the value it reports is NOT 0: "identical" means every
# point is inside the floor, and on Feb the measured maxima are 6.5e-05 to 7.3e-05 u, which pass
# 1e-3 with two orders to spare. A real move past the floor leaves the identical-layout state
# altogether and is gated either way, so this changes which word is printed, not what is caught.
DISPLACEMENT_CHECKS = ("median displacement (not gated)", "p95 displacement",
                       "frac moved > 1",
                       "clade centroid max diff", "p95 displ, bases agree (not gated)")  # fmt: skip


def apply_expected(slot: str, checks: list[dict[str, Any]], expected: list[Expected]) -> None:
    """Mark checks covered by an expectation: "expected" if failing, "stale" if passing.

    The note says what was expected and what was found, so a stale entry reads as "this known
    difference has changed", not as a new bug.
    """
    for exp in expected:
        if exp.slot != slot:
            continue
        for check in checks:
            if check["check"] != exp.check:
                continue
            origin = f"{exp.reason} (approved by {exp.approved_by}, {exp.decided.isoformat()})"
            found = f"{check['value']:.3f} against limit {check['limit']}"
            beyond = Counter(check.get("items", [])) - Counter(exp.items) if exp.items else None
            if check["ok"] is False and beyond:
                check["expected"] = (
                    f"NOT excused: found {sorted(beyond.elements())} beyond the items signed for "
                    f"{origin}"
                )
            elif check["ok"] is False:
                check["ok"] = "expected"
                check["expected"] = f"expected difference: {origin}; found {found}"
            elif check["ok"] is True:
                check["ok"] = "stale"
                check["expected"] = (
                    f"STALE: expected this check to fail because {origin}, but found {found}, "
                    "within the limit. The known difference has changed; review the entry."
                )
            else:
                check["expected"] = f"{origin}; check is not gated, so nothing to compare"


def slot_status(checks: list[dict[str, Any]]) -> str:
    oks = [c["ok"] for c in checks]
    if False in oks or "stale" in oks:
        return "FAIL"
    return "ok (expected differences)" if "expected" in oks else "ok"


def read_keys(path: Path) -> set[str]:
    """Point keys, one per line; blank lines and ``#`` comments ignored. Empty is an error."""
    keys = {
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    if not keys:
        raise ValueError(f"{path}: no point keys")
    return keys


def _named(how: str) -> str:
    """The key excused-point files are written in: a person names a point by its name, so
    under identity matching they are read as ``loose`` names."""
    return "loose" if how == "identity" else how


def excuse_points(
    slot: str, ref: dict[str, Any], new: dict[str, Any], excused: list[tuple[Excused, set[str]]],
    how: str,
) -> list[dict[str, Any]]:  # fmt: skip
    """Remove excused points from both maps (in place); return one note per entry that applies."""
    notes = []
    for entry, keys in excused:
        if slot not in entry.slots:
            continue
        seen: dict[str, set[str]] = {"ref": set(), "new": set()}
        for side, doc in (("ref", ref), ("new", new)):
            for group in ("antigens", "sera"):
                points = doc["map"][group]
                kept = []
                for point in points:
                    key = maps.point_key(point, _named(how))
                    if key in keys and maps.drawn(point):
                        seen[side].add(key)
                    if key not in keys:
                        kept.append(point)
                doc["map"][group] = kept
        one_sided = seen["ref"] ^ seen["new"]
        stale = sorted(keys - one_sided)
        origin = f"{entry.reason} (approved by {entry.approved_by}, {entry.decided.isoformat()})"
        notes.append({
            "points": len(keys), "one_sided": len(one_sided & keys), "stale": len(stale),
            "note": (
                f"excused {len(keys)} points: {origin}" if not stale else
                f"STALE: {len(stale)} of {len(keys)} excused points are no longer a one-sided "
                f"difference ({origin}); review the list"
            ),
        })  # fmt: skip
    return notes


def load_limits(path: Path) -> Limits:
    """Load a limits file, refusing any drafted (unapproved) [[expected]] or [[excused]] entry.

    Checked on the raw tables first, so every draft is named in one ConfigError rather than the
    first one ending the load.
    """
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    problems = []
    for kind in ("expected", "excused"):
        for i, entry in enumerate(raw.get(kind, [])):
            decided = entry.get("decided")
            found = draft_problems(
                str(entry.get("approved_by", "")),
                decided if isinstance(decided, dt.date) else dt.date(1970, 1, 1),
                str(entry.get("reason", "")),
            )
            where = entry.get("slot") or entry.get("points") or f"#{i + 1}"
            problems += [f"{kind}[{i}] ({where}): {p}" for p in found]
    if problems:
        raise ConfigError(path, problems)
    return load_config(path, Limits)


def compare_report(
    record: dict[str, Any], reference: Path, limits: Limits, how: str,
    clades: CladesConfig | None = None, store: Store | None = None,
    stat: tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None] | None = None,
    tables: bool = False, pdfs: tuple[Path, Path] | None = None,
) -> tuple[list[dict[str, Any]], int]:  # fmt: skip
    """Compare every figure in a build ``record``; return the rows and the number failing.

    ``store`` is needed only for tree figures whose leaves are EPI_ISL keyed, which are matched
    to the reference by sequence (:mod:`af.report.compare.ae_hash`). ``stat`` is af's
    ``stat.json``, the reference made by :mod:`af.report.compare.reference_stat`, and af's
    legacy serum count (:mod:`af.report.compare.legacy_sera`, comparison only) or None: the
    build record lists figures only, so these are given apart, and add one row per subtype.
    ``tables`` adds a ``table/`` row per map figure: its titre table against the shipped chart's
    (:mod:`af.report.compare.tables`), which needs ``store`` to read af's chain chart.
    ``pdfs`` (af's report PDF, the reference's) adds a ``page/`` row per page pair: the printed
    text, which no figure record carries (:mod:`af.report.compare.pagetext`).
    """
    manifest = record
    if limits.adoption.status not in ("provisional", "final"):
        raise ValueError(f"adoption.status: {limits.adoption.status!r} not provisional|final")
    if limits.adoption.status == "provisional" and not limits.adoption.review:
        raise ValueError("adoption.review: a provisional set must say what re-tests it")
    known = {e.check for e in limits.expected}
    valid = [
        *MAP_CHECKS,
        *TREE_CHECKS,
        *GEO_CHECKS,
        *STAT_CHECKS,
        *TABLE_CHECKS,
        *pagetext.PAGE_CHECKS,
        *pagedraw.DRAW_CHECKS,
    ]
    unknown = sorted(known - set(valid))
    if unknown:
        raise ValueError(f"expected: unknown check names {unknown}; valid: {valid}")
    stat_rows = compare_stat(*stat[:2], limits, stat[2]) if stat is not None else []
    used = {f["slot"] for f in manifest["figures"]} | {row["slot"] for row in stat_rows}
    if tables:
        used |= {table_slot(f["slot"]) for f in manifest["figures"] if f["slot"].startswith("map/")}
    page_rows: list[dict[str, Any]] = []
    if pdfs is not None:
        drawn = pagetext.drawn_as_paths(
            json.loads(Path(f["i7"]).read_text())
            for f in manifest["figures"] if f["slot"].startswith("map/")
        )  # fmt: skip
        page_rows = pagetext.compare_pdfs(*pdfs, drawn)
        used |= {row["slot"] for row in page_rows}
    orphans = sorted(
        ({e.slot for e in limits.expected} | {s for e in limits.excused for s in e.slots}) - used
    )
    if orphans:
        raise ValueError(f"expected/excused: slots not in this report {orphans}")
    excused = [
        (entry, {maps.normalise_key(k, _named(how)) for k in read_keys(entry.points)})
        for entry in limits.excused
    ]
    rows: list[dict[str, Any]] = []
    failed = 0
    clade_cache: dict[str, Any] = {}
    for fig in manifest["figures"]:
        slot = fig["slot"]
        new = json.loads(Path(fig["i7"]).read_text())
        ref_path = reference / (slot.replace("/", ".") + ".i7.json")
        if new["kind"] == "placeholder":
            rows.append({"slot": slot, "status": "placeholder"})
        elif not ref_path.is_file():
            rows.append({"slot": slot, "status": "no reference"})
        elif new["kind"] == "map":
            ref = json.loads(ref_path.read_text())
            notes = excuse_points(slot, ref, new, excused, how)
            res = maps.compare(ref, new, how)
            checks = map_checks(res, limits.map)
            apply_expected(slot, checks, limits.expected)
            status = "FAIL" if any(n["stale"] for n in notes) else slot_status(checks)
            failed += status == "FAIL"
            rows.append({"slot": slot, "status": status, "checks": checks, "detail": res,
                         "excused": notes,
                         "flags": list(new["map"].get("flags", [])),
                         "warnings": figure_warnings(new)})  # fmt: skip
            if tables:
                rows.append(table_row(slot, new, ref, store, limits.expected, reference))
                failed += rows[-1]["status"] == "FAIL"
        elif new["kind"] == "geo":
            res = geo_month(json.loads(ref_path.read_text()), new)
            checks = geo_checks(res, limits.geo)
            apply_expected(slot, checks, limits.expected)
            status = slot_status(checks)
            failed += status == "FAIL"
            rows.append({"slot": slot, "status": status, "geo_checks": checks, "detail": res})
        elif new["kind"] == "tree":
            clade_set = clade_set_for(new, clades, clade_cache) if clades else None
            hashes, source = ae_hash.figure_hashes(store, new)
            ref_doc = json.loads(ref_path.read_text())
            res = trees.compare_figures(ref_doc, new, clade_set, hashes)
            res["matching"].update(source)
            res["topology"] = tree_topology(ref_doc, new, store, limits.tree.collapse_mutations)
            res["page"] = treepage.measure(ref_doc, ref_path, new, Path(fig["i7"]))
            checks = tree_checks(res, limits.tree)
            apply_expected(slot, checks, limits.expected)
            status = slot_status(checks)
            failed += status == "FAIL"
            rows.append({"slot": slot, "status": status, "tree_checks": checks, "detail": res})
        else:
            rows.append({"slot": slot, "status": f"{new['kind']}: not compared on I7 yet"})
    rows += stat_rows
    failed += sum(row["status"] == "FAIL" for row in stat_rows)
    for row in page_rows:
        apply_expected(row["slot"], row["page_checks"], limits.expected)
        row["status"] = pagetext.page_status(row["page_checks"], slot_status(row["page_checks"]))
        failed += row["status"] in ("FAIL", pagetext.STOP)
    rows += page_rows
    stamp_rows(rows, manifest, reference, pdfs)
    return rows, failed


def stamp(path: Path | None, cache: dict[Path, dict[str, Any]]) -> dict[str, Any] | None:
    """Which file a row compared, as it was when compared: resolved path, mtime (UTC) and
    sha256. Each file is hashed once however many rows name it."""
    if path is None or not path.is_file():
        return None
    path = path.resolve()
    if path not in cache:
        mtime = dt.datetime.fromtimestamp(path.stat().st_mtime, tz=dt.UTC)
        cache[path] = {"path": str(path), "mtime": mtime.isoformat(timespec="seconds"),
                       "sha256": sha256_path(path)}  # fmt: skip
    return cache[path]


def stamp_rows(
    rows: list[dict[str, Any]], manifest: dict[str, Any], reference: Path,
    pdfs: tuple[Path, Path] | None, cache: dict[Path, dict[str, Any]] | None = None,
) -> None:  # fmt: skip
    """Set ``compared`` on every figure, table and page row (see the module)."""
    cache = {} if cache is None else cache
    files: dict[str, tuple[Path, Path | None]] = {}
    for fig in manifest["figures"]:
        pair = (Path(fig["i7"]), reference / (fig["slot"].replace("/", ".") + ".i7.json"))
        files[fig["slot"]] = pair
        if fig["slot"].startswith("map/"):
            files[table_slot(fig["slot"])] = pair
    for row in rows:
        if row["slot"] in files:
            new, ref = files[row["slot"]]
        elif row["slot"].startswith("page/") and pdfs is not None:
            new, ref = pdfs
        else:
            continue
        row["compared"] = {"new": stamp(new, cache), "reference": stamp(ref, cache)}


def table_row(
    slot: str, new: dict[str, Any], ref: dict[str, Any], store: Store | None,
    expected: list[Expected], reference: Path,
) -> dict[str, Any]:  # fmt: skip
    """A map figure's titre-table row; no limits are set yet, so its checks are reported, not
    gated (FIDELITY-PLAN §6.1 item 6: Sarah sets them once Feb is measured). The row names the
    reference directory and both charts: one round may have several reference directories with
    the same slots, which must never be read as one."""
    row_slot = table_slot(slot)
    try:
        ref_chart, new_chart, charts = figure_charts(new, ref, store)
    except ValueError as exc:
        return {"slot": row_slot, "status": f"not compared: {exc}", "reference_dir": str(reference)}
    res = compare_figure(ref_chart, new_chart)
    res["charts"] = {"reference_dir": str(reference), **charts}
    checks = table_checks(res, {})
    apply_expected(row_slot, checks, expected)
    return {"slot": row_slot, "status": slot_status(checks), "table_checks": checks, "detail": res}


GEO_CHECKS = ("dots by location, frac diff", "dots by clade, frac diff", "same month")


def geo_month(ref: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Compare two one-month geo I7s with compare.geo (which takes a periods list)."""

    def periods(doc: dict[str, Any]) -> dict[str, Any]:
        g = doc["geo"]
        return {"periods": [{"period": g["month"], "locations": g["locations"]}]}

    res = geo.compare(periods(ref), periods(new))
    month = ref["geo"]["month"]
    res["same_month"] = month == new["geo"]["month"]
    res["month"] = res["per_month"].get(month)
    return res


def geo_checks(res: dict[str, Any], lim: GeoLimits) -> list[dict[str, Any]]:
    m = res["month"] or {
        "location": {"frac_diff": float("nan")},
        "clade": {"frac_diff": float("nan")},
    }
    return [
        _check(
            "dots by location, frac diff",
            m["location"]["frac_diff"],
            "<=",
            lim.location_frac_diff_max,
        ),  # fmt: skip
        _check("dots by clade, frac diff", m["clade"]["frac_diff"], "<=", lim.clade_frac_diff_max),
        _check("same month", float(res["same_month"]), ">=", 1.0),  # a different month always fails
    ]


STAT_CHECKS = (
    "same window", "antigens by lab and month, frac diff", "antigens by month, frac diff",
    "antigens window total, rel diff", "antigens by region, frac diff",
    "sera (legacy rule), frac diff",
)  # fmt: skip


def _unmeasured(name: str, why: str) -> dict[str, Any]:
    """A check that cannot be made. It is never a pass: the cell reads UNMEASURED, with why."""
    return {"check": name, "value": float("nan"), "limit": None, "ok": None, "unmeasured": why}


def stat_checks(res: dict[str, Any], lim: StatLimits) -> list[dict[str, Any]]:
    """The checks on one subtype's stat comparison (:func:`af.report.compare.stat.compare`).

    A count both sides leave empty has no fraction to test, so it reads unmeasured rather than 0.
    """

    def measured(name: str, value: float, op: str, limit: float | None, why: str) -> dict[str, Any]:
        return _unmeasured(name, why) if math.isnan(value) else _check(name, value, op, limit)

    regions, sera = res["regions"], res["sera"]
    checks = [
        _check("same window", float(res["same_window"]), ">=", 1.0),  # a different window fails
        measured("antigens by lab and month, frac diff", res["by_lab_month"]["frac_diff"], "<=",
                 lim.lab_month_frac_diff_max, "no antigens on either side"),
        measured("antigens by month, frac diff", res["by_month"]["frac_diff"], "<=",
                 lim.month_frac_diff_max, "no antigens on either side"),
        measured("antigens window total, rel diff", res["total"]["rel_diff"], "<=",
                 lim.total_rel_diff_max, "no antigens in the reference"),
        (measured("antigens by region, frac diff", regions["diff"]["frac_diff"], "<=",
                  lim.region_frac_diff_max, "no antigens on either side")
         if regions["measured"] else _unmeasured("antigens by region, frac diff", regions["why"])),
        (measured("sera (legacy rule), frac diff", sera["diff"]["frac_diff"], "<=",
                  lim.legacy_sera_frac_diff_max, "no sera on either side")
         if sera["measured"] else _unmeasured("sera (legacy rule), frac diff", sera["why"])),
    ]  # fmt: skip
    return checks


def stat_status(checks: list[dict[str, Any]]) -> str:
    """As :func:`slot_status`, but never "ok" when nothing was shown to agree: a slot with no
    passing count check is "not gated" if some count was measured without a limit, and
    "unmeasured" if none could be measured at all."""
    status = slot_status(checks)
    counts = [c for c in checks if c["check"] != "same window"]
    if status == "FAIL" or any(c["ok"] in (True, "expected") for c in counts):
        return status
    if any(not c.get("unmeasured") for c in counts):
        return "not gated"
    return "unmeasured"


def compare_stat(
    new_doc: dict[str, Any], ref_doc: dict[str, Any], limits: Limits,
    legacy_doc: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:  # fmt: skip
    """One row per subtype, slot ``stat/<normalised subtype>``. ``legacy_doc`` is af's legacy
    serum count, for comparison only (:mod:`af.report.compare.legacy_sera`)."""
    region_map = limits.stat.regions or None
    legacy = stat_compare.read_side(legacy_doc) if legacy_doc is not None else None
    results = stat_compare.compare(
        stat_compare.read_side(ref_doc), stat_compare.read_side(new_doc), region_map, legacy
    )
    rows = []
    for subtype, res in results.items():
        slot = f"stat/{subtype}"
        checks = stat_checks(res, limits.stat)
        apply_expected(slot, checks, limits.expected)
        rows.append({"slot": slot, "status": stat_status(checks), "stat_checks": checks,
                     "detail": res})  # fmt: skip
    return rows


TREE_CHECKS = ("leaves jaccard", "order spearman", "clade ARI (tree)", "section min jaccard",
               "time series same", "sections resolved", "large split transfer min",
               "large split exact recovery (not gated)", "depth scale (not gated)",
               "depth p95 abs diff (not gated)",
               "depth p95 abs diff scaled (not gated)", *treepage.CHECKS)  # fmt: skip


def tree_checks(res: dict[str, Any], lim: TreeLimits) -> list[dict[str, Any]]:
    return [
        _check("leaves jaccard", res["jaccard"], ">=", lim.leaves_jaccard_min),
        _check("order spearman", res["order_spearman"], ">=", lim.order_spearman_min),
        _check("clade ARI (tree)", res["clade"]["adjusted_rand"], ">=", lim.clade_ari_min),
        _check(
            "section min jaccard", res["sections"]["min_jaccard"], ">=", lim.section_jaccard_min
        ),  # fmt: skip
        # A different time-series window is always a difference worth failing on.
        _check("time series same", float(res["time_series"]["same"]), ">=", 1.0),
        # A section whose bounds are not drawn leaves is a producer bug: always a failure.
        _check(
            "sections resolved",
            float(
                not (res["sections"]["unresolved"]["ref"] or res["sections"]["unresolved"]["new"])
            ),
            ">=",
            1.0,
        ),  # fmt: skip
        *_topology_checks(res.get("topology", {"tested": False, "why": "not compared"}), lim),
        *_depth_checks(res.get("depth", {"tested": False, "reason": "not compared"})),
        *_page_checks(res.get("page", {"tested": False, "why": "not compared"}), lim),
    ]


def _page_checks(page: dict[str, Any], lim: TreeLimits) -> list[dict[str, Any]]:
    """The page's shape against shipped's (:mod:`af.report.compare.treepage`).

    A limit that is set but could not be tested FAILS, naming why, as the topology gate does: a
    page whose figure cannot be read must not pass a shape check by default."""
    limits = {"tree right margin (pt)": ("right_margin_diff", lim.page_right_margin_diff_max),
              "tree fill x extent (frac)": ("x_extent_rel_diff", lim.page_x_extent_rel_diff_max),
              "tree depth p25 (frac)": ("tip_depth_p25_diff", lim.page_tip_depth_p25_diff_max),
              "tree top bare run (pt)": ("bare_top_run_excess",
                                         lim.page_bare_top_run_excess_max)}  # fmt: skip
    out = []
    for name, (key, limit) in limits.items():
        if page.get("tested"):
            out.append(_check(name, page[key], "<=", limit))
        else:
            out.append({"check": name, "value": float("nan"), "limit": limit,
                        "ok": None if limit is None else False,
                        "not_tested": page.get("why") or "page not compared"})  # fmt: skip
    return out


def _topology_checks(topo: dict[str, Any], lim: TreeLimits) -> list[dict[str, Any]]:
    """The topology gate, and exact recovery reported beside it.

    A limit that is set but could not be tested FAILS, naming why: a slot whose trees cannot be
    found must not pass a topology gate by default.
    """
    if not topo.get("tested"):
        why = topo.get("why") or "topology not compared"
        gate = {"check": "large split transfer min", "value": float("nan"),
                "limit": lim.large_split_transfer_min,
                "ok": None if lim.large_split_transfer_min is None else False,
                "not_tested": why}  # fmt: skip
        exact = {"check": "large split exact recovery (not gated)", "value": float("nan"),
                 "limit": None, "ok": None, "not_tested": why}  # fmt: skip
        return [gate, exact]
    return [
        _check(
            "large split transfer min",
            topo["large_split_transfer_min"],
            ">=",
            lim.large_split_transfer_min,
        ),  # fmt: skip
        _check("large split exact recovery (not gated)", topo["large_split_recovery"], ">=", None),
    ]


def tree_topology(
    ref_doc: dict[str, Any], new_doc: dict[str, Any], store: Store | None, mutations: int
) -> dict[str, Any]:
    """Topology of the two trees behind a pair of tree figures (:func:`trees.topology`).

    The reference I7 names its ae tree file and its sha256 (``reference_ae``); the af figure
    names its tree version (``store_refs``). A file that does not match its recorded hash is
    fatal. Anything else missing makes the result "not tested", with the reason.
    """
    prov = ref_doc.get("provenance", {})
    if not prov.get("tree") or not prov.get("tree_sha256"):
        return {"tested": False, "why": "reference figure records no tree file and sha256"}
    tjz = Path(prov["tree"])
    if not tjz.is_file():
        return {"tested": False, "why": f"reference tree file not found: {tjz}"}
    if (found := sha256_path(tjz)) != prov["tree_sha256"]:
        raise ValueError(f"{tjz}: sha256 {found} is not the recorded {prov['tree_sha256']}")
    drawn_on = new_doc.get("provenance", {}).get("inputs", {}).get("ae_weekly_tree")
    if drawn_on is not None:
        return _drawn_on_ae(tjz, prov["tree_sha256"], str(drawn_on), new_doc, store, mutations)
    store_refs = new_doc.get("provenance", {}).get("store_refs", [])
    refs = [r for r in store_refs if r.get("kind") == "trees"]
    if len(refs) != 1:
        return {"tested": False, "why": f"af figure names {len(refs)} tree versions, not 1"}
    if store is None:
        return {"tested": False, "why": "no --store: cannot read the af tree version"}
    tree_ref = StoreRef.from_json(refs[0])
    try:
        new_tree, new_unit = trees.read_af_tree(store.version_dir(tree_ref))
        ref_tree = trees.read_ae_tjz(tjz)
        ref_unit = trees.mutation_unit(ref_tree)
    except ValueError as error:  # lengths that are not mutation counts: say so, do not guess
        return {"tested": False, "why": str(error)}
    ref_keyed, ref_keys = trees.rekey(ref_tree, _reference_keys(ref_tree))
    new_keys_map, new_source = _af_keys(store, tree_ref, new_tree)
    new_keyed, new_keys = trees.rekey(new_tree, new_keys_map)
    result = trees.topology(ref_keyed, new_keyed, ref_unit["unit"], new_unit, mutations)
    result.update(tested=True, reference_tree=str(tjz), new_tree=str(tree_ref),
                  keys={"ref": ref_keys, "new": {**new_keys, **new_source}},
                  ref_unit=ref_unit)  # fmt: skip
    return result


def _drawn_on_ae(
    tjz: Path, ref_sha: str, drawn_on: str, new_doc: dict[str, Any], store: Store | None,
    mutations: int,
) -> dict[str, Any]:  # fmt: skip
    """Topology of a figure drawn on an AD/ae tree file (af.tree.draw.ae_weekly) against the
    reference.

    Its store_refs name the af tree that gave its records and clades, NOT the topology drawn, so
    comparing that tree would report af's own topology as the figure's (and a difference that is
    not on the page). The drawn topology is the AD/ae file named in ``inputs.ae_weekly_tree``,
    with only the sequences the figure draws: rebuilt here from the reference file read by this
    harness and the figure's own drawn leaves keyed by sequence, not by the drawing code. A file
    other than the reference's is not on this machine by name: "not tested", with the reason.
    """
    if drawn_on != f"sha256:{ref_sha}":
        return {"tested": False, "why": f"figure drawn on AD/ae tree {drawn_on}, the reference's "
                f"is sha256:{ref_sha}; the drawn file is not named"}  # fmt: skip
    if store is None:
        return {"tested": False, "why": "no --store: cannot key the figure's leaves by sequence"}
    drawn, source = ae_hash.figure_hashes(store, new_doc)
    if not drawn:
        return {"tested": False, "why": "the figure's drawn leaves have no sequence hash"}
    ref_tree = trees.read_ae_tjz(tjz)
    ref_unit = trees.mutation_unit(ref_tree)
    ref_map = _reference_keys(ref_tree)
    shown = set(drawn.values())
    ref_keyed, ref_keys = trees.rekey(ref_tree, ref_map)
    new_keyed, new_keys = trees.rekey(ref_tree, {n: h for n, h in ref_map.items() if h in shown})
    result = trees.topology(ref_keyed, new_keyed, ref_unit["unit"], ref_unit["unit"], mutations)
    result.update(tested=True, reference_tree=str(tjz), new_tree=f"AD/ae {drawn_on} as drawn",
                  keys={"ref": ref_keys, "new": {**new_keys, **source}},
                  ref_unit=ref_unit)  # fmt: skip
    return result


def _reference_keys(tree: trees.Tree) -> dict[str, str]:
    """ae leaf name -> the sequence hash it ends in."""
    return {n: h for n in tree.leaf_name.values() if (h := ae_hash.reference_hash(n))}


def _af_keys(
    store: Store, tree_ref: StoreRef, tree: trees.Tree
) -> tuple[dict[str, str], dict[str, Any]]:
    """af leaf id -> ae sequence hash, from the one sequences version the tree was built from.

    A tree imported from ae has synthetic leaf ids; its nodes.parquet keeps each leaf's ae name,
    which ends in the hash already.
    """
    names = list(tree.leaf_name.values())
    if not any(ae_hash.leaf_key(n) for n in names):
        import pyarrow.parquet as pq

        nodes = pq.read_table(
            store.version_dir(tree_ref) / "nodes.parquet", columns=["leaf_id", "name", "is_leaf"]
        ).to_pydict()
        by_id = {
            leaf: h
            for leaf, name, is_leaf in zip(nodes["leaf_id"], nodes["name"], nodes["is_leaf"],
                                           strict=True)
            if is_leaf and leaf and name and (h := ae_hash.reference_hash(name))
        }  # fmt: skip
        return by_id, {"keyed_by": "ae leaf name (nodes.parquet)"}
    sequences = ae_hash.nearest_sequences(store, tree_ref)
    hashes, without = ae_hash.leaf_hashes(store, sequences, names)
    return hashes, {"keyed_by": f"sequence {sequences}", "without_sequence": without}


def _depth_checks(depth: dict[str, Any]) -> list[dict[str, Any]]:
    """Leaf depth: reported only. A limit comes later, calibrated, and is Sarah's to set."""
    names = {"depth scale (not gated)": "scale", "depth p95 abs diff (not gated)": "raw_p95",
             "depth p95 abs diff scaled (not gated)": "fitted_p95"}  # fmt: skip
    out = []
    for name, key in names.items():
        check = _check(name, depth.get(key, float("nan")), "<=", None)
        if not depth.get("tested"):
            check["not_tested"] = depth.get("reason", "no depth")
        out.append(check)
    return out


def depth_scale_text(scale: float) -> str:
    """The depth scale with its direction spelled out, because a bare ratio was read backwards.

    ``scale`` is reference / new (compare_depths fits the factor that maps the new depths onto the
    reference's). Feb's B/Vic scale of 0.449 was taken to mean af's depths were half the shipped
    tree's; they are 2.2x it. The direction is therefore stated in words wherever the number is
    printed, and never left to the reader (05 and 00-v26, 30 Nov 2026)."""
    if math.isnan(scale) or scale <= 0:
        return f"depth scale {scale:.4f} (reference / new)"
    side = "deeper" if scale < 1 else "shallower"
    return (f"depth scale {scale:.4f} = reference / new, so af's depths are {1 / scale:.4g}x the "
            f"reference's: af is {side}")  # fmt: skip


def _depth_notes(slot: str, dep: dict[str, Any]) -> list[str]:
    """What a reader needs beside the depth columns: the scale's direction, units, how many leaves
    moved, and which."""
    out = []
    if dep.get("tested"):
        out.append(f"- {slot}: {depth_scale_text(dep['scale'])}")
    unit = dep.get("unit", {})
    ru, nu = unit.get("ref"), unit.get("new")
    if ru and nu and ru != nu:
        out.append(f"- {slot}: depth units differ (ref {ru}, new {nu}): the depth scale converts "
                   "between them; only the scaled difference compares shape")  # fmt: skip
    elif bool(ru) != bool(nu):
        side, u = ("ref", ru) if ru else ("new", nu)
        out.append(f"- {slot}: depth unit recorded only in {side} ({u}); the other side does not "
                   "say, so the depth scale is the only check that the units agree")  # fmt: skip
    if "n_differ" in dep:
        out.append(f"- {slot}: depth differs on {dep['n_differ']} of {dep['n_leaves']} leaves")
    if dep["movers"]:
        out.append(f"- {slot}: largest depth changes after scaling new by {dep['scale']:.4f}: "
                   + ", ".join(f"{m['name']} {m['ref']:.4g} -> {m['new']:.4g}"
                               for m in dep["movers"]))  # fmt: skip
    return out


def _cell(check: dict[str, Any]) -> str:
    if check.get("unmeasured"):
        return "UNMEASURED"
    if check.get("not_tested"):
        return "n/t"
    if check.get("no_bulk"):
        return "no bulk"
    mark = {False: " ✗", "expected": " (expected)", "stale": " STALE"}.get(check["ok"], "")
    return f"{check['value']:.3f}{mark}"


@dataclass(frozen=True)
class Sides:
    """What the two sides of a comparison are, in words a reader deciding something can't misread.

    "ref" and "new" alone are ambiguous where two builds of one round exist (e.g. the round as
    shipped by another toolchain, and af's rebuild of it), so every report names both.
    """

    ref: str = "the reference figures"
    new: str = "af's figures"


def markdown(
    manifest: dict[str, Any], rows: list[dict[str, Any]], limits_name: str, how: str,
    adoption: Adoption, sides: Sides | None = None, labs: Mapping[str, Lab] | None = None,
) -> str:  # fmt: skip
    """COMPARISON.md. ``labs`` (code -> :class:`af.tables.labs.Lab`) prints the one-sided sera's
    serum ids as maps print them (Q123); the CLI always passes it, matching never uses it."""
    status = (
        f"**Limits {adoption.status.upper()}**: adopted by {adoption.adopted_by} on "
        f"{adoption.adopted.isoformat()}"
        + (f"; review: {adoption.review}" if adoption.review else "")
    )
    changes = [f"- amended {a.date.isoformat()} by {a.by}: {a.change}" for a in adoption.amendments]
    lines = [
        f"# Same-science comparison: {manifest['report']}", "",
        f"- **ref** = {(sides or Sides()).ref}",
        f"- **new** = {(sides or Sides()).new}", "",
        f"Report built {manifest['built']}; limits `{limits_name}`; points matched by {how}.", "",
        status, *changes, "",
        "| Slot | Status | antigens only ref / only new | sera only ref / only new | "
        "antigens in frame only ref / only new | "
        + " | ".join(MAP_CHECKS) + " |",
        "|---|---|---|---|---|" + "---|" * len(MAP_CHECKS),
    ]  # fmt: skip
    notes: list[str] = []
    one_sided: list[str] = []
    flagged: list[str] = []
    tree_rows = [row for row in rows if "tree_checks" in row]
    geo_rows = [row for row in rows if "geo_checks" in row]
    stat_rows = [row for row in rows if "stat_checks" in row]
    table_rows = [row for row in rows if row["slot"].startswith("table/")]
    for row in rows:
        if "tree_checks" in row or "geo_checks" in row or "stat_checks" in row:
            continue
        if "page_checks" in row:
            continue
        if row["slot"].startswith("table/"):
            continue
        if "checks" in row:
            a, s = row["detail"]["antigens"], row["detail"]["sera"]
            counts = (
                f"{a['only_ref']} / {a['only_new']} | {s['only_ref']} / {s['only_new']} | "
                f"{len(a['in_frame_only_ref_keys'])} / {len(a['in_frame_only_new_keys'])}"
            )
            made = tuple(c["check"] for c in row["checks"])
            if made != MAP_CHECKS:
                raise ValueError(
                    f"{row['slot']}: map checks {made} are not MAP_CHECKS {MAP_CHECKS}: "
                    "the table's cells would sit under the wrong headings"
                )
            lines.append(f"| {row['slot']} | {row['status']} | {counts} | "
                         + " | ".join(_cell(c) for c in row["checks"]) + " |")  # fmt: skip
            one_sided += _one_sided(row["slot"], a, s, labs)
            notes += [f"- {row['slot']} / {c['check']}: {c['expected']}"
                      for c in row["checks"] if "expected" in c]  # fmt: skip
            notes += [f"- {row['slot']}: {n['note']}" for n in row.get("excused", [])]
            flagged += [f"- {row['slot']}: {flag}" for flag in row.get("flags", [])]
            notes += [f"- {row['slot']}: {w}" for w in row.get("warnings", [])]
            if orientation := maps.orientation_text(row["detail"].get("procrustes", {})):
                notes.append(f"- {row['slot']}: {orientation}")
            # the slot's own check, so the note cannot disagree with the table
            max_check = next((c for c in row["checks"] if c["check"] == "max displacement"), None)
            if worst := maps.max_point_text(row["detail"].get("procrustes", {}), max_check):
                notes.append(f"- {row['slot']}: {worst}")
            if stress := maps.stress_text(row["detail"].get("stress", {})):
                notes.append(f"- {row['slot']}: {stress}")
            if bases := maps.column_base_text(row["detail"].get("column_bases", {})):
                notes.append(f"- {row['slot']}: {bases}")
        else:
            lines.append(f"| {row['slot']} | {row['status']} | | | |" + " |" * len(MAP_CHECKS))
    if tree_rows:
        header = "| Tree slot | Status | leaves only ref / only new | " + " | ".join(TREE_CHECKS)
        lines += ["", header + " |", "|---|---|---|" + "---|" * len(TREE_CHECKS)]
        for row in tree_rows:
            d = row["detail"]
            lines.append(f"| {row['slot']} | {row['status']} | {len(d['only_ref_keys'])} / "
                         f"{len(d['only_new_keys'])} | "
                         + " | ".join(_cell(c) for c in row["tree_checks"]) + " |")  # fmt: skip
            notes += [f"- {row['slot']} / {c['check']}: {c['expected']}"
                      for c in row["tree_checks"] if "expected" in c]  # fmt: skip
            m = d.get("matching", {})
            if m.get("how") == "sequence, then name":
                q = m["sequences"]
                notes.append(
                    f"- {row['slot']}: leaves paired by ae sequence hash {m['by_sequence']} "
                    f"({m['by_sequence_named']} of them by isolate name within a sequence), by "
                    f"isolate name {m['by_name']}; af leaves with no sequence "
                    f"{m['new_without_sequence']} ({m.get('sequences_version')}). Distinct "
                    f"sequences drawn: ref {q['ref']}, af {q['new']}, both {q['common']} "
                    f"(jaccard {q['jaccard']:.3f})"
                )
            sec = d["sections"]
            for side in ("ref", "new"):
                if sec["unresolved"][side]:
                    notes.append(f"- {row['slot']}: {side} sections whose bounds are not drawn "
                                 f"leaves: {sec['unresolved'][side]}")  # fmt: skip
            dep = d.get("depth", {})
            if dep.get("tested"):
                notes += _depth_notes(row["slot"], dep)
            if sec["only_ref"] or sec["only_new"]:
                notes.append(f"- {row['slot']}: sections only in ref {sec['only_ref']}, "
                             f"only in new {sec['only_new']}")  # fmt: skip
    if geo_rows:
        lines += ["", "| Geo slot | Status | dots ref / new | " + " | ".join(GEO_CHECKS) + " |",
                  "|---|---|---|" + "---|" * len(GEO_CHECKS)]  # fmt: skip
        for row in geo_rows:
            m = row["detail"]["month"] or {"location": {"ref": 0, "new": 0}}
            lines.append(f"| {row['slot']} | {row['status']} | {m['location']['ref']} / "
                         f"{m['location']['new']} | "
                         + " | ".join(_cell(c) for c in row["geo_checks"]) + " |")  # fmt: skip
            notes += [f"- {row['slot']} / {c['check']}: {c['expected']}"
                      for c in row["geo_checks"] if "expected" in c]  # fmt: skip
    if stat_rows:
        lines += ["", *_stat_lines(stat_rows)]
    page_rows = [row for row in rows if "page_checks" in row]
    if page_rows:
        page_lines, page_notes = _page_lines(page_rows)
        lines += ["", *page_lines]
        notes += page_notes
    if table_rows:
        lines += ["", *table_lines(table_rows)]
        notes += [f"- {row['slot']} / {c['check']}: {c['expected']}"
                  for row in table_rows for c in row.get("table_checks", [])
                  if "expected" in c]  # fmt: skip
        notes += [f"- {row['slot']} / {c['check']}: {c['expected']}"
                  for row in stat_rows for c in row["stat_checks"] if "expected" in c]  # fmt: skip
    if notes:
        lines += ["", "Named differences:", *notes]
    untested = [
        r["slot"] for r in rows if r.get("detail", {}).get("procrustes", {}).get("identical_layout")
    ]
    if untested:
        note = (
            f"**Displacement not tested (n/t) on {len(untested)} map figure(s):** af's layout is "
            "the reference's own, the same up to rotation and translation, so p95, fraction "
            "moved and clade centroids would compare a map with itself. Points shown, clades, "
            "greying and orientation are still tested."
        )
        lines += ["", note]
    if flagged:
        lines += ["", "Flagged by the map step for review (the figure carries these):", *flagged]
    if one_sided:
        lines += ["", "Points on one side only (after excused points):", *one_sided]
    return "\n".join(lines) + "\n"


PAGE_DETAIL = {
    pagetext.PROSE_REF: "prose_only_reference", pagetext.PROSE_NEW: "prose_only_new",
    pagetext.COUNTS_REF: "counts_only_reference", pagetext.COUNTS_NEW: "counts_only_new",
    pagetext.LABELS_REF: "labels_only_reference", pagetext.LABELS_NEW: "labels_only_new",
}  # fmt: skip


def _page_lines(rows: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """The printed pages' table, and a note naming what differs on every failing check."""
    names = (*pagetext.PAGE_CHECKS[:-1], *pagedraw.DRAW_CHECKS, pagetext.PIXELS)
    lines = [
        "Printed pages, as text (af.report.compare.pagetext) and as drawing "
        "(af.report.compare.pagedraw: shapes per fill colour, per stroke width): any difference "
        "fails; a page whose text cannot be read is a STOP. The drawn extent and pixel "
        "differences (separate blobs, and the box holding them) are reported, not gated. Labels "
        "drawn as outlines are counted as labels, not shapes, and gated only where both sides "
        "draw them so.", "",
        "| Page | ref / new | Heading | Status | " + " | ".join(names) + " |",
        "|---|---|---|---|" + "---|" * len(names),
    ]  # fmt: skip
    notes: list[str] = []
    for row in rows:
        by = {c["check"]: c for c in row["page_checks"]}
        cells = " | ".join(_cell(by[n]) if n in by else "" for n in names)
        heading = str(row["heading"]).replace("|", "/")[:60]
        lines.append(f"| {row['slot']} | {row['reference_page']} / {row['new_page']} | "
                     f"{heading} | {row['status']} | {cells} |")  # fmt: skip
        box = (row.get("pixels") or {}).get("box_px")
        if box:
            notes.append(f"- {row['slot']}: pixels differ in {row['pixels']['blobs']:,} blob(s), "
                         f"all within x {box[0]} to {box[2]}, y {box[1]} to {box[3]} px "
                         f"at {row['pixels']['dpi']} dpi")  # fmt: skip
        detail = row.get("detail", {})
        for c in row["page_checks"]:
            if "stop" in c:
                notes.append(f"- {row['slot']}: STOP, text not read: {c['stop']}")
            if "expected" in c:
                notes.append(f"- {row['slot']} / {c['check']}: {c['expected']}")
            if "declared" in c and c.get("items"):
                notes.append(f"- {row['slot']} / {c['check']}: {c['items']}, {c['declared']}")
            if c["ok"] is not False and c["ok"] != "expected":
                continue
            if c["check"] in PAGE_DETAIL:
                notes.append(f"- {row['slot']} / {c['check']}: {detail[PAGE_DETAIL[c['check']]]}")
            elif c["check"] in pagedraw.DRAW_CHECKS and c.get("items"):
                shown = [_both_counts(i, c.get("counts", {})) for i in c["items"]]
                shown = shown[: pagetext.EXAMPLES]
                more = len(c["items"]) - len(shown)
                notes.append(f"- {row['slot']} / {c['check']}: {shown}"
                             + (f" and {more} more" if more else ""))  # fmt: skip
            elif c["check"] == pagetext.ORDER:
                order = f"reference {detail['order_reference']}; new {detail['order_new']}"
                notes.append(f"- {row['slot']} / {c['check']}: {order}")
    return lines, notes


def _both_counts(item: str, counts: dict[str, dict[str, int]]) -> str:
    """``"#cccccc x138"`` as ``"#cccccc x138 (reference 18,631, new 18,493)"``: the excess
    with both pages' whole counts beside it, when the check carries them."""
    both = counts.get(item.rsplit(" x", 1)[0])
    return f"{item} (reference {both['reference']:,}, new {both['new']:,})" if both else item


def _stat_lines(rows: list[dict[str, Any]]) -> list[str]:
    """The stat table and what each row could not measure.

    Units are printed with every count: reference antigens are legacy database records,
    af's are preparations, and the two are never subtracted except as the gated fraction.
    """
    lines = [
        "Stat counts. Antigens: reference = legacy database antigen records, af = "
        "preparations; counts are of antigens, cells are (lab, month) pairs.", "",
        "| Stat slot | Status | antigens ref / new (window months) | cells differ / cells "
        "(lab x month) | " + " | ".join(STAT_CHECKS) + " |",
        "|---|---|---|---|" + "---|" * len(STAT_CHECKS),
    ]  # fmt: skip
    details: list[str] = []
    for row in rows:
        d = row["detail"]
        lm = d["by_lab_month"]
        lines.append(f"| {row['slot']} | {row['status']} | {d['total']['ref']} / "
                     f"{d['total']['new']} | {lm['cells_differ']} / {lm['cells']} | "
                     + " | ".join(_cell(c) for c in row["stat_checks"]) + " |")  # fmt: skip
        slot = row["slot"]
        if lm["largest"]:
            details.append(f"- {slot}: largest (lab, month) differences, ref -> new: "
                           + "; ".join(lm["largest"]))  # fmt: skip
        if d["labs_only_ref"] or d["labs_only_new"]:
            details.append(f"- {slot}: labs only in ref {d['labs_only_ref']}, "
                           f"only in new {d['labs_only_new']}")  # fmt: skip
        if d["year_only_ref"]:
            details.append(
                f"- {slot}: {d['year_only_ref']} reference antigens dated by year "
                "only (YYYY99): UNMEASURED, af counts such antigens as undated"
            )
        for c in row["stat_checks"]:
            if c.get("unmeasured"):
                details.append(f"- {slot} / {c['check']}: UNMEASURED, {c['unmeasured']}")
        s = d["sera"]
        if "legacy" in s:
            details.append(
                f"- {slot}: sera, shipped {s['ref']} against af's LEGACY count {s['legacy']} "
                "(the shipped rule applied to af's store, made only to be comparable; not af's "
                "own measure)"
            )
        details.append(f"- {slot}: af's own sera (not compared, defined differently): "
                       f"{s['af_own']}")  # fmt: skip
    if rows and rows[0]["detail"]["undated_new_whole_store"]:
        details.append(f"- af antigens with no collection date (whole store, not per subtype): "
                       f"{rows[0]['detail']['undated_new_whole_store']}")  # fmt: skip
    if not rows[0]["detail"]["same_window"]:
        w = rows[0]["detail"]["window"]
        details.insert(0, f"- **different windows**: ref {w['ref']}, new {w['new']}")
    return [*lines, "", *details]


def shown_serum(label: str, lab: Lab | None) -> str:
    """A listed serum (``<name>|<serum id>``) with its id as maps print it (Q123, Sarah 8 Oct:
    af.map.vaccines.display_serum_id). Only the listing changes: keys, matching and excusals keep
    the stored id. A serum listed with a passage class instead of an id is printed unchanged."""
    from af.map.vaccines import display_serum_id

    if lab is None:
        return label
    name, sep, serum_id = label.rpartition("|")
    return f"{name}{sep}{display_serum_id(serum_id, lab)}" if sep else label


def _one_sided(
    slot: str, antigens: dict[str, Any], sera: dict[str, Any],
    labs: Mapping[str, Lab] | None = None,
) -> list[str]:  # fmt: skip
    """List one-sided points for a person to read; long lists are cut, with the count kept."""
    out = []
    code = (sera.get("serum_id_lab_dropped") or {}).get("lab")
    printed_as = None
    if labs is not None and code:
        if code not in labs:
            raise ValueError(f"{slot}: lab {code} is not in the labs table (--labs)")
        printed_as = labs[code]
    for group, g in (("antigens", antigens), ("sera", sera)):
        for side in ("ref", "new"):
            kinds = [
                (f"only_{side}_keys", f"only in {side}"),
                (f"in_frame_only_{side}_keys", f"inside the frame only in {side}"),
            ]
            if group == "antigens":
                kinds.append((f"vaccine_only_{side}_keys", f"marked as a vaccine only in {side}"))
                kinds.append((f"colour_only_{side}_keys", f"in a clade colour only in {side}"))
            for field_name, what in kinds:
                keys = g.get(field_name, [])
                if group == "sera":
                    keys = [shown_serum(k, printed_as) for k in keys]
                if keys:
                    listed = ", ".join(keys[:ONE_SIDED_LISTED])
                    more = (
                        f" … and {len(keys) - ONE_SIDED_LISTED} more"
                        if len(keys) > ONE_SIDED_LISTED
                        else ""
                    )
                    out.append(f"- {slot} {group} {what} ({len(keys)}): {listed}{more}")
        lab = g.get("serum_id_lab_dropped")
        if lab and (lab["new"] or lab["ref"]):
            out.append(f"- {slot} sera: serum ids compared without a leading '{lab['lab']}' "
                       f"(dropped from {lab['new']} af and {lab['ref']} reference ids), so a "
                       "matched pair need not have identical ids")  # fmt: skip
        if group == "sera" and (rules := maps.serum_rules_text(g)):
            out.append(f"- {slot} sera: serum ids matched {rules} (Sarah, 6 Oct)")
        shared = g.get("identity_fallback", {}).get("shared_identity", 0)
        if shared:
            out.append(f"- {slot} {group}: {shared} point(s) share an identity (isolate/year, "
                       "passage, date or serum id) with another point, so they were matched by "
                       "name instead")  # fmt: skip
    return out


def add_side_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--ref-label",
        help="what the reference side is (e.g. the round as shipped by another toolchain); "
        "default: the reference directory",
    )
    parser.add_argument(
        "--new-label",
        help="what the compared side is; default: af's report id and the af commit that built it",
    )


def sides_from(args: argparse.Namespace, manifest: dict[str, Any]) -> Sides:
    commit = str(manifest.get("af", {}).get("commit") or "unknown")[:12]
    return Sides(
        ref=args.ref_label or f"the reference I7s in {args.reference}",
        new=args.new_label or f"af's report {manifest.get('report')} (af {commit})",
    )


def report_pdfs(record: Path, manifest: dict[str, Any], reference_pdf: Path) -> tuple[Path, Path]:
    """af's report PDF (beside its build record, as built: its hash is checked) and the
    reference's."""
    output = manifest.get("output") or {}
    if "pdf" not in output or "sha256" not in output:
        raise ValueError(f"{record}: the build record names no output PDF")
    new = record.parent / output["pdf"]
    for pdf in (new, reference_pdf):
        if not pdf.is_file() or pdf.stat().st_size == 0:
            raise ValueError(f"report PDF missing or empty: {pdf}")
    if sha256_path(new) != output["sha256"]:
        raise ValueError(f"{new}: not the PDF this build record made (sha256 differs)")
    return new, reference_pdf


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare a built report with a reference.")
    parser.add_argument("record", type=Path, help="the build record, <report id>.build.json")
    parser.add_argument("reference", type=Path)
    parser.add_argument("--limits", type=Path, required=True)
    parser.add_argument(
        "--match", choices=maps.MATCH_MODES, default="identity",
        help="identity (default): isolate/year + passage class + date, or + serum id, falling "
        "back to loose (name spelling-normalised + passage class); see maps.identity_key",
    )  # fmt: skip
    parser.add_argument("--out", type=Path, required=True)
    add_side_arguments(parser)
    parser.add_argument(
        "--clades", type=Path,
        help="clades config (TOML): map tree clade labels to canonical names before comparing",
    )  # fmt: skip
    parser.add_argument(
        "--labs", type=Path, required=True,
        help="the labs table (acmacs-f-data rules/tables/labs.tsv): how each lab's serum ids "
        "are printed in the one-sided lists (Q123); matching uses the stored ids",
    )  # fmt: skip
    parser.add_argument(
        "--store", type=Path,
        help="the af store: needed when a tree figure's leaves are EPI_ISL keyed, to match them "
        "to the reference by sequence",
    )  # fmt: skip
    parser.add_argument(
        "--tables", action="store_true",
        help="also compare each map's titre table with the shipped chart's (needs --store)",
    )  # fmt: skip
    parser.add_argument(
        "--reference-pdf", type=Path,
        help="the reference report's PDF (the shipped report): adds the printed-page text checks "
        "against af's report PDF, the one the build record names",
    )  # fmt: skip
    parser.add_argument(
        "--reference-figures", type=Path,
        help="a TOML with [reference.figures] root and name: where the reference's own figure of "
        "each map is, so the arrows document pairs it with af's (Q611); a slot whose figure is "
        "not found is named on the document's first page",
    )  # fmt: skip
    parser.add_argument("--stat", type=Path, help="af's stat.json (with --stat-reference)")
    parser.add_argument(
        "--stat-legacy-sera", type=Path,
        help="af's legacy serum count (python -m af.report.compare.legacy_sera), for comparing "
        "the shipped sera; without it they read unmeasured",
    )  # fmt: skip
    parser.add_argument(
        "--stat-reference", type=Path,
        help="the round's stat reference (python -m af.report.compare.reference_stat)",
    )  # fmt: skip
    args = parser.parse_args(argv)
    if (args.stat is None) != (args.stat_reference is None):
        parser.error("--stat and --stat-reference go together")
    if args.tables and args.store is None:
        parser.error("--tables needs --store")
    if args.stat_legacy_sera is not None and args.stat is None:
        parser.error("--stat-legacy-sera needs --stat and --stat-reference")
    legacy = json.loads(args.stat_legacy_sera.read_text()) if args.stat_legacy_sera else None
    stat = (
        (json.loads(args.stat.read_text()), json.loads(args.stat_reference.read_text()), legacy)
        if args.stat is not None else None
    )  # fmt: skip
    figures = (
        sidebyside.load_reference_figures(args.reference_figures)
        if args.reference_figures else None
    )  # fmt: skip
    limits = load_limits(args.limits)
    clades = load_clades(args.clades) if args.clades else None
    manifest = json.loads(args.record.read_text())
    store = Store.open(args.store) if args.store else None
    pdfs = report_pdfs(args.record, manifest, args.reference_pdf) if args.reference_pdf else None
    rows, failed = compare_report(
        manifest, args.reference, limits, args.match, clades, store, stat, args.tables, pdfs
    )
    cache: dict[Path, dict[str, Any]] = {}
    for row in rows:
        if "stat_checks" in row:
            row["compared"] = {"new": stamp(args.stat, cache),
                               "reference": stamp(args.stat_reference, cache),
                               "legacy_sera": stamp(args.stat_legacy_sera, cache)}  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "COMPARISON.json").write_text(json.dumps(rows, indent=1))
    # What these numbers came from (reference, build, limits, comparing af), beside the unchanged
    # COMPARISON.json, so several rounds can be set side by side without misattribution
    # (FIDELITY-PLAN §6.1 item 7).
    provenance.write_provenance(args.out, provenance.provenance(
        args.out / "COMPARISON.json", args.record, manifest, args.reference, args.limits,
        limits.adoption.status, args.match, running_af(),
    ))  # fmt: skip
    sides = sides_from(args, manifest)
    labs = {lab.code: lab for lab in read_labs(args.labs)}
    report_md = markdown(manifest, rows, args.limits.name, args.match, limits.adoption, sides, labs)
    (args.out / "COMPARISON.md").write_text(report_md)
    # The same comparison drawn: every map with a reference, with its Procrustes arrows (Sarah,
    # 30 Oct 2026), beside COMPARISON.md.
    # With --reference-figures, the reference's own figure of each map beside af's (Q611).
    pairs, without_figure = sidebyside.reference_pairs(manifest, args.reference, figures)
    if pairs:
        name = f"{manifest.get('report')}-{sidebyside.PROCRUSTES}-vs-reference.pdf"
        sides_text = (sides.new, sides.ref)
        maps_rows = sidebyside.write_procrustes(
            pairs, sides_text, [], args.out / name, how=args.match, without_figure=without_figure
        )
        (args.out / name).with_suffix(".json").write_text(json.dumps({
            "pdf": name, "sides": {"new": sides.new, "reference": sides.ref},
            "reference_figures": None if args.reference_figures is None else {
                "config": str(args.reference_figures),
                "sha256": sha256_path(args.reference_figures),
                "root": str(figures.root) if figures else None,
                "name": figures.name if figures else None,
            },
            "pairs_of_figures": sum(p.ref_pdf is not None for p in pairs),
            "map_slots": len(pairs), "without_figure": without_figure, "maps": maps_rows,
        }, indent=1, default=str))  # fmt: skip
        for line in without_figure:
            print(f"no reference figure: {line}", file=sys.stderr)
    missing = sum(r["status"] == "no reference" for r in rows)
    stops = sum(r["status"] == pagetext.STOP for r in rows)
    print(
        f"{len(rows)} figures, {failed} failing, {missing} without reference "
        f"(limits {limits.adoption.status})"
        + (f"; {stops} page(s) STOP: text not read" if stops else ""),
        file=sys.stderr,
    )
    return 1 if failed else 0


def cli(argv: list[str] | None = None) -> int:
    """:func:`main` with its exit status kept to the three the module names: an exception is 2,
    never Python's 1, which would read as "differences found"."""
    try:
        return main(argv)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        print("ERROR: the comparison did not finish (exit 2)", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(cli())
