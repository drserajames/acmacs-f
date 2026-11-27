"""Same-science comparison of the stat counts: af's ``stat.json`` against the shipped round's.

The reference side is the shipped ``stat/stat.json.xz``, written by the legacy ``hidb5-stat``
and converted by :mod:`af.report.compare.reference_stat`. Its measures are ``antigens``,
``sera`` and ``sera_unique``, keyed by subtype, lab, period and a location-database
continent. af's side is :mod:`af.stat`. Its measures are ``antigens``, ``sera_new`` and
``sera_used``, keyed by subtype, lab, month and a GISAID region.

What is compared, and what can only be reported:

- **Antigens per subtype x lab x month, region-free.** This is the gated count. The units
  are close but not equal. The legacy tool counts database antigen records and credits each
  to the database's first lab. af counts preparations and credits each to the lab of the
  earliest table (Sarah, 25 Sep 2026; :mod:`af.stat.counts`).
- **Antigens per subtype x month, all labs.** If this agrees while the per-lab count does
  not, the difference is in lab attribution, not in which antigens are counted.
- **The window total.** Both sides add their *month* cells. The legacy year and "all" cells
  also hold antigens dated by year only (period ``YYYY99``), which af counts as undated, so
  reading those cells would compare different units. Year-only antigens are shown beside,
  unmeasured.
- **Antigens by region.** Compared only through a declared map from each af region to the
  legacy continents it covers. A matching name is not a matching partition: one side may put
  a country in a region the other side splits off. Without a declared map, region cells are
  **unmeasured**.
- **Sera.** af's own measures (``sera_new``, ``sera_used``) are defined differently from the
  shipped ones and are never compared with them; they are shown beside. The shipped sera are
  compared with a **legacy count** made by the shipped rule from af's store
  (:mod:`af.report.compare.legacy_sera`, Sarah, Q388 (b)), which exists only for this
  comparison and is not af's measure. Without that document, sera are **unmeasured**. When
  both sides count no sera, the counts are reported (0 and 0, with why), never as a pass.

Names are compared after one normalisation: upper case, keeping only letters, digits and
brackets. So ``B/VICTORIA`` meets ``BVICTORIA`` and ``Crick`` meets ``CRICK``, and no
subtype or lab list is written into the code (design rule 10).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from af.geo.records import Month

ALL = "ALL"
YEAR_ONLY = 99  # the legacy tool's month for an antigen dated by year only
NO_LEGACY_SERA = (
    "no legacy serum count given (python -m af.report.compare.legacy_sera); af's own "
    "sera_new and sera_used are defined differently and are not compared with the shipped sera"
)
NO_REGION_MAP = "no declared map from af regions to the reference's continents"

AF_FORMAT = "af-stat-1"
REFERENCE_FORMAT = "af-stat-reference-1"
LEGACY_FORMAT = "af-legacy-sera-1"  # af.report.compare.legacy_sera: for comparison only


class StatCompareError(ValueError):
    """A stat document that cannot be read as either side of the comparison."""


def norm(name: str) -> str:
    """The comparison key of a subtype, lab or region name."""
    return re.sub(r"[^A-Z0-9()]", "", name.upper())


@dataclass(frozen=True)
class Period:
    """A parsed period: a month, a year, a year-only month (``YYYY99``), or the whole window."""

    year: int | None = None
    month: int | None = None  # None for a year; YEAR_ONLY for the legacy year-only cell

    @property
    def is_month(self) -> bool:
        return self.month is not None and self.month != YEAR_ONLY

    @property
    def is_year_only(self) -> bool:
        return self.month == YEAR_ONLY


def parse_period(text: str) -> Period:
    """``YYYY-MM`` (af), ``YYYYMM`` or ``YYYY99`` (legacy), ``YYYY``, or ``all``."""
    if text.lower() == "all":
        return Period()
    if m := re.fullmatch(r"(\d{4})-?(\d{2})", text):
        year, month = int(m[1]), int(m[2])
        if not (1 <= month <= 12 or month == YEAR_ONLY):
            raise StatCompareError(f"period {text!r}: month {month}")
        return Period(year, month)
    if re.fullmatch(r"\d{4}", text):
        return Period(int(text))
    raise StatCompareError(f"period {text!r} is not YYYY-MM, YYYYMM, YYYY or all")


@dataclass
class Side:
    """One side's counts, by normalised name. Only what the comparison reads is kept."""

    window: tuple[Month, Month]
    # (subtype, lab, month) -> antigens, region "all"; lab ALL included
    antigens: Counter[tuple[str, str, Month]] = field(default_factory=Counter)
    # (subtype, region, month) -> antigens, lab "all"; region names as written, not normalised
    regions: Counter[tuple[str, str, Month]] = field(default_factory=Counter)
    year_only: Counter[str] = field(default_factory=Counter)  # subtype -> antigens, lab "all"
    # (measure, subtype, lab) -> sera over the window (period and region "all"); lab ALL included
    sera: Counter[tuple[str, str, str]] = field(default_factory=Counter)
    undated: int | None = None  # af only: antigens with no collection date, whole store


def _month(text: str) -> Month:
    year, month = text.split("-")
    return Month(int(year), int(month))


def read_side(doc: dict[str, Any]) -> Side:
    """Any side's document, told apart by its ``format``: af's stat, the shipped reference,
    or af's legacy serum count (which holds sera only)."""
    fmt = doc.get("format")
    formats = (AF_FORMAT, REFERENCE_FORMAT, LEGACY_FORMAT)
    if fmt not in formats:
        raise StatCompareError(f"format {fmt!r}, expected one of {formats}")
    window = (_month(doc["window"]["first"]), _month(doc["window"]["last"]))
    side = Side(window=window)
    reference = fmt in (REFERENCE_FORMAT, LEGACY_FORMAT)
    sera_measures = ("sera", "sera_unique") if reference else ("sera_new", "sera_used")
    region_key = "region" if reference else "continent"
    for cell in doc["cells"]:
        measure, count = cell["measure"], int(cell["count"])
        subtype, lab, region = norm(cell["subtype"]), norm(cell["lab"]), cell[region_key]
        period = parse_period(cell["period"])
        if measure in sera_measures:
            if region.lower() == "all" and period.year is None:
                side.sera[(measure, subtype, lab)] += count
            continue
        if measure != "antigens" or fmt == LEGACY_FORMAT:
            raise StatCompareError(f"unknown measure {measure!r}")
        if period.is_year_only:
            if lab == ALL and region.lower() == "all":
                side.year_only[subtype] += count
            continue
        if not period.is_month:
            continue  # year and window totals are rebuilt from the months
        assert period.year is not None and period.month is not None
        month = Month(period.year, period.month)
        if region.lower() == "all":
            side.antigens[(subtype, lab, month)] += count
        elif lab == ALL:
            side.regions[(subtype, region, month)] += count
    if fmt == AF_FORMAT:
        side.undated = int(doc.get("undated", {}).get("antigens", 0))
    return side


def _diff(a: Counter[Any], b: Counter[Any]) -> dict[str, Any]:
    """As :func:`af.report.compare.geo._diff`: 0 = identical, 1 = disjoint; NaN if both empty."""
    keys = sorted(a.keys() | b.keys(), key=lambda k: (-abs(a[k] - b[k]), str(k)))
    moved = sum(abs(a[k] - b[k]) for k in keys)
    total = sum(a.values()) + sum(b.values())
    return {
        "ref": sum(a.values()), "new": sum(b.values()), "abs_diff": moved,
        "frac_diff": moved / total if total else float("nan"),
        "cells_differ": sum(1 for k in keys if a[k] != b[k]), "cells": len(keys),
        "largest": [f"{_label(k)}: {a[k]} -> {b[k]}" for k in keys[:5] if a[k] != b[k]],
    }  # fmt: skip


def _label(key: Any) -> str:
    return " ".join(str(part) for part in key) if isinstance(key, tuple) else str(key)


def compare(
    ref: Side, new: Side, region_map: Mapping[str, Sequence[str]] | None = None,
    legacy: Side | None = None,
) -> dict[str, dict[str, Any]]:  # fmt: skip
    """Per normalised subtype, every count the module docstring lists, measured or not.

    ``legacy`` is af's legacy serum count (:mod:`af.report.compare.legacy_sera`); it must
    cover the reference's window, or the sera would be counted over different months.
    """
    if legacy is not None and legacy.window != ref.window:
        raise StatCompareError(
            f"legacy serum count window {[str(m) for m in legacy.window]} is not the "
            f"reference's {[str(m) for m in ref.window]}"
        )
    subtypes = sorted(
        {k[0] for k in ref.antigens} | {k[0] for k in new.antigens}
        | {k[1] for k in ref.sera} | {k[1] for k in (legacy.sera if legacy else {})}
    )  # fmt: skip
    same_window = ref.window == new.window
    out: dict[str, dict[str, Any]] = {}
    for subtype in subtypes:
        by_lab_ref = Counter({(lab, m): n for (s, lab, m), n in ref.antigens.items()
                              if s == subtype and lab != ALL})  # fmt: skip
        by_lab_new = Counter({(lab, m): n for (s, lab, m), n in new.antigens.items()
                              if s == subtype and lab != ALL})  # fmt: skip
        months_ref = Counter({m: n for (s, lab, m), n in ref.antigens.items()
                              if s == subtype and lab == ALL})  # fmt: skip
        months_new = Counter({m: n for (s, lab, m), n in new.antigens.items()
                              if s == subtype and lab == ALL})  # fmt: skip
        total_ref, total_new = sum(months_ref.values()), sum(months_new.values())
        labs_ref, labs_new = {lab for lab, _ in by_lab_ref}, {lab for lab, _ in by_lab_new}
        out[subtype] = {
            "same_window": same_window,
            "window": {"ref": [str(m) for m in ref.window], "new": [str(m) for m in new.window]},
            "by_lab_month": _diff(by_lab_ref, by_lab_new),
            "by_month": _diff(months_ref, months_new),
            "labs_only_ref": sorted(labs_ref - labs_new),
            "labs_only_new": sorted(labs_new - labs_ref),
            "total": {
                "ref": total_ref,
                "new": total_new,
                "rel_diff": abs(total_new - total_ref) / total_ref if total_ref else float("nan"),
            },  # fmt: skip
            "regions": _regions(subtype, ref, new, region_map),
            "sera": _sera(subtype, ref, new, legacy),
            "year_only_ref": ref.year_only.get(subtype, 0),
            "undated_new_whole_store": new.undated,
        }
    return out


def _sera(subtype: str, ref: Side, new: Side, legacy: Side | None) -> dict[str, Any]:
    """The shipped sera against af's legacy count, per measure and lab, or unmeasured.

    af's own measures ride along as ``af_own``, shown and never compared.
    """

    def cells(side: Side) -> Counter[tuple[str, str]]:
        return Counter({(m, lab): n for (m, s, lab), n in side.sera.items()
                        if s == subtype and lab != ALL})  # fmt: skip

    def totals(side: Side) -> dict[str, int]:
        return {m: n for (m, s, lab), n in sorted(side.sera.items()) if s == subtype and lab == ALL}

    base: dict[str, Any] = {"ref": totals(ref), "af_own": totals(new)}
    if legacy is None:
        return {**base, "measured": False, "why": NO_LEGACY_SERA}
    diff = _diff(cells(ref), cells(legacy))
    base["legacy"] = totals(legacy)
    if diff["ref"] == diff["new"] == 0:
        first, last = ref.window
        why = (
            f"no sera on either side (reference 0, af legacy 0): the legacy rule dates every "
            f"serum by its strain year, and no year-only period YYYY99 falls in {first}..{last}"
        )
        return {**base, "measured": False, "why": why, "diff": diff}
    return {**base, "measured": True, "diff": diff}


def _regions(
    subtype: str, ref: Side, new: Side, region_map: Mapping[str, Sequence[str]] | None
) -> dict[str, Any]:
    """Region counts over the window's months, through the declared map, or unmeasured.

    Every reference continent seen must be named by the map, and none twice; otherwise the
    partition is not declared and nothing is measured. A partial map would pass by leaving
    out the region that differs.
    """
    seen_ref = sorted({r for (s, r, _), n in ref.regions.items() if s == subtype and n})
    seen_new = sorted({r for (s, r, _), n in new.regions.items() if s == subtype and n})
    base: dict[str, Any] = {"ref_regions": seen_ref, "new_regions": seen_new}
    if not region_map:
        return {**base, "measured": False, "why": NO_REGION_MAP}
    owner: dict[str, str] = {}
    for af_region, continents in region_map.items():
        for continent in continents:
            if continent in owner:
                return {**base, "measured": False,
                        "why": f"region map names {continent!r} under both {owner[continent]!r} "
                               f"and {af_region!r}"}  # fmt: skip
            owner[continent] = af_region
    unmapped_ref = [r for r in seen_ref if r not in owner]
    unmapped_new = [r for r in seen_new if r not in region_map]
    if unmapped_ref or unmapped_new:
        why = f"not in the region map: reference {unmapped_ref}, af {unmapped_new}"
        return {**base, "measured": False, "why": why}
    a: Counter[str] = Counter()
    b: Counter[str] = Counter()
    for (s, r, _), n in ref.regions.items():
        if s == subtype:
            a[owner[r]] += n
    for (s, r, _), n in new.regions.items():
        if s == subtype:
            b[r] += n
    return {**base, "measured": True, "diff": _diff(a, b)}
