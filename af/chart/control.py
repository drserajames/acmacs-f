"""Control-chart rules for repeated HI titres: a port of the R package hicontrol.

The method is Sarah James and Yi Dong's (hicontrol, GPL-3,
https://github.com/drserajames/hicontrol, ported from commit
aca6dd822e920f333f9c320685fb8f89c29b8fc2). Eight Westgard/Nelson-style rules are adapted to
interval- and left-censored HI titres on the log2(titre/10) scale, and are applied to the
series of readings of one antigen/serum cell across tables (one reading per layer of a merged
chart). This module is a line-by-line port kept equivalent to the R code:
`tests/chart/hicontrol/` runs every case in `hicontrol-cases.json`, which the R package itself
produced (`make_fixtures.R`), and requires identical results.

Why a port and not a reimplementation: the rules are the evidence Sarah weighs against the
inherited `sd_limit` merge rule, so the numbers must be hicontrol's numbers.

Conventions kept from R, on purpose:
* Indices are 0-based here (R's are 1-based); nothing else about them changes.
* `None` means "the series is too short for this rule" (R `NULL`); `[]` means "tested, nothing
  found" (R `integer(0)` or a 0-column matrix). Several rules also return `None` when they
  find nothing, exactly as R does.
* Missing readings are NaN and behave as R's NA: a comparison with NA is NA, a cumulative sum
  stays NA after the first NA (so `rule_xyz` and `rule_alt` see nothing past a missing
  reading), and every NA is a run of its own in `rle`.
* `rule_trend` reproduces an R quirk: when the first qualifying run starts the series, only
  that run's start is recorded and the starts of later runs of the same direction are `None`.
* `log_num` maps `<x` to half the detection limit and anything it cannot read (`*`, `>x`)
  to NaN, as the R function does.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from af.chart import exact

HICONTROL_COMMIT = "aca6dd822e920f333f9c320685fb8f89c29b8fc2"

Series = Sequence[float]  # NaN = missing (R NA)
Bool3 = bool | None  # R logical with NA


def log_num(titres: Sequence[str]) -> list[float]:
    """HI titres to log2(titre/10); `<x` is half the detection limit, log2(x/20)."""
    out = []
    for t in titres:
        if "<" in t:
            out.append(_log2_or_nan(t.replace("<", ""), 20.0))
        else:
            out.append(_log2_or_nan(t, 10.0))
    return out


def _log2_or_nan(text: str, divisor: float) -> float:
    try:
        value = float(text)
    except ValueError:
        return math.nan
    if value == 0:
        return -math.inf  # R: log(0) is -Inf
    if not value > 0:
        return math.nan
    # the same bits on every machine (af.chart.exact); exact.log2 refuses inf, math.log2 gave inf
    return exact.log2(value / divisor) if math.isfinite(value) else math.inf


# ----------------------------------------------------------------------
# R semantics


def _na(v: float) -> bool:
    return math.isnan(v)


def _cmp(values: Series, predicate: object) -> list[Bool3]:
    return [None if _na(v) else bool(predicate(v)) for v in values]  # type: ignore[operator]


def _cumsum_from_zero(flags: Sequence[float | None]) -> list[float | None]:
    """R `c(0, cumsum(x))`: NA from the first NA on."""
    out: list[float | None] = [0.0]
    total: float | None = 0.0
    for f in flags:
        total = None if total is None or f is None else total + f
        out.append(total)
    return out


def _rle(values: Sequence[object]) -> tuple[list[int], list[object]]:
    """R `rle`: runs break wherever neighbours differ or either is NA (None or NaN)."""
    n = len(values)
    if n == 0:
        return [], []

    def is_na(v: object) -> bool:
        return v is None or (isinstance(v, float) and math.isnan(v))

    ends = [
        i
        for i in range(n - 1)
        if is_na(values[i]) or is_na(values[i + 1]) or values[i] != values[i + 1]
    ]
    ends.append(n - 1)
    lengths, vals, prev = [], [], -1
    for e in ends:
        lengths.append(e - prev)
        vals.append(values[e])
        prev = e
    return lengths, vals


def _run_starts(lengths: Sequence[int], chosen: Sequence[int]) -> list[int]:
    """0-based start of each chosen run (R: `sum(lengths[1:(k - 1)]) + 1`)."""
    return [sum(lengths[:k]) for k in chosen]


def _diff(dat: Series) -> list[float]:
    """R `dat[1:(len-1)] - dat[2:len]` for len >= 2."""
    return [dat[i] - dat[i + 1] for i in range(len(dat) - 1)]


# ----------------------------------------------------------------------
# the rules

Runs = list[tuple[int, int]]  # (start, length)


def rule_xyz(
    dat: Series, centre: float, threshold: float, x: int, y: int, z: float
) -> list[int] | None:
    """Windows of `y` points with at least `x` strictly beyond centre +/- z*threshold."""
    if len(dat) < y:
        return None
    upp, low = centre + z * threshold, centre - z * threshold
    hits = []
    for flags in (_cmp(dat, lambda v: v > upp), _cmp(dat, lambda v: v < low)):
        c = _cumsum_from_zero([None if f is None else float(f) for f in flags])
        for k in range(len(c) - y):
            a, b = c[k + y], c[k]
            if a is not None and b is not None and (a - b) / y >= x / y:
                hits.append(k)
    return hits


def rule_trend(
    dat: Series, n: int, diffs: Series | None = None
) -> list[tuple[int | None, int, int]] | None:
    """Runs of >= n strictly monotone points: (start, length, direction -1 down / +1 up).

    `diffs` replaces the consecutive differences this rule would compute itself, for the
    censored reading of a series (`hi_rules_censored`); the R port passes None."""
    if len(dat) < n:
        return None
    diff = list(diffs) if diffs is not None else _diff(dat)
    result: list[tuple[int | None, int, int]] = []
    for direction, flags in ((-1, _cmp(diff, lambda v: v > 0)), (1, _cmp(diff, lambda v: v < 0))):
        lengths, values = _rle(flags)
        chosen = [
            k
            for k, (ln, v) in enumerate(zip(lengths, values, strict=True))
            if ln >= n - 1 and v is True
        ]
        starts: list[int | None] = [None] * len(chosen)
        for i in range(len(chosen)):
            if chosen[0] == 0:  # R checks run_n[1] == 1 for every i (the quirk above)
                starts[0] = 0
            else:
                starts[i] = sum(lengths[: chosen[i]])
        result += [(s, lengths[k] + 1, direction) for s, k in zip(starts, chosen, strict=True)]
    return result or None


def _zone_runs(
    dat: Series, centre: float, threshold: float, n: int, outside: object, want: bool
) -> Runs | None:
    if len(dat) < n:
        return None
    lengths, values = _rle(_cmp(dat, lambda v: outside(abs(v - centre), threshold)))  # type: ignore[operator]
    chosen = [
        k for k, (ln, v) in enumerate(zip(lengths, values, strict=True)) if ln >= n and v is want
    ]
    if not chosen:
        return None
    return list(zip(_run_starts(lengths, chosen), [lengths[k] for k in chosen], strict=True))


def rule_noC(dat: Series, centre: float, threshold: float, n: int) -> Runs | None:  # noqa: N802
    """Runs of >= n points all strictly outside centre +/- threshold (mixture)."""
    return _zone_runs(dat, centre, threshold, n, lambda d, t: d > t, True)


def rule_onlyC(dat: Series, centre: float, threshold: float, n: int) -> Runs | None:  # noqa: N802
    """Runs of >= n points all within centre +/- threshold (stratification)."""
    return _zone_runs(dat, centre, threshold, n, lambda d, t: d > t, False)


def rule_noCrelax(dat: Series, centre: float, threshold: float, n: int) -> Runs | None:  # noqa: N802
    """rule_noC with points on the boundary counted as outside (>=)."""
    return _zone_runs(dat, centre, threshold, n, lambda d, t: d >= t, True)


def rule_alt(dat: Series, n: int, diffs: Series | None = None) -> Runs | None:
    """Runs of >= n points alternating up and down (over-control). `diffs`: see rule_trend."""
    if len(dat) < n:
        return None
    diff = list(diffs) if diffs is not None else _diff(dat)
    signs = [None if _na(d) else float((d > 0) - (d < 0)) for d in diff]
    c = _cumsum_from_zero(signs)
    rsum = [
        None if c[k + 2] is None or c[k] is None else (c[k + 2] - c[k]) / 2  # type: ignore[operator]
        for k in range(len(c) - 2)
    ]
    lengths, values = _rle(rsum)
    chosen = [
        k for k, (ln, v) in enumerate(zip(lengths, values, strict=True)) if ln >= n - 2 and v == 0
    ]
    if not chosen:
        return None
    starts = _run_starts(lengths, chosen)
    # R: match(which(diff != 0), ind) with NAs dropped, i.e. keep runs whose start is a real step
    nonzero = [i for i, d in enumerate(diff) if not _na(d) and d != 0]
    keep = [starts.index(p) for p in nonzero if p in starts]
    return [(starts[j], lengths[chosen[j]] + 2) for j in keep]


def rule_nodiff(dat: Series, n: int, diffs: Series | None = None) -> Runs | None:
    """Runs of >= n consecutive identical values. `diffs`: see rule_trend."""
    if len(dat) < n:
        return None
    lengths, values = _rle(list(diffs) if diffs is not None else _diff(dat))
    chosen = [
        k for k, (ln, v) in enumerate(zip(lengths, values, strict=True)) if ln >= n - 1 and v == 0
    ]
    if not chosen:
        return None
    return list(zip(_run_starts(lengths, chosen), [lengths[k] + 1 for k in chosen], strict=True))


def rule_diff(dat: Series, d: float, diffs: Series | None = None) -> list[int]:
    """Indices i with |dat[i] - dat[i+1]| >= d. An empty series is an error, as in R.
    `diffs`: see rule_trend."""
    if not dat:
        raise ValueError(
            "rule_diff: empty series (R: only 0's may be mixed with negative subscripts)"
        )
    steps = list(diffs) if diffs is not None else _diff(dat)
    return [i for i, v in enumerate(steps) if not _na(v) and abs(v) >= d]


# ----------------------------------------------------------------------
# the eight HI rules together

RULE_NAMES = (
    "1 >=3",
    "2/3 >=2",
    "8 >=1",
    "9 >=1 both",
    "no diff 25",
    "alt 10",
    "trend 4",
    "diff of 3",
)
_N_MINUS = (1, 3, 8, 9, 25, 10, 4, 3)


@dataclass(frozen=True)
class RulesResult:
    """hicontrol's `hi_rules2`: each rule's raw result and the number of points it flags."""

    results: tuple[object, ...]
    counts: tuple[int, ...]

    def rates(self, n_points: int) -> tuple[float, ...]:
        """hicontrol's `hi_rules`: the counts as proportions of the series length."""
        return tuple(c / n_points for c in self.counts)


def hi_rules(dat: Series, centre: float, threshold: float) -> RulesResult:
    """All eight rules; `threshold` is one SD unit (hicontrol's reference panel uses 1)."""
    results: tuple[object, ...] = (
        rule_xyz(dat, centre, threshold, 1, 1, 3 - 1e-5),
        rule_xyz(dat, centre, threshold, 2, 3, 2 - 1e-5),
        rule_xyz(dat, centre, threshold, 8, 8, 0),
        rule_noCrelax(dat, centre, threshold, 9),
        rule_nodiff(dat, 25),
        rule_alt(dat, 10),
        rule_trend(dat, 4),
        rule_diff(dat, 3),
    )
    return RulesResult(results, _counts(results))


def _counts(results: Sequence[object]) -> tuple[int, ...]:
    """Points each rule flags: a list rule counts its entries, a run rule its excess length."""
    counts = []
    for i, r in enumerate(results):
        if r is None:
            counts.append(0)
        elif i < 3 or i == 7:
            counts.append(len(r))  # type: ignore[arg-type]
        else:
            counts.append(sum(run[1] - _N_MINUS[i] + 1 for run in r))  # type: ignore[attr-defined]
    return tuple(counts)


# ----------------------------------------------------------------------
# censored readings: `<x` and `>x` count only where they disagree (Sarah, 9 Dec 2026)
#
# `log_num` above is R's: `<x` plots at half the limit and `>x` is NA, so an above-threshold
# reading is invisible to every rule while a below-threshold one counts in full. Sarah's rule
# instead reads a censored titre as what it says -- an interval, not a point:
#
#   `<x` is "the titre is below x", `>x` is "above x". Each plots at the value one step beyond
#   its limit (half for `<`, twice for `>`), and counts against something only when the two
#   cannot both be true: `<40` and 20 agree (the titre may BE 20), so they are 0 apart, while
#   `<10` and 10 cannot, so they are the 1 unit apart their plotted values are.
#
# This is opt-in: `hi_rules` stays the port the R fixtures check, and `hi_rules_censored` is
# the same eight rules reading the series this way.


@dataclass(frozen=True)
class Reading:
    """One titre as the rules see it.

    value: where it plots, log2(titre/10), one step beyond the limit when censored.
    limit: the detection limit it names (its own value when it names none).
    kind: -1 below the limit (`<x`), 0 a plain reading, +1 above it (`>x`).
    """

    value: float
    limit: float
    kind: int


def readings(titres: Sequence[str]) -> list[Reading]:
    """Titre strings to Readings. `*` and anything unreadable is NaN, as R's NA."""
    out = []
    for titre in titres:
        text = str(titre).strip()
        if text.startswith("<"):
            limit = _log2_or_nan(text[1:], 10.0)
            out.append(Reading(limit - 1.0, limit, -1))
        elif text.startswith(">"):
            limit = _log2_or_nan(text[1:], 10.0)
            out.append(Reading(limit + 1.0, limit, 1))
        else:
            value = _log2_or_nan(text, 10.0)
            out.append(Reading(value, value, 0))
    return out


def centre_of(rs: Sequence[Reading]) -> float:
    """The series centre: the median of the plotted values, censored readings included."""
    finite = sorted(r.value for r in rs if not _na(r.value) and math.isfinite(r.value))
    if not finite:
        return 0.0
    middle = len(finite) // 2
    return finite[middle] if len(finite) % 2 else (finite[middle - 1] + finite[middle]) / 2


def covers(r: Reading, value: float) -> bool:
    """Could this reading's true titre be exactly `value`? A plain reading only if it is it."""
    if _na(r.value) or _na(value):
        return False
    if r.kind == 0:
        return r.value == value
    return value < r.limit if r.kind < 0 else value > r.limit


def _overlap(a: Reading, b: Reading) -> bool:
    """Could the two readings be the same titre?"""
    if _na(a.value) or _na(b.value):
        return False
    if a.kind == 0 and b.kind == 0:
        return a.value == b.value
    if a.kind == b.kind:  # both below their limits, or both above: they share a tail
        return True
    if a.kind == 0:
        return covers(b, a.value)
    if b.kind == 0:
        return covers(a, b.value)
    low, high = (a, b) if a.kind < 0 else (b, a)  # one below, one above
    return high.limit < low.limit


def deviations(rs: Sequence[Reading], centre: float) -> list[float]:
    """The series as the centre-based rules should see it: a reading that agrees with the
    centre sits ON it (no deviation, and it breaks a run rather than extending it)."""
    return [centre if covers(r, centre) else r.value for r in rs]


def differences(rs: Sequence[Reading]) -> list[float]:
    """Consecutive differences (R's `dat[i] - dat[i+1]`), 0 where the two readings agree."""
    return [
        0.0 if _overlap(rs[i], rs[i + 1]) else rs[i].value - rs[i + 1].value
        for i in range(len(rs) - 1)
    ]


def hi_rules_censored(rs: Sequence[Reading], centre: float, threshold: float) -> RulesResult:
    """The eight rules with `<` and `>` read as intervals (see the note above).

    The first four compare each reading with the centre, so they run on `deviations`; the last
    four compare consecutive readings, so they take `differences`. The rules themselves are the
    ported ones, unchanged.
    """
    centred = deviations(rs, centre)
    steps = differences(rs)
    plotted = [r.value for r in rs]
    results: tuple[object, ...] = (
        rule_xyz(centred, centre, threshold, 1, 1, 3 - 1e-5),
        rule_xyz(centred, centre, threshold, 2, 3, 2 - 1e-5),
        rule_xyz(centred, centre, threshold, 8, 8, 0),
        rule_noCrelax(centred, centre, threshold, 9),
        rule_nodiff(plotted, 25, diffs=steps),
        rule_alt(plotted, 10, diffs=steps),
        rule_trend(plotted, 4, diffs=steps),
        rule_diff(plotted, 3, diffs=steps),
    )
    return RulesResult(results, _counts(results))
