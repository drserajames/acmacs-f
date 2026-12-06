"""Outlines that mark the antigens new since the previous reports (the interim reports).

Sarah, for M2 (23 Oct 2026): antigens newly titrated since the previous VCM have a thin black
outline, thicker than the default; those titrated since the previous interim report (or the VCM,
for the first interim) a thick bold one, as ae's interim (TC) reports drew them. ae's widths are
1, 3 and 6 points on the 800-point page (ae.report.chart_modifier.style_new_compared_to), black,
the new antigens raised over the others.

A round configures the tiers (``[[new_antigen_outlines]]``): each a cut-off, a width, and per
map the previous report's map as af drew it (a store chain version, ``dataset@version``). An
antigen is new for a tier when that map lacks it (Sarah, Q264 b, 24 Oct 2026: what is new to the
reader, as ae's rule, against af's own chain version); one new for several tiers takes the latest
cut-off's (the thick one). How many were first titrated after the cut-off is recorded beside: a
table dated before the cut-off can arrive after it. A tier that matches nothing is reported, not
an error: a quiet month is possible. Vaccine marks keep their own outline, as in ae.

A tier may instead take its antigens from the flag the chart itself stores (``stored_new``): ae
writes ``T.new`` = 1 on each antigen absent from the previous report's chart, 2 on one present
there but absent from the report before (ae.semantic.new_compared_to, by designation). A pinned
round styles ae's own charts, so the stored flag is exactly what the shipped page outlined
(00-v36, Q456, 6 Dec 2026: the pinned route takes the stored flag; af's own maps compare with the
previous report's map).

By default each page outlines only the new antigens it draws in a clade colour (Sarah, 26 Oct
2026: "Only show the bold outline if the antigen would be colored."): a black ring round a grey dot
reads as a marked point and says nothing. A point is drawn grey for two reasons, kept apart
(:class:`OutlineGreys`) so either can be switched alone, and each page's record counts what each
suppressed. ae outlined new antigens whatever their colour; whether af should is Q456a.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from af.chart.model import Chart
from af.map.render import PointStyle
from af.map.style import ColourScheme, PointIn, Scene, Window, style_points


@dataclass(frozen=True)
class OutlineGreys:
    """Which grey points a page leaves without their new-antigen outline. ``window_grey``: those
    the page's window greys (dated before the window, or undated); ``unpainted``: those with no
    clade colour at all (the scheme paints no row for them). Both True is Sarah's rule of 26 Oct
    2026; both False draws every new antigen's outline, as ae's TC reports did (Q456a)."""

    window_grey: bool = True
    unpainted: bool = True

    def record(self) -> dict[str, str]:
        return {
            "window_grey": "suppress" if self.window_grey else "outline",
            "unpainted": "suppress" if self.unpainted else "outline",
        }


#: Sarah's rule of 26 Oct 2026: outline only what is drawn in a clade colour.
SUPPRESS_GREYS = OutlineGreys()


@dataclass(frozen=True)
class NewAntigenTier:
    """Antigens the previous report's map lacks get an outline ``outline_width`` points wide;
    ``since`` is that report's cut-off, which orders the tiers and counts first titrations."""

    name: str
    since: dt.date
    outline_width: float
    reason: str
    # per map folder: the previous report's map, the store chain version it was drawn from
    previous_maps: Mapping[str, str] = field(default_factory=dict)
    colour: str = "black"
    # instead of previous_maps: the antigens whose stored flag (the chart's T.new, written by
    # ae against the previous report's charts) has this value; a pinned round's tier
    stored_new: int | None = None

    def __post_init__(self) -> None:
        if not self.outline_width > 0:
            raise ValueError(f"new antigen outline {self.name!r}: width must be positive")
        if self.stored_new is not None:
            if self.stored_new < 1:
                raise ValueError(f"new antigen outline {self.name!r}: stored_new must be 1 or more")
            if self.previous_maps:
                raise ValueError(
                    f"new antigen outline {self.name!r}: stored_new and previous_maps both say"
                    " what is new; give one"
                )
        for folder, ref in self.previous_maps.items():
            dataset, sep, version = ref.partition("@")
            if not sep or not dataset or not version:
                raise ValueError(
                    f"new antigen outline {self.name!r}: {folder} = {ref!r} is not dataset@version"
                )

    def previous_map(self, folder: str) -> tuple[str, str]:
        """The previous report's chain dataset and version for ``folder``; a map the tier does
        not name is an error (design rule 4: no silent default)."""
        if folder not in self.previous_maps:
            raise ValueError(
                f"new antigen outline {self.name!r} names no previous map for {folder}"
            )
        dataset, _, version = self.previous_maps[folder].partition("@")
        return dataset, version


def first_titrated(chart: Chart) -> list[dt.date | None]:
    """Each antigen's first titration: the earliest date of the source tables in which it has a
    titre (a merged chart's layers and their sources), or the chart's own date for a single
    table. None where no table is dated."""
    from af.map.build import _compact

    if not chart.titres.layers:
        when = _compact(chart.info)
        return [when] * chart.n_antigens
    sources = chart.info.get("S") or []
    first: list[dt.date | None] = [None] * chart.n_antigens
    for k, layer in enumerate(chart.titres.layers):
        when = _compact(sources[k]) if k < len(sources) else None
        if when is None:
            continue
        for (ag, _sr), titre in layer.items():
            before = first[ag]
            if not titre.is_missing and (before is None or when < before):
                first[ag] = when
    return first


def _key(a: Any) -> tuple:
    return (a.name, a.reassortant, a.annotations, a.passage)


def stored_flags(chart: Chart, flags: Chart | None = None) -> tuple[list[Any], int]:
    """Each antigen's stored new flag (``T.new``, ae's), read from ``flags`` (default: ``chart``
    itself), and how many were matched by the fallback below. ae writes the flag when it styles a
    chart, so a pinned round's flags are on its styled chart while the map is drawn from the chart
    before it. They are matched by designation, as the stand-in clade labels are.

    ae also rewrites some passage fields between the two (a repeated run that grows each time the
    chart is written), so antigens no designation matches are grouped by name, annotations,
    reassortant and date, on both sides; a group with as many antigens on each side, all flagged
    alike on the flag chart, takes that flag (which antigen pairs with which cannot change it).
    The count is recorded. Any other group, or a designation flagged two ways, is an error: no
    flag is guessed."""
    if flags is None:
        flags = chart
    flag_of: dict[tuple, Any] = {}
    for a in flags.antigens:
        key, flag = _key(a), (a.extra.get("T") or {}).get("new")
        if key in flag_of and flag_of[key] != flag:
            raise ValueError(f"the flag chart marks one designation both {flag_of[key]} and {flag}")
        flag_of[key] = flag
    mine = {_key(a) for a in chart.antigens}
    unmatched = [i for i, a in enumerate(chart.antigens) if _key(a) not in flag_of]
    theirs: dict[tuple, list[Any]] = {}
    for a in flags.antigens:
        if _key(a) not in mine:
            theirs.setdefault(_loose(a), []).append((a.extra.get("T") or {}).get("new"))
    wanted: dict[tuple, int] = {}
    for i in unmatched:
        wanted[_loose(chart.antigens[i])] = wanted.get(_loose(chart.antigens[i]), 0) + 1

    def pairs(key: tuple) -> bool:
        flags_there = theirs.get(key, [])
        return len(flags_there) == wanted[key] and len(set(flags_there)) == 1

    unpaired = [i for i in unmatched if not pairs(_loose(chart.antigens[i]))]
    if unpaired:
        raise ValueError(
            f"{len(unpaired)} antigen(s) of the map are not in the chart that stores the new"
            " flags (by designation, or as a group alike by name, reassortant and date)"
        )
    out = [
        flag_of[_key(a)] if i not in unmatched else theirs[_loose(a)][0]
        for i, a in enumerate(chart.antigens)
    ]
    return out, len(unmatched)


def _loose(a: Any) -> tuple:
    return (a.name, a.reassortant, a.annotations, a.date)


def stored_new(chart: Chart, value: int, flags: Chart | None = None) -> set[int]:
    """The antigens of ``chart`` whose stored new flag is ``value`` (:func:`stored_flags`)."""
    found, _ = stored_flags(chart, flags)
    return {i for i, flag in enumerate(found) if flag == value}


def new_antigen_styles(
    chart: Chart,
    points: Sequence[PointIn],
    tiers: Sequence[NewAntigenTier],
    previous: Sequence[Chart | None],
    marks: frozenset[str] = frozenset(),
    flags: Chart | None = None,
) -> tuple[dict[str, PointStyle], list[dict[str, Any]]]:
    """The outline of each new antigen point (by id), and per tier what it matched, for the
    figure's record. ``previous[k]`` is tier k's previous report map (its chart), None for a
    tier read from the stored flag, which ``flags`` carries (default: ``chart``). ``marks``:
    point ids drawn as vaccine marks, which keep their outline. A style's ``raise_rank`` is its
    tier's index. These are the map's candidates: :func:`outlines_on_page` keeps, per page,
    those the page draws in colour."""
    if len(previous) != len(tiers):
        raise ValueError(f"{len(previous)} previous maps for {len(tiers)} tiers")
    new_for = []
    paired: int | None = None
    for each, prev in zip(tiers, previous, strict=True):
        if each.stored_new is not None:
            found, paired = stored_flags(chart, flags)
            new_for.append({i for i, flag in enumerate(found) if flag == each.stored_new})
            continue
        if prev is None:
            raise ValueError(f"new antigen outline {each.name!r}: no previous map")
        theirs = {_key(a) for a in prev.antigens}
        new_for.append({i for i, a in enumerate(chart.antigens) if _key(a) not in theirs})
    order = sorted(range(len(tiers)), key=lambda k: (tiers[k].since, k))  # the latest wins
    tier_of: dict[int, int] = {}
    for i in range(chart.n_antigens):
        for k in order:
            if i in new_for[k]:
                tier_of[i] = k
    styles: dict[str, PointStyle] = {}
    drawn = [0] * len(tiers)
    for p in points:
        if p.kind != "antigen" or not p.id[2:].isdigit() or p.id in marks or p.xy is None:
            continue
        tier = tier_of.get(int(p.id[2:]))
        if tier is None:
            continue
        styles[p.id] = PointStyle(
            outline=tiers[tier].colour, outline_width=tiers[tier].outline_width, raise_rank=tier
        )
        drawn[tier] += 1
    first = first_titrated(chart)
    record = []
    for k, t in enumerate(tiers):
        record.append(
            {
                "name": t.name,
                "since": t.since.isoformat(),
                "outline_width": t.outline_width,
                "reason": t.reason,
                **({"stored_new": t.stored_new} if t.stored_new is not None else {}),
                # antigens whose flag was paired by name, reassortant and date (stored_flags)
                **({"flags_paired_loosely": paired} if t.stored_new is not None else {}),
                "new_since_previous_map": len(new_for[k]),
                "drawn_new": drawn[k],
                "first_titrated_after": sum(1 for w in first if w is not None and w > t.since),
            }
        )
    return styles, record


def outlines_on_page(
    points: Sequence[PointIn],
    scheme: ColourScheme,
    window: Window,
    vaccines: Mapping[str, str],
    styles: Mapping[str, PointStyle],
    record: Sequence[dict[str, Any]],
    greys: OutlineGreys = SUPPRESS_GREYS,
) -> tuple[dict[str, PointStyle], list[dict[str, Any]]]:
    """The outlines one page draws, and its record: per tier, the map's record plus how many
    new antigens the page outlines and how many each grey suppressed. The page's points are
    styled as finish_map styles them (:func:`af.map.style.style_points`), so the outline follows
    what is drawn. A point both window-grey and unpainted is counted under the window."""
    scene: Scene = style_points(points, scheme, window, title="", vaccines=dict(vaccines))
    page = [
        dict(r, outlined=0, suppressed_window_grey=0, suppressed_unpainted=0, greys=greys.record())
        for r in record
    ]
    kept: dict[str, PointStyle] = {}
    for p in scene.points:
        style = styles.get(p.id)
        if style is None or style.raise_rank is None or not p.shown:
            continue
        tier = page[style.raise_rank]
        if greys.window_grey and p.greyed:
            tier["suppressed_window_grey"] += 1
        elif greys.unpainted and p.colour is None:
            tier["suppressed_unpainted"] += 1
        else:
            kept[p.id] = style
            tier["outlined"] += 1
    return kept, page
