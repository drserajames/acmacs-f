"""The one page an explore run produces, and the record that lets someone rebuild it.

An explore run's whole output is `explore.html` and `record.json` in its own scratch directory.
The page answers one question — what did this variant do to this map? — and it is written so that
a reader who was not at the keyboard can tell whether the answer means anything:

- **the control's movement is printed beside the variant's, everywhere.** The base config seeded
  from the published map does not land exactly on it, so a variant that moves points less than
  the base arm did has shown nothing. The page says so in those words rather than leaving the
  reader to compare two numbers in different tables (`af.explore.maps`, and the reason a chain's
  two arms are not a noise floor by assumption).
- **the table comes before the map.** A variant that changed the merge has a cause for whatever
  the map does; one whose table is identical has moved for want of a cause, and that is a
  finding about the optimiser, not about the virology.
- **counts carry names.** Every count of moved points, changed titres or changed column bases is
  given with the rows it is about, truncated with the remainder stated, never as a bare number.

The figure is three panels of inline SVG — base, variant, and the variant with Procrustes arrows
to where the base puts each point — drawn in one frame so the panels can be read against each
other. Inline SVG, not a PDF through TeX: explore output is looked at once, in a browser, and
must not need the report toolchain to exist. The arrow thresholds and the length of the movers
list are `af.report.compare.arrows`', so a distance here means what it means on a report's
procrustes page.

**The page names real strains**, because naming the rows is the point of it, so an explore
directory belongs under gitignored `notes/` and never in a test fixture.
"""

from __future__ import annotations

import html
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from af.chart.procrustes import procrustes
from af.explore.maps import FAR, THRESHOLD, Mapped, Paired, paired_layouts
from af.explore.merge import Arm, ExploreError, compare_tables
from af.explore.overlay import Overlay
from af.util.artefacts import sha256_path

PANEL = 420  # px a side: three of them fit a laptop screen without scrolling sideways
MARGIN = 0.04  # of the frame, so no point sits on the edge
# Below this RMSD two layouts are the same layout: the optimiser is deterministic when
# seeded, so a variant that changes nothing reproduces the base bit for bit and the
# residual is only the procrustes fit's own arithmetic (2.7e-16 on 13,093 points).
IDENTICAL = 1e-9

# Printed beside the control's numbers, in the page's own words, because the number alone invites
# the wrong reading ("the base arm reproduces the published map") and it does not.
CONTROL_MEANS = (
    "The base arm is the same config as the published map, seeded from it and relaxed again. "
    "Whatever it moves is this map's floor: a variant that moves less has shown nothing."
)


@dataclass(frozen=True)
class Run:
    """Everything one explore run knows about itself, for the record and the page."""

    name: str
    overlay: Overlay
    base: Arm
    variant: Arm
    base_map: Mapped
    variant_map: Mapped
    merge_comparison: dict[str, Any]
    map_comparison: dict[str, Any]
    column_bases: dict[str, Any]
    seed_map: Path
    starts: int
    seed: int
    threads: int


def record(run: Run) -> dict[str, Any]:
    """The repeatability record: what was run, on what, with which code, and what it cost.

    Everything needed to run this again and get this answer. The variant is stored as its own
    text, not as a path, because a path is edited in place and a record that points at one
    records nothing; the base config is identified by content hash for the same reason.
    """
    from af.report.build import af_source

    return {
        "name": run.name,
        "dataset": run.overlay.dataset,
        "explore_dataset": run.overlay.explore_dataset(run.name),
        "variant_toml": run.overlay.variant.read_text(encoding="utf-8"),
        "replaced_lists": run.overlay.replaced_lists,
        # Narrowed by THIS run (`--window`), not merely carrying a start date of its own: the
        # production config for a dataset normally states one, so a date in the effective
        # config says nothing about whether the run was windowed.
        "windowed_by_this_run": bool(run.overlay.common),
        "common_variants": [str(path) for path in run.overlay.common],
        "variant_path": str(run.overlay.variant),
        "base_config": str(run.overlay.base),
        "base_config_sha256": sha256_path(run.overlay.base),
        "effective_configs": {
            "base": str(run.base.config),
            "variant": str(run.variant.config),
        },
        "af": af_source(),
        "seed_map": str(run.seed_map),
        "seed_map_sha256": sha256_path(run.seed_map),
        "optimiser": {"starts": run.starts, "seed": run.seed, "threads": run.threads},
        "window": {
            "base": _window(run.base),
            "variant": _window(run.variant),
        },
        "cpu_seconds": {
            "base_merge": round(run.base.cpu_seconds, 1),
            "variant_merge": round(run.variant.cpu_seconds, 1),
            "base_map": round(run.base_map.cpu_seconds, 1),
            "variant_map": round(run.variant_map.cpu_seconds, 1),
        },
        "merge": {"base": run.base.record, "variant": run.variant.record},
        "merge_comparison": run.merge_comparison,
        "table_comparison": compare_tables(run.base, run.variant),
        "maps": {"base": run.base_map.to_json(), "variant": run.variant_map.to_json()},
        "map_comparison": run.map_comparison,
        "column_bases": run.column_bases,
    }


def _window(arm: Arm) -> dict[str, Any]:
    """The arm's table window as its config states it, and as the merge actually came out.

    Both, because a stated window and a merged one differ whenever the store holds no table for
    part of it, and the number that matters for repeatability is the one that was merged.

    The stated window comes from `ChainConfig.selection` — how the tables were chosen, as the
    chain file wrote it — which for a `merge_all` map IS the map's definition and is what a
    promoted variant would carry across.
    """
    sel = arm.cfg.selection or {}
    return {
        "selection": dict(sel),
        "date_from": sel.get("date_from"),
        "date_to": sel.get("date_to"),
        "n_tables_merged": arm.record["n_tables"],
        "first_table": arm.record["tables"][0] if arm.record["tables"] else None,
        "last_table": arm.record["tables"][-1] if arm.record["tables"] else None,
    }


# ----------------------------------------------------------------------
# the figure


def frame(points: np.ndarray) -> tuple[float, float, float]:
    """One square frame for every panel: origin x, origin y, side, in map units.

    Square and shared, so a point in the same place in two panels is in the same place on the
    screen, and so no panel's aspect ratio distorts a distance.
    """
    ok = points[np.isfinite(points).all(axis=1)]
    if not len(ok):
        raise ValueError("no finite coordinates to draw")
    low, high = ok.min(axis=0), ok.max(axis=0)
    side = float(max(high - low))
    side = side if side > 0 else 1.0
    pad = side * MARGIN
    centre = (low + high) / 2
    side += 2 * pad
    return float(centre[0] - side / 2), float(centre[1] - side / 2), side


def _svg_xy(xy: np.ndarray, box: tuple[float, float, float]) -> np.ndarray:
    """Map units to panel pixels. y is flipped: SVG counts down, a map counts up."""
    x0, y0, side = box
    scale = PANEL / side
    out = np.empty_like(xy)
    out[:, 0] = (xy[:, 0] - x0) * scale
    out[:, 1] = PANEL - (xy[:, 1] - y0) * scale
    return out


R = 2.0  # px: point radius, and half the side of a serum square


def _dots_path(px: np.ndarray) -> str:
    """Every antigen as one `<path>`, not 13,000 `<circle>` elements.

    The biggest dataset here is 13,143 points, and three panels of one element each is a page
    that opens at once where three panels of 13,143 elements is one Safari labours over. Each
    dot is a zero-length segment (`h0`) drawn with a round line cap, which is exactly a circle
    of radius half the stroke width, and a quarter of the text an explicit arc costs. The
    drawing is unchanged: every point with a finite position is in the path.
    """
    d = []
    for x, y in px:
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        d.append(f"M{x:.1f} {y:.1f}h0")
    return "".join(d)


def _squares_path(px: np.ndarray) -> str:
    """Every serum as one `<path>` of squares: sera are squares on every acmacs map."""
    d = []
    for x, y in px:
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        d.append(f"M{x - R:.1f} {y - R:.1f}h{2 * R}v{2 * R}h{-2 * R}z")
    return "".join(d)


def _arrows_paths(px: np.ndarray, heads: np.ndarray, distances: np.ndarray) -> tuple[str, str, int]:
    """Arrows as two paths — under `FAR` and over it — and how many were drawn.

    An arrow for every point that moved more than `THRESHOLD`, from where this panel draws the
    point to where the other map puts it, red beyond `FAR`: the report comparison's convention,
    and ae's and AD's before it (the arrowhead is the other map's position).
    """
    near: list[str] = []
    far: list[str] = []
    for i, d in enumerate(distances):
        if not math.isfinite(d) or d <= THRESHOLD:
            continue
        if not (np.isfinite(px[i]).all() and np.isfinite(heads[i]).all()):
            continue
        seg = f"M{px[i][0]:.1f} {px[i][1]:.1f}L{heads[i][0]:.1f} {heads[i][1]:.1f}"
        (far if d > FAR else near).append(seg)
    return "".join(near), "".join(far), len(near) + len(far)


def panel(
    title: str,
    xy: np.ndarray,
    is_serum: np.ndarray,
    box: tuple[float, float, float],
    *,
    arrows_to: np.ndarray | None = None,
    distances: np.ndarray | None = None,
) -> str:
    """One map panel as SVG. Antigens are circles, sera squares, as acmacs maps draw them.

    A point with no finite position — a disconnected one, whose coordinates are NaN — cannot be
    drawn, and the panel counts those out loud rather than leaving the reader to subtract: a
    figure that silently holds fewer points than the comparison did would make the comparison
    look like it was over the points on the screen.
    """
    px = _svg_xy(xy, box)
    missing = int((~np.isfinite(px).all(axis=1)).sum())
    parts = [
        f'<svg class="map" viewBox="0 0 {PANEL} {PANEL}" width="{PANEL}" height="{PANEL}"'
        ' role="img">',
        f"<title>{html.escape(title)}</title>",
        f'<rect x="0" y="0" width="{PANEL}" height="{PANEL}" class="frame"/>',
        f'<path class="ag" d="{_dots_path(px[~is_serum])}"/>',
        f'<path class="sr" d="{_squares_path(px[is_serum])}"/>',
        f'<text x="6" y="14" class="note">{len(px) - missing} of {len(px)} points drawn'
        + (f"; {missing} disconnected, no position" if missing else "")
        + "</text>",
    ]
    if arrows_to is not None and distances is not None:
        near, far, drawn = _arrows_paths(px, _svg_xy(arrows_to, box), distances)
        parts.append(f'<path class="arrow near" d="{near}"/>')
        parts.append(f'<path class="arrow far" d="{far}"/>')
        parts.append(
            f'<text x="6" y="{PANEL - 8}" class="note">{drawn} arrows'
            f" (moves &gt; {THRESHOLD:g})</text>"
        )
    parts.append("</svg>")
    return "\n".join(parts)


def figure(paired: Paired) -> tuple[str, dict[str, Any]]:
    """The three panels, in one frame, with the fit they were drawn under.

    The base is fitted onto the variant so both panels share a frame; the arrows are therefore
    drawn in the variant's orientation. `compare_maps` fits the other way round, so the two
    would disagree if either were not a rigid fit — and a figure whose arrows did not match the
    page's numbers would be worse than no figure. A rigid fit and its inverse leave every point
    the same distance from its partner, so the two RMSDs must be equal; that is checked here
    rather than asserted in a comment, as the report comparison checks it on every pair.
    """
    fit = procrustes(paired.variant, paired.base)  # the base, into the variant's frame
    inverse = procrustes(paired.base, paired.variant)
    if not math.isclose(fit.rmsd, inverse.rmsd, rel_tol=1e-9, abs_tol=1e-12):
        raise ExploreError(
            f"the fit used to draw the arrows ({fit.rmsd:.6g}) does not agree with its inverse"
            f" ({inverse.rmsd:.6g}), so the arrows would not be the distances this page reports"
        )
    base_fitted = fit.apply(paired.base)
    box = frame(np.vstack([paired.variant, base_fitted]))
    panels = [
        ("Base (the published config), fitted onto the variant", base_fitted, None),
        ("Variant", paired.variant, None),
        ("Variant, with arrows to where the base puts each point", paired.variant, base_fitted),
    ]
    svg = []
    for title, xy, heads in panels:
        svg.append(
            '<figure class="panel">'
            + panel(
                title,
                xy,
                paired.is_serum,
                box,
                arrows_to=heads,
                distances=fit.distances if heads is not None else None,
            )
            + f"<figcaption>{html.escape(title)}</figcaption></figure>"
        )
    return "\n".join(svg), {
        "frame": {"x": box[0], "y": box[1], "side": box[2]},
        "rmsd_drawn": fit.rmsd,
        "n_drawn": fit.n_common,
    }


# ----------------------------------------------------------------------
# the page


def _num(x: Any, digits: int = 3) -> str:
    if x is None:
        return "&mdash;"
    if isinstance(x, float):
        if math.isnan(x):
            return "not applicable"
        if x != 0 and abs(x) < 10**-(digits):
            return f"{x:.2e}"
        return f"{x:.{digits}f}"
    return html.escape(str(x))


def _rows(rows: list[tuple[str, str]]) -> str:
    body = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows)
    return f"<table>{body}</table>"


def _named_cell(named: dict[str, Any], *, named_inline: bool = True) -> str:
    """A count with its names under it, and the remainder said out loud when truncated.

    `named_inline=False` gives the count alone, for the few places where the same names are
    listed in a table of their own just below: the names appear once, not twice, but a count
    never appears on this page without its names somewhere (`name_the_rows`).
    """
    if not named["count"]:
        return "0"
    if not named_inline:
        return f"<b>{named['count']}</b>"
    names = ", ".join(html.escape(str(n)) for n in named["names"])
    more = f" &hellip; and {named['truncated']} more" if named["truncated"] else ""
    return f'<b>{named["count"]}</b><div class="names">{names}{more}</div>'


def verdict(run: Run) -> tuple[str, str]:
    """The page's one-line answer, and the class that colours it.

    Three outcomes, and the middle one is the one a page without a control cannot give: the
    variant did something, the variant did nothing, or the variant moved the map by no more than
    the control did, which means the run cannot tell the two apart.
    """
    cmp = run.map_comparison
    rmsd, floor = cmp["procrustes_rmsd"], cmp["control_rmsd_to_seed_map"]
    table_same = (
        run.merge_comparison["same_tables"]
        and not run.merge_comparison["points_changed"]
        and run.column_bases["sera_changed"] == 0
    )
    if rmsd < IDENTICAL:
        return (
            "This variant changed nothing: the two maps are identical to floating point.",
            "same",
        )
    if rmsd <= floor:
        return (
            f"Inconclusive: the variant moved the map by RMSD {rmsd:.4f}, and the control moved"
            f" it by {floor:.4f}. This run cannot tell the variant's effect from the noise.",
            "floor",
        )
    changed = "the merged table changed" if not table_same else "the merged table is identical"
    return (
        f"The variant moved the map: RMSD {rmsd:.4f} against a control floor of {floor:.4f},"
        f" and {changed}.",
        "moved",
    )


STYLE = """
body { font: 14px/1.5 -apple-system, Helvetica, sans-serif; margin: 2rem auto; max-width: 68rem;
       color: #111; padding: 0 1rem; }
h1 { font-size: 1.5rem; margin-bottom: 0.2rem; }
h2 { font-size: 1.1rem; margin-top: 2rem; border-bottom: 1px solid #ddd; padding-bottom: 0.2rem; }
.sub { color: #555; margin-top: 0; }
.verdict { padding: 0.8rem 1rem; border-left: 4px solid #888; background: #f6f6f6;
           margin: 1.2rem 0; font-size: 1.05rem; }
.verdict.moved { border-color: #b00; } .verdict.floor { border-color: #c80; }
.verdict.same { border-color: #070; }
.floornote { color: #555; font-size: 0.9rem; margin-top: 0.4rem; }
table { border-collapse: collapse; margin: 0.6rem 0; width: 100%; }
th, td { text-align: left; padding: 0.3rem 0.6rem; border-bottom: 1px solid #eee;
         vertical-align: top; }
th { font-weight: 600; color: #333; white-space: nowrap; }
td.n { text-align: right; font-variant-numeric: tabular-nums; }
.names { color: #555; font-size: 0.85rem; max-width: 46rem; }
.panels { display: flex; gap: 1rem; flex-wrap: wrap; }
.panel { margin: 0; } figcaption { font-size: 0.8rem; color: #555; max-width: 420px; }
svg.map { background: #fff; } .frame { fill: none; stroke: #ccc; }
.ag { fill: none; stroke: #4a6fa5; stroke-opacity: 0.7; stroke-width: 4;
      stroke-linecap: round; }
.sr { fill: none; stroke: #888; stroke-width: 0.8; }
.arrow { fill: none; stroke-width: 0.8; }
.arrow.near { stroke: #333; } .arrow.far { stroke: #b00; }
.note { font: 10px sans-serif; fill: #555; }
pre { background: #f6f6f6; padding: 0.6rem; overflow-x: auto; font-size: 0.85rem; }
code { font-size: 0.9em; }
.limits { color: #333; } .limits li { margin-bottom: 0.5rem; max-width: 56rem; }
"""


def _replaced_section(rec: dict[str, Any]) -> str:
    """What the variant took away by stating a list the base already had.

    A list in a variant replaces the base's, which is the only way a variant can remove a rule
    — but it means stating one `[[adjust_column_bases]]` row drops every row the base had, and
    the effect then shows up as movement nobody asked for. Printed right under the variant,
    before any number, because it changes what the rest of the page means.
    """
    replaced = rec.get("replaced_lists") or {}
    if not replaced:
        return ""
    rows = "".join(
        "<tr><th>{}</th><td>the base had {} row(s); the variant states {}, and the"
        " base's are gone</td></tr>".format(html.escape(key), counts["base"], counts["variant"])
        for key, counts in sorted(replaced.items())
    )
    return (
        '<p class="floornote"><b>This variant replaced lists the base config had.</b> A list in'
        " a variant replaces the base's rather than adding to it, so the base's rules below are"
        " not in effect. If that was not intended, restate them in the variant.</p>"
        f"<table>{rows}</table>"
    )


def _table_section(run: Run, tbl: dict[str, Any]) -> str:
    """The merged table, read before any map: what the variant actually changed about the input."""
    m = run.merge_comparison
    only_base, only_variant = m["tables_only_base"], m["tables_only_variant"]
    return _rows(
        [
            ("Tables merged", "base {}, variant {}".format(*_pair(m["n_tables"]))),
            ("Same tables", "yes" if m["same_tables"] else "no"),
            ("Tables only in the base", _named_cell(_count(only_base))),
            ("Tables only in the variant", _named_cell(_count(only_variant))),
            ("Points (antigens + sera)", "base {}, variant {}".format(*_pair(m["points"]))),
            ("Antigen rows only in the base", _named_cell(tbl["antigen_rows_only_base"])),
            ("Antigen rows only in the variant", _named_cell(tbl["antigen_rows_only_variant"])),
            ("Sera only in the base", _named_cell(tbl["sera_only_base"])),
            ("Sera only in the variant", _named_cell(tbl["sera_only_variant"])),
            (
                "Rows no comparison could use",
                "{} antigens, {} sera &mdash; neither paired nor unique to one arm, almost"
                " always because the name stands for several preparations, so the pairing can"
                " match it to no single partner".format(
                    tbl["antigens_unpairable"], tbl["sera_unpairable"]
                ),
            ),
            (
                "Titres changed",
                "{} of {} shared cells".format(
                    _named_cell(tbl["titres"], named_inline=False), tbl["cells_compared"]
                ),
            ),
        ]
    )


def _titres_table(tbl: dict[str, Any]) -> str:
    """Every changed titre, with the antigen and serum it belongs to, up to the names limit."""
    if not tbl["titres"]["count"]:
        return ""
    rows = "".join(
        "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            html.escape(str(t["antigen"])),
            html.escape(str(t["serum"])),
            html.escape(str(t["base"])),
            html.escape(str(t["variant"])),
        )
        for t in tbl["titres"]["names"]
    )
    more = (
        f'<p class="floornote">and {tbl["titres"]["truncated"]} more, in'
        " <code>record.json</code>.</p>"
        if tbl["titres"]["truncated"]
        else ""
    )
    return (
        "<table><tr><th>Antigen</th><th>Serum</th><th>Base</th><th>Variant</th></tr>"
        f"{rows}</table>{more}"
    )


def _column_base_section(run: Run) -> str:
    cb = run.column_bases
    head = _rows(
        [
            ("Sera paired between the arms", str(cb["sera_paired"])),
            ("Sera with a changed column base", str(cb["sera_changed"])),
            ("Sera only in the base", str(cb["sera_only_base"])),
            ("Sera only in the variant", str(cb["sera_only_variant"])),
        ]
    )
    if not cb["changes"]:
        return head
    rows = "".join(
        '<tr><td>{}</td><td class="n">{:.2f}</td><td class="n">{:.2f}</td>'
        '<td class="n">{:+.2f}</td></tr>'.format(
            html.escape(str(c["serum"])), c["base"], c["variant"], c["change"]
        )
        for c in cb["changes"]
    )
    return (
        head + "<table><tr><th>Serum</th><th>Base</th><th>Variant</th><th>Change</th></tr>"
        f"{rows}</table>"
    )


def _map_section(run: Run) -> str:
    """The maps, with the control's own movement on the line below the variant's."""
    cmp = run.map_comparison
    # Three readings, not two. "Below the floor" and "identical" are different findings, and
    # saying the weaker one about an identical pair contradicts the verdict at the top of the
    # page: a map that did not move at all has not been drowned in noise, it has not moved.
    if cmp["procrustes_rmsd"] < IDENTICAL:
        floor_verdict = "<b>the two maps are identical, so the floor does not come into it</b>"
    elif cmp["above_control"]:
        floor_verdict = "<b>the variant moved the map further than the control did</b>"
    else:
        floor_verdict = (
            "<b>at or below the floor: this run cannot tell the variant from the noise</b>"
        )
    floor_line = _num(cmp["control_rmsd_to_seed_map"], 4) + " &mdash; " + floor_verdict
    unseeded_base = run.base_map.points - run.base_map.seeded_points
    unseeded_variant = run.variant_map.points - run.variant_map.seeded_points
    return _rows(
        [
            ("Stress, base (the control)", _num(cmp["stress"]["base"], 4)),
            ("Stress, variant", _num(cmp["stress"]["variant"], 4)),
            ("Stress change", "{:+.4f}".format(cmp["stress_change"])),
            ("Procrustes RMSD, variant against base", _num(cmp["procrustes_rmsd"], 4)),
            ("&hellip; against the control's own RMSD to the published map", floor_line),
            ("Procrustes RMedSD", _num(cmp["procrustes_rmedsd"], 4)),
            ("Largest move", _num(cmp["largest_move"], 3)),
            ("Points common to both maps", str(cmp["common_points"])),
            (f"Points moved &gt; {THRESHOLD:g}", str(cmp[f"moved_gt_{THRESHOLD:g}"])),
            (f"Points moved &gt; {FAR:g}", str(cmp[f"moved_gt_{FAR:g}"])),
            # These are paired points with no position to compare — disconnected ones, whose
            # coordinates are NaN — not points the pairing failed on. Those are counted in the
            # table section above as rows held by only one arm.
            (
                "Paired points with no distance (disconnected, no position)",
                str(cmp["points_without_distance"]),
            ),
            (
                "Points not seeded from the published map, base / variant",
                f"{unseeded_base} / {unseeded_variant}",
            ),
        ]
    )


def _limits_section(run: Run, rec: dict[str, Any]) -> str:
    """What this page cannot tell you — on every page, not only when it bites.

    A caveat is a claim: these are properties of the method, and a reader who does not know
    them can draw a conclusion the run does not support. Both were learned the hard way on
    9 Dec 2026, which is why they are printed rather than left in a plan nobody opens.
    """
    floor = run.map_comparison["control_rmsd_to_seed_map"]
    windowed = rec["windowed_by_this_run"]
    items = [
        "<b>A list in a variant replaces the base's, it does not add to it.</b> Stating one"
        " <code>[[adjust_column_bases]]</code> or <code>[[select.remove]]</code> row drops every"
        " row the base config had. That is the only way a variant can take a rule away, but it"
        " means a variant can change more than it says. Restate the base's rows to keep them;"
        " anything replaced is listed under the variant above.",
        "<b>This comparison is seeded, so it answers &ldquo;what does this change do to this"
        " map?&rdquo;, not &ldquo;what would a fresh search find?&rdquo;</b> A variant that"
        " moves the map into a different basin would need a scratch search"
        " (<code>--scratch</code>), which costs about 105 CPU-s a start.",
        f"<b>Nothing below the control floor of {floor:.4f} is a finding.</b> The base arm is"
        " the same config as the published map and it does not land exactly on it; that"
        " distance is this run's resolution.",
    ]
    if windowed:
        items.append(
            "<b>This run is windowed, so its floor is much higher than the full map's.</b> The"
            " windowed merge is not the merge the published map was made from, so the control"
            f" starts further away: {floor:.4f} here, against 0.0003 for the whole 235-table"
            " merge of this dataset. A variant tried in a window must clear the windowed floor."
        )
    rows = "".join(f"<li>{item}</li>" for item in items)
    return f'<ul class="limits">{rows}</ul>'


def _repeat_section(rec: dict[str, Any], drawn: dict[str, Any]) -> str:
    """Criterion 5: variant, base config hash, af source, window, seeds, starts and cost."""
    af = rec["af"]
    opt = rec["optimiser"]
    af_line = "{} at <code>{}</code>{}".format(
        html.escape(str(af["version"])),
        html.escape(str(af["commit"])),
        " (uncommitted changes &mdash; this run is not reproducible from git alone)"
        if af["dirty"]
        else "",
    )
    return _rows(
        [
            ("Base config", html.escape(str(rec["base_config"]))),
            ("Base config sha256", "<code>{}</code>".format(rec["base_config_sha256"])),
            ("Variant file", html.escape(str(rec["variant_path"]))),
            ("Seed map", html.escape(str(rec["seed_map"]))),
            ("Seed map sha256", "<code>{}</code>".format(rec["seed_map_sha256"])),
            ("af", af_line),
            ("af source", html.escape(str(af["source"]))),
            (
                "Optimiser",
                "{} start(s), seed {}, threads {} ({})".format(
                    opt["starts"],
                    opt["seed"],
                    opt["threads"],
                    "all cores" if not opt["threads"] else "fixed",
                ),
            ),
            (
                "Window, base",
                "<code>{}</code>".format(html.escape(json.dumps(rec["window"]["base"]))),
            ),
            (
                "Window, variant",
                "<code>{}</code>".format(html.escape(json.dumps(rec["window"]["variant"]))),
            ),
            ("CPU-seconds", "<code>{}</code>".format(html.escape(json.dumps(rec["cpu_seconds"])))),
            (
                "Points drawn in the figure",
                "{} (RMSD as drawn {:.4f}, the same fit the numbers use)".format(
                    drawn["n_drawn"], drawn["rmsd_drawn"]
                ),
            ),
        ]
    )


def _pair(d: dict[str, Any]) -> tuple[Any, Any]:
    return d["base"], d["variant"]


def _count(items: list[Any], limit: int = 40) -> dict[str, Any]:
    """A plain list turned into the same count-with-names shape `_named_cell` prints."""
    return {"count": len(items), "names": items[:limit], "truncated": max(0, len(items) - limit)}


def html_page(run: Run, rec: dict[str, Any]) -> str:
    """The comparison page.

    Every number that says how far something moved is written beside the control's own movement,
    so the two are never read apart, and the verdict line at the top says which of the three
    answers this run reached.
    """
    paired = paired_layouts(run.base, run.variant, run.base_map, run.variant_map)
    svg, drawn = figure(paired)
    tbl = rec["table_comparison"]
    line, cls = verdict(run)
    movers = "".join(
        '<tr><td>{}</td><td class="n">{:.3f}</td></tr>'.format(
            html.escape(str(m["name"])), m["distance"]
        )
        for m in run.map_comparison["top_movers"]
    )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>explore: {html.escape(run.name)} on {html.escape(run.overlay.dataset)}</title>
<style>{STYLE}</style></head><body>
<h1>Explore: {html.escape(run.name)}</h1>
<p class="sub">{html.escape(run.overlay.dataset)} &mdash; one variant against its base config,
both merged from the store and seeded from the same published map. Nothing here is published,
and nothing was written to the store.</p>

<div class="verdict {cls}">{line}</div>
<p class="floornote">{CONTROL_MEANS}</p>

<h2>The variant</h2>
<pre>{html.escape(rec["variant_toml"]) or "(states nothing: this is the control run)"}</pre>
{_replaced_section(rec)}

<h2>The merged table, before any map</h2>
{_table_section(run, tbl)}
{_titres_table(tbl)}

<h2>Column bases</h2>
<p class="floornote">Column bases set every distance on the map, so a change here means the
variant changed the problem, not the search.</p>
{_column_base_section(run)}

<h2>The maps</h2>
{_map_section(run)}

<div class="panels">{svg}</div>

<h2>The largest movers</h2>
<table><tr><th>Point</th><th>Distance (map units)</th></tr>{movers}</table>

<h2>What this page cannot tell you</h2>
{_limits_section(run, rec)}

<h2>To run this again</h2>
{_repeat_section(rec, drawn)}
<p class="floornote">The full record, including every count and name on this page, is in
<code>record.json</code> beside this file.</p>
</body></html>
"""


def write_page(run: Run, out: Path) -> tuple[Path, Path]:
    """Write `explore.html` and `record.json` into `out`, and return both paths.

    The record is written first and read back as JSON: a page whose numbers cannot be
    round-tripped is not evidence, and a half-written record beside a finished page is worse
    than neither (design rule 3).
    """
    out.mkdir(parents=True, exist_ok=True)
    rec = record(run)
    record_path = out / "record.json"
    record_path.write_text(json.dumps(rec, indent=1, sort_keys=True), encoding="utf-8")
    json.loads(record_path.read_text(encoding="utf-8"))
    page_path = out / "explore.html"
    page_path.write_text(html_page(run, rec), encoding="utf-8")
    return page_path, record_path
