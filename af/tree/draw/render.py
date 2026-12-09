"""Draw the report tree figure as a vector PDF (matplotlib).

Page geometry follows the past report trees (701 x 1000 pt): the tree, an optional column for
one centre's antigens, the month x leaf matrix, the clade brackets, then the aa dash-bars.
Everything is placed in page points. The function returns what it drew, for the I7 JSON and the
draw report; the caller writes those.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from importlib import resources
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402  (after the backend is chosen)
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import ArrowStyle, FancyArrowPatch  # noqa: E402
from matplotlib.patheffects import withStroke  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402

from .aa_labels import AALabel  # noqa: E402
from .editor import EditorRequest, write_editor  # noqa: E402
from .layout import Layout  # noqa: E402
from .model import DrawTree  # noqa: E402
from .place import (  # noqa: E402
    Box,
    Grid,
    Placed,
    Point,
    Search,
    Weights,
    leader_end,
    place_labels,
    placement_metrics,
    segment_hits_box,
)
from .sections import HzBand, Selection  # noqa: E402
from .timeseries import TimeSeries  # noqa: E402

CONTINENT_COLOURS = {  # the past reports' continent legend (ae cc/tal/draw-tree.cc)
    "EUROPE": "#00FF00",
    "CENTRAL-AMERICA": "#AAF9FF",
    "MIDDLE-EAST": "#8000FF",
    "NORTH-AMERICA": "#00008B",
    "AFRICA": "#FF8000",
    "ASIA": "#FF0000",
    "RUSSIA": "#B03060",
    "AUSTRALIA-OCEANIA": "#FF69B4",
    "SOUTH-AMERICA": "#40E0D0",
    "ANTARCTICA": "#808080",
}
UNKNOWN_COLOUR = "#808080"
INSET_CONTINENTS = [c for c in CONTINENT_COLOURS if c != "ANTARCTICA"]
# Placeholder palette for the clade style until the user colour schemes (workstream 4) land.
PALETTE = [
    "#1b9e77",
    "#d95f02",
    "#7570b3",
    "#e7298a",
    "#66a61e",
    "#e6ab02",
    "#a6761d",
    "#1f78b4",
    "#b2df8a",
    "#fb9a99",
    "#cab2d6",
    "#6a3d9a",
    "#ff7f00",
]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


@dataclass
class Geometry:
    """Figure layout in figure units (1/72 in before the report scales the page).

    Defaults are the Sep 2026 report's H3 page (ae tal-draw), measured from the shipped PDF;
    a round sets the per-subtype values (H1's wider canvas, each tree's width, text sizes) in
    its config. Text sizes are in figure units too.
    """

    width: float = 700.952
    height: float = 1000.0
    top: float = 25.0
    bottom: float = 975.0
    tree_left: float = 22.0
    tree_right: float = 372.0
    centre_col: float = 0.0  # width of the centre-marks column; 0 = none
    ts_left: float = 382.0
    ts_slot: float = 7.5
    clade_gap: float = 11.4  # matrix's right edge -> first bracket column (+2)
    clade_slot: float = 15.0  # bracket column pitch
    clade_name_offset: float = 4.5  # bracket -> clade name baseline
    # Clear space between two names stacked in one bracket column. Too little, and a column of
    # names reads as one string (R5 review: two sibling sub-clades at 6); too much pushes a
    # name past the end of its small band (another tree's pair at 10).
    clade_name_gap: float = 6.0
    bracket_width: float = 1.0
    bars_gap: float = 16.3  # last bracket column -> first dash bar
    bar_width: float = 8.7
    bar_gap: float = 5.8
    row_stroke: float = 0.15  # matrix ticks and dash-bar rows (a row is thinner on big trees)
    # Per-kind overrides of row_stroke; None = row_stroke. The shipped pages draw the time-series
    # ticks and the dash-bar marks at different widths on some trees (09, 7 Dec 2026), so a round
    # can set each; the defaults keep today's single width.
    ts_stroke: float | None = None
    dash_stroke: float | None = None
    leader_stroke: float = 0.35  # aa-label leader lines
    branch_stroke: float = 0.5  # branch line width, as a fraction of the row height
    tick_start: float = 0.25  # matrix tick: where it starts in its month slot, and its length
    tick_length: float = 0.5
    month_gap: float = 1.5  # month labels end this far above the matrix (start below it)
    rule_colour: str = "#bebebe"  # separators between clade bands
    label_font: float = 9.5  # aa-substitution labels
    strain_font: float = 6.8
    clade_font: float = 10.0  # clade names beside the brackets (per clade: FigureSpec)
    month_font: float = 5.8  # month labels above and below the matrix
    legend_font: float = 6.1  # dash-bar legend
    title_font: float = 15.0
    inset_gap: float = 7.5  # continent inset: its lowest edge sits this far above the last row
    # Fixed scales, for figures compared side by side (e.g. a tree before and after pruning):
    # the branch length drawn across the tree's width, and the rows the page height holds.
    # None = fit this tree.
    x_max: float | None = None
    row_capacity: int | None = None
    # Shipped placements (R4 review, 18 Oct 2026); None keeps af's own rule.
    # Strain (vaccine) labels left-aligned at this x, in the margin where no substitution leader
    # runs (leaders always run right, to their node); None: right-aligned just left of the tree.
    strain_x: float | None = None
    # A margin strain label whose own row is taken moves off it in steps of this (None: the
    # label's height), so two strains on near rows sit this far apart.
    strain_step: float | None = None
    # Margin strain labels placed before the aa labels, which then keep off them. For a tree
    # whose strain labels sit at fixed (shipped) offsets: placed last, an automatic aa label
    # takes their spot and pushes them off their rows (R7, B/Vic).
    strains_first: bool = False
    # Pinned labels whose glyphs would print over another label or a strain label move the
    # least distance up or down that leaves this much clear space (figure units); None: pins
    # stay exactly where they are put. Each move is listed in the draw report (R7 review: two
    # pins printed over each other where af's nodes sit closer than the shipped tree's).
    pin_clearance: float | None = None
    # A stroke of the label's own colour round each aa label's glyphs, in points (0: none):
    # it thickens a light mono font's stems (TeX Gyre Cursor's 0.36 pt to the shipped Courier's
    # 0.60 at 0.25; Q259) and keeps the font's metrics, so placement is unchanged. Stroked
    # text is drawn as outlines, so an invisible copy keeps each label searchable.
    label_stroke: float = 0.0
    # label_stroke's value when the round's mono fallback draws the labels instead of its
    # preferred font (af.util.fonts.FontNames.mono_fallback): the fallback is the lighter font.
    label_stroke_fallback: float = 0.0
    # Pin clearing also moves a pin whose leader runs through another label's glyphs, or through
    # whose glyphs another label's leader runs (R8 review: a moved pin's leader along a label).
    pin_clear_leaders: bool = False
    # How far pin clearing may also move a pin sideways (figure units); the least distance
    # still wins. 0: up or down only (R9: af's node beside a pinned neighbour where the shipped
    # tree's was 7 points away, so no vertical move short of a cascade separates them).
    pin_clear_dx: float = 0.0
    # Where a pin that must move goes, it keeps this many label sizes between its rows and
    # another label's, if any move within reach does (else label_pitch): moved a stack's pitch
    # below another label, two labels read as one stack (R9, B/Vic). None: label_pitch.
    pin_clear_row_pitch: float | None = None
    # Two labels less than this apart side by side (figure units) on rows closer than a stacked
    # label's (label_pitch) read as one label line (R8 review): pin clearing moves a pin out of
    # it (glyph to glyph), and the placer adds label_beside_weight for boxes on overlapping rows
    # this close (None: the placer's own, 0). None: neither, and not counted.
    label_beside_gap: float | None = None
    label_beside_weight: float | None = None
    # A label placed by hand is checked glyph line to glyph line, as ae's ink rule (ae ed4a2ab;
    # Sarah Q306, Q307, 7 Nov 2026: boxes may overlap where the letters don't): its lines may sit
    # side by side or diagonally this many label sizes from another label's, and stacked one
    # stack's row gap (label_pitch - 0.72 sizes) apart; a leader is through a label within
    # hand_leader_pad sizes of a line. Pin clearing and the placer keep label_beside_gap.
    hand_side_gap: float = 0.08
    hand_leader_pad: float = 0.05
    # Where a label's leader ends: the node point (False), or the middle of the node's own
    # horizontal edge, as AD and ae draw (ae e614d5f, draw-tree.cc mid_x; the Sep 2026 shipped
    # pages). The candidates are searched about that point, so turning it on moves the
    # automatic labels; a pin's offset is still from the node point.
    leader_to_branch_middle: bool = False
    # Baseline pitch inside a multi-line substitution label, in label sizes. None: matplotlib's
    # linespacing 1.15, which for these fonts sets lines 0.93 sizes apart (R8 review: 21% tighter
    # than the shipped pages' 1.18).
    label_pitch: float | None = None
    # The continent inset's preferred corner (left x, bottom y): the clear spot nearest to it is
    # taken, never one over ink; None: the lowest, then leftmost clear spot. And its width.
    inset_left: float | None = None
    inset_bottom: float | None = None
    inset_width: float = 140.0
    # Dash-bar legend rows: the first row's bottom (None: 16 above the rows) and the row pitch.
    legend_bottom: float | None = None
    legend_pitch: float = 6.5
    # Where each bar's legend sits: "above" the bar, centred on it (ae's pages), or to its
    # "right", left-aligned legend_gap past its right edge (AD's H1 pages, whose one bar keeps
    # its legend beside it; Q574: centred above, that page ends 21 pt short of shipped's ink).
    legend_side: str = "above"
    legend_gap: float = 1.0
    # A fallback bar's labels (DashBar.fallback), as fractions of the tree band (bottom - top),
    # AD's own unit: the label size (AD takes its labels' scale, 0.005 on the shipped pages) and
    # the gap from the bar's right edge (AD's 0.002).
    bar_fallback_size: float = 0.005
    bar_fallback_gap: float = 0.002
    # No aa label starts left of this x. With margin strain labels, set it right of their
    # column, so the margin is theirs alone as shipped (R5 review: aa labels from x 3).
    label_left: float = 2.0
    # The label placer's weights (place.Weights) for this tree, where they differ from its
    # defaults (None keeps a default): a dense tree's labels sit beside their branches, over
    # thin leaf lines, only when ink costs less and leader length more (R6 review, H3).
    label_ink_weight: float | None = None
    label_length_weight: float | None = None
    label_flat_weight: float | None = None
    label_overlap_weight: float | None = None
    label_crossing_weight: float | None = None
    # Which automatic placer: af's own ("grid": place.py) or ae's, ported ("ae": placer_ae, angle
    # and length candidates searched over all labels at once, leaders to the middle of the
    # branch, ae's glyph rule between labels; Sarah, 7 Nov 2026). Under "ae", where af departs
    # from ae by a ruling, a switch: tree ink a veto ("veto", ae) or a cost per inked cell
    # ("soft", R6); ae's glyph rule between labels ("ink") or ae main's box rule ("main"), and
    # af's beside gap (R8 M3, 9 units) on top when placer_beside_gap is set. Hand pins keep af's
    # rules under either placer.
    placer: str = "grid"
    placer_tree_ink: str = "veto"
    placer_label_clash: str = "ink"
    placer_beside_gap: float | None = None
    # With placer_tree_ink "soft", the cost of each 0.76-unit grid cell of tree under a label's
    # padded box. Not label_ink_weight's scale: R10 H1 kept labels off the tree as well as the
    # grid placer does only from ~3e4 (09's sweep, 7 Nov 2026); below that the search trades a
    # label overlap for a label on the tree.
    placer_ink_weight: float = 100_000.0
    placer_seed: int = 2463534242
    # Under "ae": a glyph overlap counts this many of ae's conflicts (1: ae, where an overprint
    # weighs what a leader crossing does and R10 H1's crowded top took four), and labels pinned
    # by config (not by hand) move inside ae's search, within pin clearing's reach (sideways
    # pin_clear_dx, up or down 10, at placer_pin_move_cost a unit, sideways counting half),
    # instead of a pass after it (09, 9 Nov 2026). False: ae's fixed pins; pin clearing's pass
    # still runs after placement either way.
    placer_overlap_weight: int = 1
    placer_pins_move: bool = False
    placer_pin_move_cost: float = 100.0
    # Clade bracket arrowheads, in points (FancyArrowPatch head length and half-width), and
    # the largest share of its bracket a head may take (None: no cap); past it the head
    # shrinks, so a short bracket's two heads never meet (R6 review: a bow-tie on J.1.1).
    bracket_head_length: float = 5.76
    bracket_head_width: float = 1.44
    bracket_head_share: float | None = None
    # How far each bracket end is moved out, so the drawn tip lands on its band's edge:
    # matplotlib stops an arrowhead's tip short of its end point (about 1.2 points for these
    # heads at a 1-point line), which left adjacent brackets' tips 2 points apart where the
    # shipped pages' touch (R6 review). Scaled down with the head on a short bracket.
    bracket_tip_extend: float = 0.0
    # The arrowheads' outline width; None = bracket_width, drawn as one patch (today). A number
    # draws the shaft at bracket_width and the heads filled, outlined this wide (0 = fill only,
    # as the shipped pages draw them).
    bracket_head_stroke: float | None = None


@dataclass
class DashBar:
    """Amino acid at one position, one colour per residue; 'transparent' is not drawn.

    With ``fallback``, a residue the drawn rows have and ``colours`` does not name is drawn as
    AD's tal-draw draws it, not left out: in AD's distinct palette by its frequency rank, with a
    "<pos><residue>" label beside the bar (see ``fallback_residues``). The pages AD drew carry
    those labels, so a page matching one needs them; a page with nothing to fall back on is an
    error (design rule 1), so the switch cannot sit unused in a config.
    """

    pos: int
    colours: dict[str, str]
    legend: list[tuple[str, str]] = field(default_factory=list)  # (text, colour)
    fallback: bool = False

    def residue(self, aa: str | None) -> str:
        """The residue at pos, or "" where the sequence does not reach it."""
        return aa[self.pos - 1] if aa and len(aa) >= self.pos else ""

    def colour_of(self, aa: str | None) -> str | None:
        """The row's colour, or None where its residue has none (or its sequence is short)."""
        return self.colours.get(self.residue(aa))


# AD's distinct palette (acmacs-base color-distinct.cc, "Ana"): the colour tal-draw gives the
# n-th most frequent residue of a dash-bar-aa-at bar whose config does not colour it.
AD_DISTINCT = (
    "#03569b", "#e72f27", "#ffc808", "#a2b324", "#a5b8c7", "#049457", "#f1b066", "#742f32",
    "#9e806e", "#75ada9", "#675b2c", "#a020f0", "#8b8989", "#e9a390", "#dde8cf", "#00939f",
)  # fmt: skip


class DashBarFallbackError(ValueError):
    """A fallback residue past the end of AD's palette (AD reads past its array there)."""


@dataclass(frozen=True)
class Fallback:
    residue: str
    colour: str
    rank: int  # 1-based in AD's frequency order of every residue, X and short rows included


def fallback_residues(bar: DashBar, rows: Mapping[str, int]) -> list[Fallback]:
    """The residues ``bar`` draws by AD's fallback, from the drawn rows' residue counts.

    As tal-draw's DashBarAAAt::draw: residues are ordered by count, most first, ties in character
    order (its counter sorts fewer than 16 entries by insertion, which keeps them so), with a short
    row's blank first among letters. The palette index counts only real residues (not X, not
    blank); the label's rank counts every entry, because AD steps a label's offset for each one.
    """
    if not bar.fallback:
        return []
    order = sorted(rows, key=lambda k: (-rows[k], k or " "))
    out, colour_no = [], 0
    for rank, k in enumerate(order, start=1):
        if k in ("", "X"):
            continue
        if k not in bar.colours:
            if colour_no >= len(AD_DISTINCT):
                raise DashBarFallbackError(
                    f"position {bar.pos}: residue {k} is the {colour_no + 1}th by frequency, past "
                    f"AD's {len(AD_DISTINCT)} palette colours; colour it in the config"
                )
            out.append(Fallback(k, AD_DISTINCT[colour_no], rank))
        colour_no += 1
    return out


_AA_AT = re.compile(r"([1-9][0-9]*)([A-Z*-])")


class DashRuleError(ValueError):
    """A selector-bar rule that cannot be read: empty, or not "<position><residue>"."""


@dataclass(frozen=True)
class DashRule:
    """One colour of a selector bar: a row matches when its sequence has every listed residue
    (``("156N", "155G")``: N at 156 and G at 155), as AD's ``{"select": {"aa": [...]}}`` does."""

    aa: tuple[str, ...]
    colour: str

    def __post_init__(self) -> None:
        bad = [a for a in self.aa if not _AA_AT.fullmatch(a)]
        if not self.aa or bad or not self.colour:
            raise DashRuleError(
                f"dash-bar rule {list(self.aa)} -> {self.colour!r}: needs at least one "
                f'"<position><residue>" (e.g. "155E") and a colour; not readable: {bad}'
            )

    def matches(self, aa: str | None) -> bool:
        if not aa:
            return False
        for m in map(_AA_AT.fullmatch, self.aa):
            assert m is not None  # checked in __post_init__
            pos = int(m[1])
            if len(aa) < pos or aa[pos - 1] != m[2]:
                return False
        return True


@dataclass
class DashBarRules:
    """One bar coloured by several positions at once (the shipped H1 page's single 155/156
    bar). The rules are drawn in order, each over the ones before, as AD draws its dash bar;
    so a row shows the colour of the LAST rule it matches. 'transparent' is not drawn."""

    rules: list[DashRule]
    legend: list[tuple[str, str]] = field(default_factory=list)  # (text, colour)

    def winner(self, aa: str | None) -> int | None:
        """Index of the rule whose colour the row shows, or None if it matches none."""
        hit = [k for k, rule in enumerate(self.rules) if rule.matches(aa)]
        return hit[-1] if hit else None

    def colour_of(self, aa: str | None) -> str | None:
        k = self.winner(aa)
        return None if k is None else self.rules[k].colour


@dataclass
class FigureSpec:
    title: str
    tree: DrawTree
    layout: Layout
    selection: Selection
    hz: list[HzBand]
    timeseries: TimeSeries
    labels: list[AALabel]
    dash_bars: list[DashBar | DashBarRules] = field(default_factory=list)
    strains: list[tuple[str, str]] = field(default_factory=list)  # (leaf id, label text)
    marked_rows: np.ndarray | None = None  # centre-marked variant: bool per row
    marked_name: str = ""
    marked_colour: str = "#d62728"
    colour_by: str = "continent"  # or "clade": matrix and branches by lettered band
    clade_colours: dict[str, str] = field(default_factory=dict)
    geometry: Geometry = field(default_factory=Geometry)
    # Clade name -> label size, for clades drawn at other than ``geometry.clade_font`` (the
    # shipped H1 page draws the D sub-clades smaller). Every name must be a shown clade.
    clade_label_sizes: dict[str, float] = field(default_factory=dict)
    # Every drawn leaf's name as text at its row: too small to read (a row is ~0.01 pt on a big
    # tree) but searchable, so a reader can find a strain on the page. The Sep 2026 report's H1
    # and H3 tree pages carried the same layer.
    leaf_names: bool = False
    drawn_title: str | None = None  # drawn instead of ``title`` ("" = no title); see FigureConfig
    # Bracket text per clade where it differs from the name (FigureConfig.clade_display).
    clade_display: dict[str, str] = field(default_factory=dict)
    # Drawn in a round's figure fonts (FigureConfig.fonts, af.util.fonts): text uses the rc sans
    # and mono families. False: DejaVu Sans and DejaVu Sans Mono, as before the figure fonts.
    figure_fonts: bool = False
    # Strain label -> how far below its row it sits, in figure units (the shipped .tal's per
    # strain offsets: they set the labels' order where two strains are on near rows).
    strain_dy: dict[str, float] = field(default_factory=dict)
    # Label index (into ``labels``) -> (dx, dy, x_by): labels pinned by hand
    # (figure.LabelPin); the placer keeps them where they are and places the rest around them.
    label_pins: dict[int, tuple[float, float, str]] = field(default_factory=dict)
    # Pins placed in the label editor (LabelPin.hand): never moved by pin clearing; a clash it
    # would have moved them for raises HandLabelClash.
    label_hand: frozenset[int] = frozenset()
    # Clades whose name is written horizontally beside the bracket instead of along it (the
    # shipped H1 page writes the short D sub-clade names across). Every name must be a shown clade.
    clade_label_horizontal: frozenset[str] = frozenset()


@dataclass
class Drawn:
    """What the renderer drew, for I7 and the draw report."""

    placed: list  # place.Placed
    label_metrics: dict
    strains: list[dict]
    continents_not_in_legend: dict[str, int]  # value -> rows drawn grey for it
    leaf_names: int | None = None  # names written (None: layer off)
    inset: Box | None = None  # continent inset (x0, y0, x1, y1), figure units; None: clade key
    # Geometry.pin_clearance only: pinned labels moved to clear ({text, dy}), and labels whose
    # glyphs overlap another label's or a strain label's after placement
    pin_moves: list[dict] | None = None
    overprints: int | None = None
    # With hand pins: leaders that run through a label's glyphs where either is a hand label
    hand_leaders: list[str] | None = None
    # With the label editor: each label's node and box (figure units), as the editor reads them
    layout: list[dict] | None = None
    # Clade names written horizontally: each one's box, and the brackets or other clade names
    # its text runs across (a horizontal name is wider than its bracket column). None: none asked.
    clade_names_horizontal: list[dict] | None = None


class HandLabelClash(ValueError):
    """A label placed in the editor that pin clearing would have moved: its glyphs print over,
    or sit beside, another label or a strain label. A hand label is never moved, so the build
    stops and names it rather than draw the clash."""


class _Page:
    """Row and branch-length coordinates -> page points, shared by the panels."""

    def __init__(self, spec: FigureSpec) -> None:
        g, lay = spec.geometry, spec.layout
        self.g = g
        capacity = g.row_capacity or lay.n_rows
        if capacity < lay.n_rows:
            raise ValueError(f"row_capacity {capacity} < {lay.n_rows} rows to draw")
        self.row_h = (g.bottom - g.top) / capacity
        self.bottom = g.top + lay.n_rows * self.row_h  # where the drawn rows end
        self.tree_right = g.tree_right - g.centre_col
        xmax = g.x_max or float(np.nanmax(lay.node_x[lay.leaf_nodes])) or 1.0
        self.nx = g.tree_left + lay.node_x / xmax * (self.tree_right - g.tree_left)
        self.ny = g.top + (lay.node_y + 0.5) * self.row_h
        self.strokes: list[Box] = []  # the tree's exact stroke rects (placer "ae" only)
        self.inset: Box | None = None  # the continent inset's box, once drawn

    def row_y(self, rows: np.ndarray | int) -> np.ndarray:
        return self.g.top + (np.asarray(rows) + 0.5) * self.row_h

    def row_edge(self, row: int) -> float:
        return self.g.top + row * self.row_h

    @property
    def dash_width(self) -> float:
        """A row is far thinner than a printable line on a big tree; never go below the
        geometry's row stroke (ae draws 0.15 whatever the row count; AD's pages 0.1)."""
        return max(self.g.row_stroke, self.row_h)

    @property
    def ts_width(self) -> float:
        """The time-series tick width: ts_stroke where set, else as dash_width."""
        return self.dash_width if self.g.ts_stroke is None else max(self.g.ts_stroke, self.row_h)

    @property
    def bar_width(self) -> float:
        """The dash-bar mark width: dash_stroke where set, else as dash_width."""
        return (
            self.dash_width if self.g.dash_stroke is None else max(self.g.dash_stroke, self.row_h)
        )


def _families(spec: FigureSpec) -> tuple[str, str]:
    """(sans, mono) family names: the figure fonts' rc families, else DejaVu."""
    return ("sans-serif", "monospace") if spec.figure_fonts else ("DejaVu Sans", "DejaVu Sans Mono")


def _text_width(font: FontProperties):
    cache: dict[str, float] = {}

    def width(s: str) -> float:
        if s not in cache:
            cache[s] = TextPath((0, 0), s, prop=font).get_extents().width
        return cache[s]

    return width


def clade_colour_scheme(spec: FigureSpec) -> dict[str, str]:
    names = sorted({h.clade for h in spec.hz})
    return {c: spec.clade_colours.get(c, PALETTE[k % len(PALETTE)]) for k, c in enumerate(names)}


def continents_not_in_legend(spec: FigureSpec) -> dict[str, int]:
    """Rows whose continent the legend does not know, by value ("" = none): they draw grey,
    so a vocabulary mismatch upstream shows up as a count instead of silently."""
    out: dict[str, int] = {}
    for i in spec.layout.leaf_nodes:
        value = spec.tree.continent[i] or ""
        if value not in CONTINENT_COLOURS:
            out[value] = out.get(value, 0) + 1
    return out


def row_colours(spec: FigureSpec) -> np.ndarray:
    """Colour per row for the matrix: by continent, or by lettered clade band."""
    t, lay = spec.tree, spec.layout
    if spec.colour_by == "clade":
        scheme = clade_colour_scheme(spec)
        out = np.full(lay.n_rows, "#bdbdbd", dtype=object)
        for h in spec.hz:
            out[h.first : h.last + 1] = scheme[h.clade]
        return out
    if spec.colour_by != "continent":
        raise ValueError(f"unknown colour_by {spec.colour_by!r}")
    return np.array(
        [CONTINENT_COLOURS.get(t.continent[i] or "", UNKNOWN_COLOUR) for i in lay.leaf_nodes],
        dtype=object,
    )


def _draw_tree(ax: Axes, spec: FigureSpec, pg: _Page, grid: Grid, colours: np.ndarray) -> None:
    t, lay = spec.tree, spec.layout
    segs, seg_rows = [], []
    for i in range(len(t)):
        if lay.first_row[i] < 0:
            continue
        rows = (int(lay.first_row[i]), int(lay.last_row[i]))
        p = t.parent[i]
        if p >= 0:
            segs.append(((pg.nx[p], pg.ny[i]), (pg.nx[i], pg.ny[i])))
            seg_rows.append(rows)
        drawn = [c for c in t.children[i] if lay.first_row[c] >= 0]
        if len(drawn) > 1:
            segs.append(((pg.nx[i], pg.ny[drawn[0]]), (pg.nx[i], pg.ny[drawn[-1]])))
            seg_rows.append(rows)
    if spec.colour_by == "clade":
        seg_colours = [colours[a] if colours[a] == colours[b] else "black" for a, b in seg_rows]
    else:
        seg_colours = ["black"] * len(segs)
    # Hairlines in proportion to the row height, as on the shipped pages (0.005 units on a
    # 100,000-leaf tree): a fixed width painted big trees solid black.
    width = min(spec.geometry.branch_stroke * pg.row_h, 0.5)  # small trees: a normal line
    ax.add_collection(LineCollection(segs, colors=seg_colours, linewidths=width))
    if spec.geometry.placer == "ae":  # ae keeps labels off the exact strokes, not a raster
        hw = width / 2
        pg.strokes = [
            (min(x0, x1), y0 - hw, max(x0, x1), y0 + hw)
            if y0 == y1
            else (x0 - hw, min(y0, y1), x0 + hw, max(y0, y1))
            for (x0, y0), (x1, y1) in segs
        ]
    for (x0, y0), (x1, y1) in segs:
        if y0 == y1:
            grid.add_hline(x0, x1, y0)
        else:
            grid.add_vline(x0, y0, y1)


def _draw_marks(ax: Axes, spec: FigureSpec, pg: _Page) -> None:
    if spec.marked_rows is None:
        return
    g, lay = pg.g, spec.layout
    rows = np.flatnonzero(spec.marked_rows)
    ys = pg.row_y(rows)
    ax.scatter(pg.nx[lay.leaf_nodes[rows]], ys, s=1.2, c=spec.marked_colour, linewidths=0, zorder=5)
    x0 = pg.tree_right + 3
    ax.add_collection(
        LineCollection(
            [((x0, y), (x0 + g.centre_col - 5, y)) for y in ys],
            colors=spec.marked_colour,
            linewidths=max(0.3, pg.row_h),
        )
    )
    ax.text(
        x0 + (g.centre_col - 5) / 2,
        g.top - 3,
        spec.marked_name,
        rotation=90,
        ha="center",
        va="bottom",
        fontsize=6,
        color=spec.marked_colour,
    )


def _draw_matrix(ax: Axes, spec: FigureSpec, pg: _Page, colours: np.ndarray) -> float:
    g, ts = pg.g, spec.timeseries
    right = g.ts_left + len(ts.months) * g.ts_slot
    for k in range(len(ts.months) + 1):
        x = g.ts_left + k * g.ts_slot
        ax.plot([x, x], [g.top, pg.bottom], color="black", lw=0.5)
    for k, (y, m) in enumerate(ts.months):
        x = g.ts_left + (k + 0.5) * g.ts_slot
        text = f"{MONTHS[m - 1]} {y % 100:02d}"
        # Rotated to read downwards: the top label ends just above the matrix, the bottom one
        # starts just below it, each centred in its slot, clear of the slot's lines.
        for yy, ha in ((g.top - g.month_gap, "right"), (pg.bottom + g.month_gap, "left")):
            ax.text(
                x,
                yy,
                text,
                rotation=-90,
                ha=ha,
                va="center",
                fontsize=g.month_font,
                rotation_mode="anchor",
            )
    rows = np.flatnonzero(ts.in_window)
    x0 = g.ts_left + (ts.column[rows] + g.tick_start) * g.ts_slot
    ys = pg.row_y(rows)
    segs = [((a, y), (a + g.tick_length * g.ts_slot, y)) for a, y in zip(x0, ys, strict=True)]
    ax.add_collection(LineCollection(segs, colors=list(colours[rows]), linewidths=pg.ts_width))
    return right


def _draw_brackets(
    ax: Axes, spec: FigureSpec, pg: _Page, left: float
) -> tuple[dict[int, float], list[dict] | None]:
    """One double-headed arrow per band, filled heads touching the band's edges (the shipped
    style: 5.76 x 2.88 units). Returns, per band-edge row, the x of the outermost bracket that
    ends there, so the separator rule at that row can stop at it; and the horizontal clade
    names' report (:func:`_horizontal_name_report`), None when no name is horizontal."""
    g, sel = pg.g, spec.selection
    names: list[tuple[float, float, str]] = []
    brackets: list[tuple[str, float, float, float]] = []  # (clade, x, y0, y1)
    edges: dict[int, float] = {}
    style = ArrowStyle("<|-|>", head_length=g.bracket_head_length, head_width=g.bracket_head_width)
    for cs in sel.shown:
        x = left + sel.slots[cs.clade] * g.clade_slot + 2
        for b in cs.bands:
            y0, y1 = pg.row_edge(b.first), pg.row_edge(b.last + 1)
            scale = _head_scale(g, y1 - y0)
            tip = g.bracket_tip_extend * scale
            head_lw = g.bracket_width if g.bracket_head_stroke is None else g.bracket_head_stroke
            if g.bracket_head_stroke is not None:  # the shaft at the bracket's width, heads apart
                ax.plot(
                    [x, x],
                    [y1 + tip, y0 - tip],
                    color="black",
                    lw=g.bracket_width,
                    solid_capstyle="butt",
                )
            ax.add_patch(
                FancyArrowPatch(
                    (x, y1 + tip),
                    (x, y0 - tip),
                    arrowstyle=style,
                    mutation_scale=scale,
                    lw=head_lw,
                    color="black",
                    shrinkA=0,
                    shrinkB=0,
                )
            )
            for r in (b.first, b.last + 1):
                edges[r] = max(edges.get(r, x), x)
            names.append((x + g.clade_name_offset, (y0 + y1) / 2, cs.clade))
            brackets.append((cs.clade, x, y0, y1))
    boxes = _place_clade_names(
        ax,
        names,
        g.clade_font,
        spec.clade_label_sizes,
        spec.clade_display,
        g.clade_name_gap,
        spec.clade_label_horizontal,
    )
    if not spec.clade_label_horizontal:
        return edges, None
    return edges, _horizontal_name_report(boxes, brackets, spec.clade_label_horizontal)


def _horizontal_name_report(
    boxes: Sequence[tuple[str, Box]],
    brackets: Sequence[tuple[str, float, float, float]],
    horizontal: frozenset[str],
) -> list[dict]:
    """Per horizontal clade name: its box and what its text runs across. A name written across
    is wider than the column pitch, so it can reach the next bracket or that bracket's name;
    the report names each such crossing (rule 1: counted, never silent)."""

    def meets(a: Box, b: Box) -> bool:
        return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

    out = []
    for clade, box in boxes:
        if clade not in horizontal:
            continue
        lines = sorted(
            {c for c, x, y0, y1 in brackets if c != clade and meets(box, (x, y0, x, y1))}
        )
        texts = sorted({c for c, b in boxes if c != clade and meets(box, b)})
        # the room left between the text's end and the next bracket line beside it (its centre
        # line: the drawn line is half its width nearer); None when no bracket is to its right
        right = [
            x - box[2]
            for c, x, y0, y1 in brackets
            if c != clade and x >= box[2] and box[1] < y1 and y0 < box[3]
        ]
        out.append(
            {
                "clade": clade,
                "box": [round(v, 2) for v in box],
                "crosses_brackets": lines,
                "crosses_names": texts,
                "gap_to_next_bracket": round(min(right), 2) if right else None,
            }
        )
    return sorted(out, key=lambda r: r["clade"])


def _head_scale(g: Geometry, span: float) -> float:
    """1, or less where the bracket is too short for two whole heads (bracket_head_share)."""
    if g.bracket_head_share is None or g.bracket_head_length <= g.bracket_head_share * span:
        return 1
    return g.bracket_head_share * span / g.bracket_head_length


def _place_clade_names(
    ax: Axes,
    names: list[tuple[float, float, str]],
    size: float,
    sizes: Mapping[str, float] | None = None,
    display: Mapping[str, str] | None = None,
    gap: float = 6.0,
    horizontal: frozenset[str] = frozenset(),
) -> list[tuple[str, Box]]:
    """Write each clade's name beside its bracket, centred on the band; return each name's
    glyph box (figure units).

    A name runs down the page along its bracket, or, for a clade in ``horizontal``, across
    it from the same left edge (the shipped H1 page writes the short D sub-clade names
    across). Two small bands next to each other in one column would print their names on top
    of each other; such names are nudged along the column only, ``gap`` apart, as near their
    bands' middles as they can be (:func:`_nudge`). No leader: Q584, Sarah, 9 Dec 2026, "shouldn't
    have a diagonal line to clade name ... just nudge them vertically" (the shipped pages draw
    none). Along the page a name's extent is its width; across, its height.
    """
    sizes, display = sizes or {}, display or {}
    fonts = {s: FontProperties(size=s) for s in {size, *sizes.values()}}
    boxes: list[tuple[str, Box]] = []
    laid: list[tuple[float, float, str, float, Any]] = []  # x, mid, clade, half extent, glyph box
    for x, mid, clade in sorted(names, key=lambda t: (t[0], t[1])):
        text_size = sizes.get(clade, size)
        ext = TextPath((0, 0), display.get(clade, clade), prop=fonts[text_size]).get_extents()
        half = (ext.y1 - ext.y0) / 2 if clade in horizontal else ext.width / 2
        laid.append((x, mid, clade, half, ext))
    centres: dict[int, float] = {}  # by position in laid: a clade with two bands has two names
    for col in sorted({x for x, *_ in laid}):
        column = [
            (mid, half + gap / 2, k) for k, (x, mid, _, half, _) in enumerate(laid) if x == col
        ]
        centres.update(_nudge(column))
    for k, (x, _, clade, _, ext) in enumerate(laid):
        text_size = sizes.get(clade, size)
        text = display.get(clade, clade)
        across = clade in horizontal
        centre = centres[k]
        if across:
            # y runs down the page: glyphs rise above the baseline, so the baseline sits below
            # the band's middle by the glyphs' own centre height
            base = centre + (ext.y0 + ext.y1) / 2
            ax.text(x, base, text, ha="left", va="baseline", fontsize=text_size)
            box = (x + ext.x0, base - ext.y1, x + ext.x1, base - ext.y0)
        else:
            ax.text(
                x,
                centre,
                text,
                rotation=-90,
                ha="center",
                va="baseline",
                fontsize=text_size,
                rotation_mode="anchor",
            )
            # turned a quarter clockwise: the glyphs' height lies along x, right of the baseline
            box = (x + ext.y0, centre - ext.width / 2, x + ext.y1, centre + ext.width / 2)
        boxes.append((clade, box))
    return boxes


def _nudge(column: Sequence[tuple[float, float, int]]) -> dict[int, float]:
    """Centres for one column's names, from (band middle, half extent plus half the gap, id)
    sorted by middle. Each name sits on its band's middle unless it would overlap a neighbour;
    a run of touching names is stacked edge to edge at the offset that moves its names least
    (least squares), so names spread up as well as down and each stays beside its band, not
    below the whole crowd (pool adjacent violators: runs merge until none overlap)."""
    runs: list[tuple[float, float, list[tuple[float, float, int]]]] = []  # (top, height, names)
    for mid, clear, key in column:
        runs.append((mid - clear, 2 * clear, [(mid, clear, key)]))
        while len(runs) > 1 and runs[-2][0] + runs[-2][1] > runs[-1][0] + 1e-9:
            _, _, upper = runs.pop(-2)
            _, _, lower = runs.pop()
            members = upper + lower
            # top at which the stacked members' centres sit nearest their middles (least squares)
            offsets, height = [], 0.0
            for _, c, _ in members:
                offsets.append(height + c)
                height += 2 * c
            top = sum(m - o for (m, _, _), o in zip(members, offsets, strict=True)) / len(members)
            runs.append((top, height, members))
    out: dict[int, float] = {}
    for top, _, members in runs:
        y = top
        for _, c, key in members:
            out[key] = y + c
            y += 2 * c
    return out


def _draw_hz_rules(
    ax: Axes, spec: FigureSpec, pg: _Page, matrix_right: float, edges: Mapping[int, float]
) -> None:
    """A rule across the matrix at every band edge; where a clade bracket ends at that row the
    rule carries on to that bracket and stops there, as on the shipped pages."""
    g = pg.g
    rows = sorted({h.first for h in spec.hz} | {h.last + 1 for h in spec.hz} | set(edges))
    for r in rows:
        if 0 < r < spec.layout.n_rows:
            y = pg.row_edge(r)
            ax.plot([g.ts_left, edges.get(r, matrix_right)], [y, y], color=g.rule_colour, lw=0.5)


def _draw_dash_bars(ax: Axes, spec: FigureSpec, pg: _Page, left: float) -> None:
    """As many bars as configured, narrowed to fit the width left on the page."""
    if not spec.dash_bars:
        return
    g = pg.g
    pitch = min(g.bar_width + g.bar_gap, (g.width - 6 - left) / len(spec.dash_bars))
    width = pitch * g.bar_width / (g.bar_width + g.bar_gap)
    t, lay = spec.tree, spec.layout
    x = left
    for bar in spec.dash_bars:
        segs, cols = [], []
        fallback: list[Fallback] = []
        if isinstance(bar, DashBar) and bar.fallback:
            rows: dict[str, int] = {}
            for i in lay.leaf_nodes:
                res = bar.residue(t.aa[i])
                rows[res] = rows.get(res, 0) + 1
            fallback = fallback_residues(bar, rows)
        extra = {f.residue: f.colour for f in fallback}
        for r, i in enumerate(lay.leaf_nodes):
            colour = bar.colour_of(t.aa[i])
            if colour is None and extra and isinstance(bar, DashBar):
                colour = extra.get(bar.residue(t.aa[i]))
            if colour is None or colour == "transparent":
                continue
            y = float(pg.row_y(r))
            segs.append(((x, y), (x + width, y)))
            cols.append(colour)
        ax.add_collection(LineCollection(segs, colors=cols, linewidths=pg.bar_width))
        first = g.top - 16 if g.legend_bottom is None else g.legend_bottom
        beside = _choice(g.legend_side, ("above", "right"), "legend_side") == "right"
        for k, (text, colour) in enumerate(bar.legend):
            ax.text(
                x + width + g.legend_gap if beside else x + width / 2,
                first + k * g.legend_pitch,
                text,
                color=colour,
                fontsize=g.legend_font,
                ha="left" if beside else "center",
                va="bottom",
            )
        _draw_fallback_labels(
            ax, g, bar.pos if isinstance(bar, DashBar) else 0, fallback, x + width
        )
        x += pitch


def _draw_fallback_labels(
    ax: Axes, g: Geometry, pos: int, fallback: Sequence[Fallback], right: float
) -> None:
    """AD's labels for a bar's fallback residues, beside it, stacked down from the tree's top.

    As tal-draw: a label of size s (a fraction of the tree band) sits gap past the bar's right edge,
    its ink top rank * s below the band's top, so the stack keeps AD's slots for the residues that
    have a configured label too.
    """
    band = g.bottom - g.top
    size = g.bar_fallback_size * band
    for f in fallback:
        ax.text(
            right + g.bar_fallback_gap * band,
            g.top + f.rank * size,
            f"{pos}{f.residue}",
            color=f.colour,
            fontsize=size,
            ha="left",
            va="top",
        )


def _draw_strains(
    ax: Axes, spec: FigureSpec, pg: _Page, grid: Grid, placed: Sequence[Placed] = ()
) -> tuple[list[Box], list[dict]]:
    """Strain labels right-aligned just left of the tree ink on their row, never overlapping."""
    g, t, lay = pg.g, spec.tree, spec.layout
    font = FontProperties(family=_families(spec)[0], size=g.strain_font)
    width = _text_width(font)
    row_of = {t.leaf_id[i]: r for r, i in enumerate(lay.leaf_nodes)}
    boxes: list[Box] = []
    report = []
    for leaf_id, text in spec.strains:
        r = row_of.get(leaf_id)
        if r is None:
            report.append({"leaf": leaf_id, "text": text, "drawn": False})
            continue
        y = float(pg.row_y(r)) + spec.strain_dy.get(leaf_id, 0.0)
        if g.strain_x is not None:
            at = _margin_strain_box(
                g.strain_x, y, width(text), g.strain_font * 1.1, boxes, grid, placed, g.strain_step
            )
            ax.text(at[0], (at[1] + at[3]) / 2, text, ha="left", va="center", fontproperties=font)
            boxes.append(at)
            report.append({"leaf": leaf_id, "text": text, "drawn": True, "row": int(r)})
            continue
        near = grid.ink[max(0, int(y) - 3) : int(y) + 4, : int(pg.tree_right)].any(axis=0)
        cols = np.flatnonzero(near)
        x_right = max(
            float(cols.min() - 3) if len(cols) else pg.nx[lay.leaf_nodes[r]] - 3, 2 + width(text)
        )
        h = g.strain_font * 1.1
        box: Box = (x_right - width(text), y - h / 2, x_right, y + h / 2)
        for dy in (0, -h, h, -2 * h, 2 * h, -3 * h, 3 * h):
            box = (x_right - width(text), y + dy - h / 2, x_right, y + dy + h / 2)
            while grid.cost(box) and box[0] > 2:  # slide left off the tree lines
                box = (box[0] - 2, box[1], box[2] - 2, box[3])
            x_right = box[2]
            if not any(
                min(box[2], o[2]) > max(box[0], o[0]) and min(box[3], o[3]) > max(box[1], o[1])
                for o in boxes
            ):
                break
        ax.text(box[2], (box[1] + box[3]) / 2, text, ha="right", va="center", fontproperties=font)
        boxes.append(box)
        report.append({"leaf": leaf_id, "text": text, "drawn": True, "row": int(r)})
    missing = [s["leaf"] for s in report if not s["drawn"]]
    if missing:
        raise ValueError(f"{len(missing)} strain label(s) name no drawn leaf: {missing[:5]}")
    return boxes, report


def _margin_strain_box(
    x: float,
    y: float,
    w: float,
    h: float,
    boxes: list[Box],
    grid: Grid,
    placed: Sequence[Placed] = (),
    step: float | None = None,
) -> Box:
    """A strain label in the left margin at ``x``: on its row, or the nearest offset (in
    ``step``s, default ``h``) that overlaps no other strain label, no ink, no placed aa label
    and no aa leader. Off a row another strain label sits on, it moves away from that label
    first, so the labels keep their rows' order. Placed after the aa labels, so they keep the
    spots they would have had (R4 review: margin labels placed first pushed aa labels into each
    other's leaders). None clear is an error, not an overlap."""

    def hits(box: Box, others: Iterable[Box]) -> bool:
        return any(
            min(box[2], o[2]) > max(box[0], o[0]) and min(box[3], o[3]) > max(box[1], o[1])
            for o in others
        )

    on_row = [o for o in boxes if hits((x, y - h / 2, x + w, y + h / 2), [o])]
    away = 1 if any((o[1] + o[3]) / 2 <= y for o in on_row) else -1  # down if one is above
    for k in range(13):
        dy = (k + 1) // 2 * (h if step is None else step) * (away if k % 2 == 1 else -away)
        box: Box = (x, y + dy - h / 2, x + w, y + dy + h / 2)
        clear = not hits(box, [*boxes, *(p.box for p in placed)])
        crossed = any(segment_hits_box(leader_end(p.box), p.anchor, box) for p in placed)
        if clear and not crossed and not grid.cost(box):
            return box
    raise ValueError(f"no clear margin space for a strain label at x {x}, y {y:.0f}")


def _draw_leaf_names(ax: Axes, spec: FigureSpec, pg: _Page) -> int:
    """One text per drawn row, "<name> <leaf id>" (names repeat across passages; the id makes
    each search hit one leaf), left-aligned just right of the leaf's tip at the row's height.

    Fully transparent: matplotlib cannot write text under 1 pt (FreeType), and 1 pt names on
    rows ~0.01 pt apart paint the tree over (7.6% of an H1 page's pixels changed). Transparent
    text is still found by a viewer's search, which highlights the row. Drawn last and kept out
    of the ink grid: it must not move any visible label."""
    t, lay = spec.tree, spec.layout
    for r, i in enumerate(lay.leaf_nodes):
        ax.text(
            float(pg.nx[i]) + 0.5,
            float(pg.row_y(r)),
            f"{t.name[i]} {t.leaf_id[i]}",
            fontsize=1.0,
            family=_families(spec)[0],
            alpha=0.0,
            ha="left",
            va="center",
        )
    return len(lay.leaf_nodes)


def _draw_labels(ax: Axes, spec: FigureSpec, pg: _Page, grid: Grid, obstacles: list[Box]):
    g = pg.g
    font = FontProperties(family=_families(spec)[1], size=g.label_font)
    for o in obstacles:
        grid.add_box(o)
    items = [(lab.node, "\n".join(lab.subs), _tether(spec, pg, lab.node)) for lab in spec.labels]
    # The candidate offsets were tuned for 6.8-unit labels; bigger labels also get the same
    # search in proportion (the tuned offsets stay, so a label near the margin keeps its
    # tight positions).
    k = max(1.0, g.label_font / 6.8)
    base = Search()
    search = Search(
        dxs=sorted({*base.dxs, *(d * k for d in base.dxs)}),
        dys=sorted({*base.dys, *(d * k for d in base.dys)}, key=lambda d: (abs(d), d)),
        left=g.label_left,
        top=g.top - 4,
        bottom=pg.bottom + 2,
    )
    width, line_height = _text_width(font), g.label_font * 1.2
    fixed = {k: _pinned_box(spec, pg, k, width, line_height) for k in spec.label_pins}
    hand = {k for k in fixed if k in spec.label_hand}
    moves = None
    if g.pin_clearance is not None:
        anchors = {k: _tether(spec, pg, spec.labels[k].node) for k in fixed}
        fixed, moves = _clear_pins(spec, fixed, obstacles, width, g, anchors, hand)
    ae_report = None
    if g.placer == "ae":
        placed, ae_report = _place_ae(spec, pg, font, width, line_height, fixed, hand, obstacles)
        if moves is not None:  # pins ae's search moved, listed as pin clearing lists its own
            moves += [_move_row(m["text"], (m["dx"], m["dy"])) for m in ae_report["pins_moved"]]
    elif g.placer == "grid":
        placed = place_labels(
            items, grid, width, line_height, search=search, weights=_weights(g), fixed=fixed or None
        )
    else:
        raise ValueError(f"unknown placer {g.placer!r}: 'grid' or 'ae'")
    if g.pin_clearance is not None and moves is not None:
        movable = {fixed[k] for k in fixed if k not in hand}
        held = {fixed[k] for k in hand}
        placed = _clear_pins_after(placed, movable, obstacles, width, g, moves, held)
    if hand:
        clashes = hand_clashes(placed, {fixed[k] for k in hand}, obstacles, width, g)
        if clashes:
            raise HandLabelClash(
                f"{len(clashes)} label(s) placed by hand clash, and are not moved:\n  "
                + "\n  ".join(clashes)
            )
    for p in placed:
        x0, y0, x1, y1 = p.box
        for y, text in _label_lines(p.text, (y0 + y1) / 2, g):
            shown = ax.text(
                x1 - 1,
                y,
                text,
                ha="right",
                va="center",
                fontproperties=font,
                color="#4d4d4d",
                linespacing=1.15,
            )
            if g.label_stroke:
                shown.set_path_effects([withStroke(linewidth=g.label_stroke, foreground="#4d4d4d")])
                ax.text(
                    x1 - 1,
                    y,
                    text,
                    ha="right",
                    va="center",
                    fontproperties=font,
                    alpha=0.0,
                    linespacing=1.15,
                )
        if g.placer == "ae":
            seg = _ae_leader(p, font, g)
            if seg is not None:
                ax.plot(
                    [seg[0][0], seg[1][0]],
                    [seg[0][1], seg[1][1]],
                    color="#4d4d4d",
                    lw=g.leader_stroke,
                )
            continue
        (ex, ey), _ = _leader(p.box, p.text, p.anchor, width, g)
        ax.plot([ex, p.anchor[0]], [ey, p.anchor[1]], color="#4d4d4d", lw=g.leader_stroke)
    metrics = placement_metrics(placed, grid)
    if g.label_beside_gap is not None:
        metrics |= glyph_metrics(placed, width, g)
    if ae_report is not None:
        metrics["ae"] = ae_report
    return placed, metrics, moves


# ---- the ae placer (Geometry.placer = "ae"; placer_ae) -----------------------------------------
# af's boxes are the placer's: the text plus a unit left and right, 1.2 sizes a line plus a unit
# tall, the text drawn right-aligned a unit in. ae's are the text's own: the pen advance wide,
# 1.18 sizes a line. Both are centred on the same line block and end their text at the same x,
# so a label converts both ways and the editor, pin clearing and the hand checks are unchanged.


def _ae_advance(font: FontProperties) -> Callable[[str], float]:
    """A line's pen advance in the label font: ae sizes labels by it, not by the ink (ae
    95d65dd: the ink extent under-measures a mono line)."""
    # get_font hands back matplotlib's shared, cached FT2Font, which TextPath (_text_width) and
    # the renderer resize too (TextPath to 100 pt): size it again on every measure, or an
    # advance taken after any of them is read at their size, not the label's.
    ft = font_manager.get_font(font_manager.findfont(font))
    size = font.get_size_in_points()
    cache: dict[str, float] = {}

    def advance(s: str) -> float:
        if s not in cache:
            ft.set_size(size, 72)
            cache[s] = sum(ft.load_char(ord(c)).linearHoriAdvance for c in s) / 65536
        return cache[s]

    return advance


def _ae_box(box: Box, lines: Sequence[str], advance: Callable[[str], float], fs: float) -> Box:
    x1, cy = box[2] - 1, (box[1] + box[3]) / 2
    tw, th = max(advance(t) for t in lines), len(lines) * 1.18 * fs
    return (x1 - tw, cy - th / 2, x1, cy + th / 2)


def _af_box(
    box: Box, lines: Sequence[str], width: Callable[[str], float], line_height: float
) -> Box:
    x1, cy = box[2] + 1, (box[1] + box[3]) / 2
    bw, bh = max(width(t) for t in lines) + 2, line_height * len(lines) + 1
    return (x1 - bw, cy - bh / 2, x1, cy + bh / 2)


def _ae_end(spec: FigureSpec, pg: _Page, node: int) -> Point:
    """ae ends every leader at the middle of the node's own horizontal edge (mid_x)."""
    x, y = float(pg.nx[node]), float(pg.ny[node])
    parent = spec.tree.parent[node]
    return ((float(pg.nx[parent]) + x) / 2 if parent >= 0 else x, y)


def _place_ae(
    spec: FigureSpec,
    pg: _Page,
    font: FontProperties,
    width: Callable[[str], float],
    line_height: float,
    fixed: Mapping[int, Box],
    hand: set[int],
    obstacles: Sequence[Box],
) -> tuple[list[Placed], dict]:
    from .placer_ae.run import place
    from .placer_ae.scene import Label, Options, Scene, Schedule

    g = pg.g
    advance = _ae_advance(font)
    labels = []
    for k, lab in enumerate(spec.labels):
        lines = tuple(lab.subs)
        node = (float(pg.nx[lab.node]), float(pg.ny[lab.node]))
        pinned = _ae_box(fixed[k], lines, advance, g.label_font) if k in fixed else None
        labels.append(
            Label(
                lab.node,
                "\n".join(lines),
                lines,
                tuple(advance(t) for t in lines),
                g.label_font,
                node,
                _ae_end(spec, pg, lab.node),
                pinned,
                k in hand,
            )
        )
    scene = Scene(
        labels=tuple(labels),
        strokes=tuple(pg.strokes),
        obstacles=tuple(obstacles) + ((pg.inset,) if pg.inset is not None else ()),
        band=(g.label_left, g.top - 4, pg.tree_right, pg.bottom + 2),
        height=g.height,
        mrca_fs=g.label_font,
    )
    # The grid placer's per-tree weights (R6) have no ae counterpart on ae's scale, and are
    # named in the report, not used: ae's shape model replaces length and flat, its conflicts
    # are hard where af's crossing weight was a cost, its soft penetration is not af's overlap
    # area, af's beside rule is placer_beside_gap and its ink weight placer_ink_weight.
    unused = {
        "label_ink_weight": g.label_ink_weight,
        "label_length_weight": g.label_length_weight,
        "label_flat_weight": g.label_flat_weight,
        "label_overlap_weight": g.label_overlap_weight,
        "label_crossing_weight": g.label_crossing_weight,
        "label_beside_weight": g.label_beside_weight,
        "label_beside_gap": g.label_beside_gap,
    }
    opts = Options(
        tree_ink=_choice(g.placer_tree_ink, ("veto", "soft"), "placer_tree_ink"),
        soft_ink_weight=g.placer_ink_weight,
        label_clash=_choice(g.placer_label_clash, ("ink", "main"), "placer_label_clash"),
        beside_gap=g.placer_beside_gap,
        overlap_weight=g.placer_overlap_weight,
        pin_moves=_ae_pin_moves(g),
        pin_move_cost=g.placer_pin_move_cost,
        schedule=Schedule(seed=g.placer_seed),
    )
    result = place(scene, opts)
    result.report["pins_moved"] = [
        {
            "text": " ".join(lab.lines),
            "dx": round(box[0] - lab.pinned[0], 2),
            "dy": round(box[1] - lab.pinned[1], 2),
        }
        for lab, box, _ in result.placed
        if lab.pinned is not None and box[:2] != lab.pinned[:2]
    ]
    result.report["grid_weights_not_used"] = sorted(k for k, v in unused.items() if v is not None)
    result.report["options"] = {
        "tree_ink": opts.tree_ink,
        "soft_ink_weight": opts.soft_ink_weight,
        "label_clash": opts.label_clash,
        "beside_gap": opts.beside_gap,
        "overlap_weight": opts.overlap_weight,
        "pins_move": bool(opts.pin_moves),
        "pin_move_cost": opts.pin_move_cost,
        "seed": opts.schedule.seed,
    }
    placed = [
        Placed(lab.key, lab.text, lab.end, _af_box(box, lab.lines, width, line_height), cost)
        for (lab, box, _), cost in zip(result.placed, result.base, strict=True)
    ]
    placed.sort(key=lambda p: (p.anchor[1], p.key))  # as the grid placer returns them
    return placed, result.report


def _ae_pin_moves(g: Geometry) -> tuple[tuple[float, float], ...]:
    """placer_pins_move's tries: pin clearing's reach (sideways pin_clear_dx, up or down 10
    units) on a coarser lattice than its own (2 units across, 1 up and down: 21 rows of up to
    17), so each pin brings a few hundred candidates, not 13,000. Empty: pins fixed."""
    if not g.placer_pins_move:
        return ()
    n = int(g.pin_clear_dx // 2)
    return tuple((2.0 * i, float(j)) for i in range(-n, n + 1) for j in range(-10, 11))


def _choice(value: str, allowed: tuple[str, ...], name: str) -> Any:
    """A placer switch's value, refused unless it is one of ``allowed`` (rule 1)."""
    if value not in allowed:
        raise ValueError(f"{name} {value!r}: one of {', '.join(allowed)}")
    return value


def _ae_leader(p: Placed, font: FontProperties, g: Geometry) -> tuple[Point, Point] | None:
    """ae's drawn leader for a placed label: from where it attaches (its text's end, or the
    middle of its nearer cap edge when it is over its branch) to the branch, a little short of
    the text; none when the two are within 0.4 sizes."""
    from .placer_ae.geometry import attach_pt
    from .placer_ae.measure import drawn_leader
    from .placer_ae.scene import Label

    lines = tuple(p.text.split("\n"))
    advance = _ae_advance(font)
    box = _ae_box(p.box, lines, advance, g.label_font)
    lws = tuple(advance(t) for t in lines)
    lab = Label(p.key, p.text, lines, lws, g.label_font, p.anchor, p.anchor)
    return drawn_leader(lab, attach_pt(p.anchor, g.label_font, box))


def glyph_metrics(placed: Sequence[Placed], width: Callable[[str], float], g: Geometry) -> dict:
    """What a reader sees, glyph to glyph (placement_metrics counts the placer's padded boxes):
    pairs of labels side by side on rows closer than a stack's (``label_beside_gap``), and
    leaders that run through another label's glyphs (R8 review: rowpairs, strike-throughs)."""
    assert g.label_beside_gap is not None
    glyphs = [_glyph_box(p.box, p.text, width, g) for p in placed]
    leaders = [_leader(p.box, p.text, p.anchor, width, g) for p in placed]
    n_beside = n_through = 0
    for i, a in enumerate(glyphs):
        for b in glyphs[i + 1 :]:
            n_beside += _hits(a, b, g.label_beside_gap, _row_gap(g)) and not _hits(a, b, 0.0)
        n_through += sum(
            segment_hits_box(*leaders[i], b, 0.0) for j, b in enumerate(glyphs) if j != i
        )
    return {"labels_beside": int(n_beside), "leaders_through_glyphs": int(n_through)}


def _label_lines(text: str, yc: float, g: Geometry) -> list[tuple[float, str]]:
    """(y, text) to draw a label centred on ``yc``: the whole text at once (matplotlib's line
    spacing), or with ``label_pitch`` each line on its own, that many label sizes apart."""
    if g.label_pitch is None:
        return [(yc, text)]
    lines = text.split("\n")
    step = g.label_pitch * g.label_font
    return [(yc + (i - (len(lines) - 1) / 2) * step, t) for i, t in enumerate(lines)]


def _glyph_box(box: Box, text: str, width: Callable[[str], float], g: Geometry) -> Box:
    """Where a label's glyphs are inside its placer box: right-aligned one unit in, centred
    vertically, capitals high (0.72 of the size) on the last line, 1.15 lines apart (or
    ``label_pitch``)."""
    lines = text.split("\n")
    w = max(width(t) for t in lines)
    pitch = 1.15 if g.label_pitch is None else g.label_pitch
    h = g.label_font * (pitch * (len(lines) - 1) + 0.72)
    yc = (box[1] + box[3]) / 2
    return (box[2] - 1 - w, yc - h / 2, box[2] - 1, yc + h / 2)


def _glyph_lines(box: Box, text: str, width: Callable[[str], float], g: Geometry) -> list[Box]:
    """Each line's glyphs, where :func:`_glyph_box` puts the label's: right-aligned one unit in,
    that line's own width, capitals high (0.72 of the size) on rows ``label_pitch`` apart about
    the box's centre. A short line leaves room beside it (ae ed4a2ab's per-line rects)."""
    lines = text.split("\n")
    pitch = (1.15 if g.label_pitch is None else g.label_pitch) * g.label_font
    yc, right, half = (box[1] + box[3]) / 2, box[2] - 1, 0.36 * g.label_font
    out = []
    for i, t in enumerate(lines):
        cy = yc + (i - (len(lines) - 1) / 2) * pitch
        out.append((right - width(t), cy - half, right, cy + half))
    return out


def _tether(spec: FigureSpec, pg: _Page, node: int) -> Point:
    """Where a label's leader ends (``leader_to_branch_middle``): the node point, or the middle
    of the horizontal edge from the node's parent's column to the node."""
    x, y = float(pg.nx[node]), float(pg.ny[node])
    parent = spec.tree.parent[node]
    if spec.geometry.leader_to_branch_middle and parent >= 0:
        x = (float(pg.nx[parent]) + x) / 2
    return (x, y)


def _leader(
    box: Box, text: str, anchor: Point, width: Callable[[str], float], g: Geometry
) -> tuple[Point, Point]:
    """A label's leader, from where it leaves the label to ``anchor``. It leaves the middle of
    the box's right edge (place.leader_end: the placer keeps labels left of their nodes), but a
    label placed over or right of its own node would rule that leader across its letters: it
    then leaves the centre of its nearer line's top or bottom, a point off the capitals, as AD
    does (ae e6f4792: 3 of 121 hand labels drew through their own glyphs)."""
    if anchor[0] >= box[2]:
        return leader_end(box), anchor
    lines = _glyph_lines(box, text, width, g)
    top, bottom = lines[0], lines[-1]
    if anchor[1] < (top[1] + bottom[3]) / 2:
        return ((top[0] + top[2]) / 2, top[1] - 1.0), anchor
    return ((bottom[0] + bottom[2]) / 2, bottom[3] + 1.0), anchor


def _ink_clash(a: Sequence[Box], b: Sequence[Box], g: Geometry) -> bool:
    """Do two labels' glyph lines read as touching (ae's ink rule, ed4a2ab)? Lines over each
    other closer than a stack's row gap (as a label's own lines are), or side by side or
    diagonally closer than ``hand_side_gap`` label sizes."""
    side, stack = g.hand_side_gap * g.label_font, _row_gap(g)
    for ra in a:
        for rb in b:
            gx = max(ra[0], rb[0]) - min(ra[2], rb[2])  # < 0: they share columns
            gy = max(ra[1], rb[1]) - min(ra[3], rb[3])  # < 0: they share rows
            if gx < 0 and gy < stack - 1e-6:  # a stack's own lines are exactly this apart
                return True
            if gy < 0 and gx < side:
                return True
            if gx >= 0 and gy >= 0 and float(np.hypot(gx, gy)) < side:
                return True
    return False


def _hits(a: Box, b: Box, gap: float, gap_y: float | None = None) -> bool:
    gy = gap if gap_y is None else gap_y
    return min(a[2], b[2]) + gap > max(a[0], b[0]) and min(a[3], b[3]) + gy > max(a[1], b[1])


def _row_gap(g: Geometry, pitch: float | None = None) -> float:
    """The clear space between the capitals of two lines a stacked label's pitch (or
    ``pitch``) apart."""
    if pitch is None:
        pitch = 1.15 if g.label_pitch is None else g.label_pitch
    return g.label_font * (pitch - 0.72)


@dataclass(frozen=True)
class _Settled:
    """A label pin clearing keeps clear of: its glyphs, and for a substitution label its
    placer box and leader (a strain label has neither)."""

    glyph: Box
    box: Box | None = None
    leader: tuple[Point, Point] | None = None
    # a hand label's glyph lines: a pin cleared off it also keeps hand_clashes's rule, so the
    # move clearing makes is one the build then accepts
    lines: tuple[Box, ...] = ()
    hand: bool = False


def _settled(
    box: Box,
    text: str,
    anchor: Point | None,
    width: Callable[[str], float],
    g: Geometry,
    hand: bool = False,
) -> _Settled:
    leader = _leader(box, text, anchor, width, g) if anchor is not None else None
    lines = tuple(_glyph_lines(box, text, width, g))
    return _Settled(_glyph_box(box, text, width, g), box, leader, lines, hand)


def _clashes(
    me: _Settled, others: Iterable[_Settled], gap: float, g: Geometry, moving: bool = False
) -> bool:
    """Does a label print over a settled one (glyphs closer than ``gap``), sit beside it
    (``label_beside_gap``), or, ``moving``, run a leader through its glyphs or take one through
    its own (``pin_clear_leaders``) or keep less than ``pin_clear_row_pitch`` from its rows?
    Those only rule out where a pin that must move goes: a pin is not moved off its place for
    them alone (R9: that moved most of a tree's pins away from the shipped positions)."""
    rows = _row_gap(g, g.pin_clear_row_pitch if moving else None)
    for o in others:
        if _hits(me.glyph, o.glyph, gap):
            return True
        if o.hand and _ink_clash(me.lines, o.lines, g):
            return True
        apart = g.label_beside_gap
        if apart is not None and o.box and _hits(me.glyph, o.glyph, apart, rows):
            return True
        if moving and g.pin_clear_leaders:  # clear by the same space as glyphs
            if me.leader is not None and segment_hits_box(*me.leader, o.glyph, gap):
                return True
            if o.leader is not None and segment_hits_box(*o.leader, me.glyph, gap):
                return True
    return False


# Pin clearing's moves, least first: 0.25-unit steps, at most 40 up or down.
_STEPS = sorted((d * 0.25 for d in range(-160, 161)), key=lambda d: (abs(d), d))


def _moves(g: Geometry) -> list[tuple[float, float]]:
    """(dx, dy) pin clearing tries, least first: up or down only, or with ``pin_clear_dx``
    also sideways in 0.5-unit steps, a sideways unit counting half: a label moved along its row
    keeps its place in a column of labels, where moving down pushes into the next one (R9)."""
    if not g.pin_clear_dx:
        return [(0.0, dy) for dy in _STEPS]
    n = int(g.pin_clear_dx / 0.5)
    both = [(dx * 0.5, dy) for dx in range(-n, n + 1) for dy in _STEPS]
    return sorted(both, key=lambda m: ((m[0] / 2) ** 2 + m[1] ** 2, abs(m[1]), m[1], m[0]))


def _least_move(
    box: Box,
    text: str,
    anchor: Point | None,
    others: Sequence[_Settled],
    width: Callable[[str], float],
    g: Geometry,
    gap: float,
) -> tuple[float, float] | None:
    """The least move (dx, dy) that clears ``others`` (:func:`_clashes`); None if none does.
    A move that also meets ``pin_clear_leaders`` and ``pin_clear_row_pitch`` comes first, and
    failing one the least that clears the rest (R9: a node whose only leader runs through a
    label)."""
    preferred = g.pin_clear_leaders or g.pin_clear_row_pitch is not None
    for moving in (True, False) if preferred else (False,):
        for dx, dy in _moves(g):
            moved = (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)
            here = _settled(moved, text, anchor, width, g)
            if not _clashes(here, others, gap, g, moving and (dx, dy) != (0.0, 0.0)):
                return dx, dy
    return None


def _shifted(box: Box, move: tuple[float, float] | None) -> Box:
    dx, dy = move or (0.0, 0.0)
    return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


def _move_row(text: str, move: tuple[float, float] | None) -> dict:
    """A move as the draw report lists it: dy (None: no move cleared), and dx when not 0."""
    row: dict = {"text": text, "dy": None if move is None else round(move[1], 2)}
    if move is not None and move[0]:
        row["dx"] = round(move[0], 2)
    return row


def _clear_pins(
    spec: FigureSpec,
    fixed: dict[int, Box],
    obstacles: Sequence[Box],
    width: Callable[[str], float],
    g: Geometry,
    anchors: Mapping[int, Point] | None = None,
    hand: Iterable[int] = (),
) -> tuple[dict[int, Box], list[dict]]:
    """Pinned labels, top to bottom, each moved the least distance up or down (0.25-unit
    steps, at most 40) that clears the glyphs of the pins already settled and of the strain
    labels by ``pin_clearance`` (and, as set, keeps off their rows and leaders: see
    :func:`_clashes`; ``anchors``, label index -> node point, place the leaders). A pin that
    no step clears stays, and is listed with dy None. Pins placed by hand (``hand``) settle
    first and are never moved: :func:`hand_clashes` refuses what they hit."""
    gap = g.pin_clearance or 0.0
    by_hand = set(hand)
    settled = [_Settled(o) for o in obstacles]
    out: dict[int, Box] = {}
    moves: list[dict] = []
    for k in sorted(fixed, key=lambda k: (k not in by_hand, fixed[k][1])):
        box, text = fixed[k], "\n".join(spec.labels[k].subs)
        anchor = anchors.get(k) if anchors is not None else None
        if k in by_hand:
            out[k] = box
            settled.append(_settled(box, text, anchor, width, g, hand=True))
            continue
        move = _least_move(box, text, anchor, settled, width, g, gap)
        moved = _shifted(box, move)
        if move != (0.0, 0.0):
            moves.append(_move_row(" ".join(spec.labels[k].subs), move))
        out[k] = moved
        settled.append(_settled(moved, text, anchor, width, g))
    return out, moves


def _clear_pins_after(
    placed: list[Placed],
    pinned_boxes: set[Box],
    obstacles: Sequence[Box],
    width: Callable[[str], float],
    g: Geometry,
    moves: list[dict],
    hand: set[Box] | None = None,
) -> list[Placed]:
    """After placement: a pinned label an automatic label prints over (no clear spot was left
    for the automatic one; or that sits beside it or crosses its leader, as
    :func:`_clashes` is set) moves the least distance up or down that clears every label and
    strain label; the move is added to ``moves``."""
    gap = g.pin_clearance or 0.0
    out = list(placed)
    for i, p in enumerate(out):
        if p.box not in pinned_boxes:
            continue
        held = hand or set()
        others = [
            _settled(q.box, q.text, q.anchor, width, g, q.box in held)
            for j, q in enumerate(out)
            if j != i
        ]
        others += [_Settled(o) for o in obstacles]
        if not _clashes(_settled(p.box, p.text, p.anchor, width, g), others, 0.0, g):
            continue
        move = _least_move(p.box, p.text, p.anchor, others, width, g, gap)
        out[i] = replace(p, box=_shifted(p.box, move))
        moves.append(_move_row(p.text.replace("\n", " "), move))
    return out


def hand_clashes(
    placed: Sequence[Placed],
    hand_boxes: set[Box],
    obstacles: Sequence[Box],
    width: Callable[[str], float],
    g: Geometry,
) -> list[str]:
    """Each clash a hand label is refused for, glyph line to glyph line (:func:`_ink_clash`,
    ae's ink rule; Sarah Q306, Q307): with another label, or a line within ``pin_clearance`` of a
    strain label. Pin clearing's own rule (:func:`_clashes`, with ``label_beside_gap``) is for
    the pins it moves; a hand label is never moved, so only what reads as touching stops it."""
    gap = g.pin_clearance or 0.0
    lines = [_glyph_lines(p.box, p.text, width, g) for p in placed]
    out = []
    for i, p in enumerate(placed):
        if p.box not in hand_boxes:
            continue
        name = p.text.replace("\n", " ")
        for j, q in enumerate(placed):
            once = not (q.box in hand_boxes and j < i)  # a pair of hand labels is named once
            if j != i and once and _ink_clash(lines[i], lines[j], g):
                out.append(f"{name}: against {q.text.replace(chr(10), ' ')}")
        if any(_hits(r, o, gap) for r in lines[i] for o in obstacles):
            out.append(f"{name}: against a strain label")
    return out


def hand_leaders(
    placed: Sequence[Placed], hand_boxes: set[Box], width: Callable[[str], float], g: Geometry
) -> list[str]:
    """Leaders within ``hand_leader_pad`` label sizes of a label's glyph lines where the
    leader's label or the label is a hand label: listed, not refused (the automatic placer
    leaves some too; the editor shows them)."""
    lines = [_glyph_lines(p.box, p.text, width, g) for p in placed]
    pad = g.hand_leader_pad * g.label_font
    out = []
    for i, p in enumerate(placed):
        leader = _leader(p.box, p.text, p.anchor, width, g)
        for j, q in enumerate(placed):
            mine = p.box in hand_boxes or q.box in hand_boxes
            if j != i and mine and any(segment_hits_box(*leader, r, pad) for r in lines[j]):
                a, b = p.text.replace("\n", " "), q.text.replace("\n", " ")
                out.append(f"{a}'s leader through {b}")
    return out


def glyph_overprints(
    placed: Sequence[Placed], strains: Sequence[Box], width: Callable[[str], float], g: Geometry
) -> int:
    """Labels whose glyphs overlap another label's glyphs or a strain label: what a reader
    sees printed over something (the placer's own boxes are padded)."""
    boxes = [_glyph_box(p.box, p.text, width, g) for p in placed]
    n = 0
    for i, a in enumerate(boxes):
        n += any(_hits(a, b, 0.0) for b in boxes[i + 1 :])
        n += any(_hits(a, s, 0.0) for s in strains)
    return n


def _pinned_box(
    spec: FigureSpec, pg: _Page, k: int, width: Callable[[str], float], line_height: float
) -> Box:
    """A pinned label's box: its top-left at the node point plus the pin's offset times the
    page (ae's convention), sized as the placer sizes every label. The text is drawn one unit
    in from the box's right edge, so the box starts one unit left of ae's text."""
    g, lab = pg.g, spec.labels[k]
    dx, dy, x_by = spec.label_pins[k]
    bw = max(width(t) for t in lab.subs) + 2
    bh = line_height * len(lab.subs) + 1
    x0 = float(pg.nx[lab.node]) + dx * (g.height if x_by == "height" else g.width) - 1
    y0 = float(pg.ny[lab.node]) + dy * g.height
    return (x0, y0, x0 + bw, y0 + bh)


def _weights(g: Geometry) -> Weights | None:
    """The placer's weights with this tree's own values, or None for its defaults."""
    given = {
        "ink": g.label_ink_weight,
        "length": g.label_length_weight,
        "flat": g.label_flat_weight,
        "overlap": g.label_overlap_weight,
        "crossing": g.label_crossing_weight,
        "beside": g.label_beside_weight,
        "beside_gap": g.label_beside_gap,
    }
    own: dict[str, float] = {k: v for k, v in given.items() if v is not None}
    return Weights(**own) if own else None


class InsetPlacementError(ValueError):
    """No clear space on the tree side of the page for the continent inset."""


def _inset_polygons(
    width: float = 140.0,
) -> tuple[dict[str, list[list[tuple[float, float]]]], float, float]:
    """Continent outlines scaled to the inset's width, origin at the inset's corner; plus the
    inset's width and height."""
    data = json.loads(resources.files(__package__).joinpath("continents.json").read_text())
    scale = width / data["size"][0]
    out: dict[str, list[list[tuple[float, float]]]] = {}
    for continent in INSET_CONTINENTS:
        path = data["paths"][continent]
        polys: list[list[tuple[float, float]]] = []
        cur: list[tuple[float, float]] = []
        for k in range(0, len(path) - 1, 2):
            px, py = path[k], path[k + 1]
            if px < 0 and len(cur) > 2:  # negative x marks a move-to
                polys.append(cur)
            if px < 0:
                cur = []
            cur.append((abs(px) * scale, abs(py) * scale))
        if len(cur) > 2:
            polys.append(cur)
        out[continent] = polys
    return out, data["size"][0] * scale, data["size"][1] * scale


def place_inset(
    grid: Grid,
    w: float,
    h: float,
    lowest: float,
    right: float,
    pad: float = 2.0,
    near: tuple[float, float] | None = None,
) -> Box:
    """The lowest, then leftmost, ``w`` x ``h`` box with no ink under it (``pad`` around it),
    whose bottom is at most ``lowest`` and right edge at most ``right``.

    A fixed corner put the inset over the tree whenever the tree's lower clades reached the
    left margin (the af H1 page drew 3,723 branch strokes under it); the shipped pages always
    found it clear space beside the lower tree. No clear space at all is an error, never an
    overlap drawn silently.
    """
    c = grid.cell
    occupied = (grid.ink > 0).astype(np.int64)
    sat = np.zeros((occupied.shape[0] + 1, occupied.shape[1] + 1), dtype=np.int64)
    sat[1:, 1:] = occupied.cumsum(0).cumsum(1)
    bw, bh = int(np.ceil((w + 2 * pad) / c)), int(np.ceil((h + 2 * pad) / c))
    i_last = min(int((lowest + pad) / c) - bh, occupied.shape[0] - bh)
    j_last = min(int((right + pad) / c) - bw, occupied.shape[1] - bw)
    if i_last < 0 or j_last < 0:
        raise InsetPlacementError(f"no room for a {w:.0f} x {h:.0f} inset")
    i = np.arange(i_last + 1)[:, None]
    j = np.arange(j_last + 1)[None, :]
    inked = sat[i + bh, j + bw] - sat[i, j + bw] - sat[i + bh, j] + sat[i, j]
    clear_rows = np.flatnonzero((inked == 0).any(axis=1))
    if not len(clear_rows):
        raise InsetPlacementError(f"no clear {w:.0f} x {h:.0f} space left of x {right:.0f}")
    if near is not None:  # the clear corner nearest the wanted one (left x, top y)
        ti, tj = (near[1] - pad) / c, (near[0] - pad) / c
        distance = np.where(inked == 0, (i - ti) ** 2 + (j - tj) ** 2, np.inf)
        bi, bj = (int(k) for k in np.unravel_index(int(np.argmin(distance)), distance.shape))
    else:
        bi = int(clear_rows[-1])
        bj = int(np.flatnonzero(inked[bi] == 0)[0])
    x0, y0 = bj * c + pad, bi * c + pad
    return (x0, y0, x0 + w, y0 + h)


def _draw_key(ax: Axes, spec: FigureSpec, pg: _Page, grid: Grid) -> Box | None:
    """Continent inset (doubles as the continent legend), or a clade key in the clade style.

    The inset goes in clear space beside the lower tree and is then inked on the grid, so the
    strain and aa labels placed after it keep off it."""
    g = pg.g
    if spec.colour_by == "clade":
        scheme = clade_colour_scheme(spec)
        for k, (clade, colour) in enumerate(scheme.items()):
            y = g.bottom - 12 * (len(scheme) - k)
            ax.add_patch(plt.Rectangle((22, y), 8, 8, color=colour))
            ax.text(34, y + 4, clade, fontsize=7, va="center")
        return None
    polys, w, h = _inset_polygons(g.inset_width)
    near = None
    if g.inset_left is not None and g.inset_bottom is not None:
        near = (g.inset_left, g.inset_bottom - h)
    box = place_inset(grid, w, h, lowest=pg.bottom - g.inset_gap, right=pg.tree_right, near=near)
    for continent, parts in polys.items():
        ax.add_collection(
            PolyCollection(
                [[(box[0] + x, box[1] + y) for x, y in poly] for poly in parts],
                facecolors=CONTINENT_COLOURS[continent],
                edgecolors="none",
            )
        )
    grid.add_box(box)
    return box


def render(spec: FigureSpec, pdf_path: Path, editor: EditorRequest | None = None) -> Drawn:
    """Write the PDF and return what was drawn; with ``editor``, also the label editor, from
    this same drawing (its background is the figure with the substitution labels taken out)."""
    g = spec.geometry
    pg = _Page(spec)
    fig = plt.figure(figsize=(g.width / 72, g.height / 72))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, g.width)
    ax.set_ylim(g.height, 0)
    ax.axis("off")
    grid = Grid(g.width, g.height, cell=1.0)
    colours = row_colours(spec)

    _draw_tree(ax, spec, pg, grid, colours)
    _draw_marks(ax, spec, pg)
    matrix_right = _draw_matrix(ax, spec, pg, colours)
    bracket_left = matrix_right + g.clade_gap
    edges, horizontal_names = _draw_brackets(ax, spec, pg, bracket_left)
    _draw_hz_rules(ax, spec, pg, matrix_right, edges)
    last_column = bracket_left + max(spec.selection.slots.values(), default=0) * g.clade_slot + 2
    _draw_dash_bars(ax, spec, pg, last_column + g.bars_gap)
    inset = _draw_key(ax, spec, pg, grid)
    pg.inset = inset
    first = len(ax.texts), len(ax.lines)  # the labels' artists follow: the editor hides them
    if g.strain_x is None or g.strains_first:  # strain labels first: the aa labels keep off them
        strain_boxes, strain_report = _draw_strains(ax, spec, pg, grid)
        first = len(ax.texts), len(ax.lines)
        placed, metrics, moves = _draw_labels(ax, spec, pg, grid, strain_boxes)
        labels_drawn = ax.texts[first[0] :] + ax.lines[first[1] :]
        obstacles = strain_boxes
    else:  # margin strain labels go where the aa labels and their leaders leave room
        placed, metrics, moves = _draw_labels(ax, spec, pg, grid, [])
        labels_drawn = ax.texts[first[0] :] + ax.lines[first[1] :]
        obstacles = []
        strain_boxes, strain_report = _draw_strains(ax, spec, pg, grid, placed)
    ink = grid.ink > 0  # what placement kept labels off: tree, key and the strain labels
    label_font = FontProperties(family=_families(spec)[1], size=g.label_font)
    overprints = None
    if g.pin_clearance is not None:
        overprints = glyph_overprints(placed, strain_boxes, _text_width(label_font), g)
    leaders = None
    if spec.label_hand:
        index = {lab.node: k for k, lab in enumerate(spec.labels)}  # a Placed's key is its node
        hand = {p.box for p in placed if index[p.key] in spec.label_hand}
        leaders = hand_leaders(placed, hand, _text_width(label_font), g)
    # The shipped pages start the title just left of the tree's root (H1 4, H3 4 units).
    title = spec.title if spec.drawn_title is None else spec.drawn_title
    if title:
        ax.text(g.tree_left - 4, 16, title, fontsize=g.title_font, ha="left", va="center")
    before_names = len(ax.texts)
    names = _draw_leaf_names(ax, spec, pg) if spec.leaf_names else None

    # Without figure fonts the name layer is written Type 42 (a Unicode map, so viewers can search
    # it), and only with the layer, so other figures keep their bytes. The figure fonts set their
    # own type (af.util.fonts.pdf_fonttype; TeX Gyre is Type 3, whose
    # text stays searchable): forcing 42 there only makes readers flag a font type mismatch.
    searchable = spec.leaf_names and not spec.figure_fonts
    with plt.rc_context({"pdf.fonttype": 42} if searchable else {}):
        fig.savefig(pdf_path, metadata={"CreationDate": None, "Creator": "acmacs-f"})
    layout = None
    if editor is not None:
        for artist in labels_drawn + ax.texts[before_names:]:  # names: invisible, slow in a PNG
            artist.set_visible(False)
        advance = _ae_advance(label_font) if g.placer == "ae" else None
        layout = _editor_layout(spec, pg, placed, editor, _text_width(label_font), advance)
        write_editor(
            editor,
            fig,
            layout,
            _editor_page(spec, pg, ink, obstacles, inset, label_font),
            _editor_hidden(spec, pg, editor, _text_width(label_font), advance),
        )
    plt.close(fig)
    return Drawn(
        placed,
        metrics,
        strain_report,
        continents_not_in_legend(spec),
        names,
        inset,
        moves,
        overprints,
        leaders,
        layout,
        horizontal_names,
    )


def _editor_layout(
    spec: FigureSpec,
    pg: _Page,
    placed: Sequence[Placed],
    editor: EditorRequest,
    width: Callable[[str], float],
    advance: Callable[[str], float] | None = None,
) -> list[dict]:
    """Each drawn label as the editor and the draw report read it: its text, the leaves that
    name its node and its leaf count, the node point and box (figure units), its glyphs' width
    and each line's (as :func:`_glyph_box` and :func:`_glyph_lines` measure them), and the pin
    holding it, if any. With ``leader_to_branch_middle`` or the ae placer, also where its leader
    ends (``tether``): a pin's offset is from the node point, its leader goes to the tether.
    Under ae (``advance`` given), also its longest line's pen advance (``advance_w``), which
    sizes ae's box and so where ae's drawn leader leaves the label (:func:`_ae_leader`)."""
    index = {lab.node: k for k, lab in enumerate(spec.labels)}  # a Placed's key is its node
    out = []
    for p in placed:
        lab = spec.labels[index[p.key]]
        pin = editor.pins.get(index[p.key])
        out.append(
            {
                "text": " ".join(lab.subs),
                "first": lab.first,
                "last": lab.last,
                "leaves": spec.tree.leaf_count(lab.node),
                "node": [round(float(pg.nx[lab.node]), 3), round(float(pg.ny[lab.node]), 3)],
                "box": [round(float(v), 3) for v in p.box],
                "glyph_w": round(float(max(width(t) for t in lab.subs)), 3),
                "line_w": [round(float(width(t)), 3) for t in lab.subs],
                "pin": None
                if pin is None
                else {"first": pin.first, "last": pin.last, "reason": pin.reason, "hand": pin.hand},
            }
        )
        if spec.geometry.leader_to_branch_middle or advance is not None:
            out[-1]["tether"] = [round(float(v), 3) for v in p.anchor]
        if advance is not None:
            out[-1]["advance_w"] = round(float(max(advance(t) for t in lab.subs)), 3)
    return out


def _editor_page(
    spec: FigureSpec,
    pg: _Page,
    ink: np.ndarray,
    obstacles: Sequence[Box],
    inset: Box | None,
    font: FontProperties,
) -> dict:
    """What the editor needs to draw and check labels as the renderer does: the page, the label
    style, the occupancy placement used, and the settings of :func:`hand_clashes`. Under ae, also
    ae's leader constants (``ae_leader``): the editor then draws each leader as
    :func:`_ae_leader` does; its checks stay the renderer's (:func:`hand_leaders`, ruling 4)."""
    g = spec.geometry
    page = {
        "figure": spec.title,
        "width": g.width,
        "height": g.height,
        "top": g.top - 4,
        "bottom": pg.bottom + 2,
        "left": g.label_left,
        "font_size": g.label_font,
        "baseline": _baseline(font),
        "line_height": g.label_font * 1.2,
        "pitch": g.label_pitch if g.label_pitch is not None else 1.15,
        "stroke": g.label_stroke,
        "clearance": g.pin_clearance or 0.0,
        "beside_gap": g.label_beside_gap,
        "row_gap": _row_gap(g),
        "side_gap": g.hand_side_gap * g.label_font,
        "leader_pad": g.hand_leader_pad * g.label_font,
        "ink": ink,
        "obstacles": [list(o) for o in obstacles],
        "inset": list(inset) if inset else None,
        "font_file": font_manager.findfont(font),
    }
    if g.placer == "ae":
        from .placer_ae.geometry import ATTACH_INSET
        from .placer_ae.measure import LEADER_GAP, NO_LEADER
        from .placer_ae.scene import ROW

        page["ae_leader"] = {
            "row": ROW,
            "inset": ATTACH_INSET,
            "gap": LEADER_GAP,
            "none_within": NO_LEADER,
        }
    return page


def _baseline(font: FontProperties) -> float:
    """How far below the y it is centred on a label line's baseline sits: matplotlib centres a
    line (va "center") on its box, as high as "lp" and as deep as its descent, where a browser
    centres on the font's em box (render._label_lines; the editor draws on the baseline)."""
    from matplotlib.backends.backend_agg import RendererAgg

    _, height, descent = RendererAgg(1, 1, 72).get_text_width_height_descent("lp", font, False)
    return float(height / 2 - descent)


def _editor_hidden(
    spec: FigureSpec,
    pg: _Page,
    editor: EditorRequest,
    width: Callable[[str], float],
    advance: Callable[[str], float] | None = None,
) -> list[dict]:
    """The labels hidden by hand, with their node points, so the editor can bring one back
    (``advance``: under ae, as :func:`_editor_layout`)."""
    out = []
    for lab, hide in editor.hidden:
        node = (float(pg.nx[lab.node]), float(pg.ny[lab.node]))
        bw = max(width(t) for t in lab.subs) + 2
        bh = spec.geometry.label_font * 1.2 * len(lab.subs) + 1
        out.append(
            {
                "text": " ".join(lab.subs),
                "first": hide.first,
                "last": hide.last,
                "leaves": spec.tree.leaf_count(lab.node),
                "reason": hide.reason,
                "node": [round(v, 3) for v in node],
                "box": [
                    round(v, 3)
                    for v in (node[0] - 10 - bw, node[1] - bh / 2, node[0] - 10, node[1] + bh / 2)
                ],
                "glyph_w": round(float(bw) - 2, 3),
                "line_w": [round(float(width(t)), 3) for t in lab.subs],
            }
        )
        if advance is not None:
            out[-1]["tether"] = [round(v, 3) for v in _ae_end(spec, pg, lab.node)]
            out[-1]["advance_w"] = round(float(max(advance(t) for t in lab.subs)), 3)
        elif spec.geometry.leader_to_branch_middle:
            out[-1]["tether"] = [round(v, 3) for v in _tether(spec, pg, lab.node)]
    return out


def with_centre_column(g: Geometry, width: float = 14.0) -> Geometry:
    """Geometry for the centre-marked variant: the tree gives up ``width`` points."""
    return replace(g, centre_col=width)
