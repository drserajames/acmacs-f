"""A round's tree figures: its tree config (``trees.toml``) read into figure jobs.

Each round used to carry its own copy of this loader (``bringup/make_trees.py``), so every new
figure option meant changing af and then hand-editing each copy. This is that loader moved into
af unchanged: the same TOML schema, the same checks and the same jobs. ``python -m af.tree.draw``
(:mod:`af.tree.draw.__main__`) runs it.

The row types below are the config's own. af's :class:`~af.tree.draw.figure.LabelPin` and
:class:`~af.tree.draw.aa_labels.LabelHide` carry fields that only the label editor writes
(``hand``, ``leaves``); reading rows into them would let a round's config set those too, so the
rows keep their own types and are converted when the job is built.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from af.clades.nomenclature import Pin, load_clade_set
from af.clades.subtypes import subtype_for_dataset
from af.store import Store, StoreRef
from af.util.fonts import load_fonts

from .aa_labels import LabelHide, LabelParams
from .ae_weekly import AeWeeklyTree
from .defaults import load_defaults
from .figure import FigureConfig, LabelPin, RootAt, legacy_clade_display
from .hand import load_hand_labels
from .layout import HideRules
from .model import DrawTree
from .overrides import load_overrides
from .render import DashBar, DashBarRules, DashRule, Geometry
from .stage import StoreVersion, TreeJob, TreeSource
from .store import StoreTree, load_version


class RoundTreesError(ValueError):
    """A round's tree config row that cannot apply: the message names the subtype and the rows."""


@dataclass(frozen=True)
class LegendEntry:
    text: str
    colour: str


@dataclass(frozen=True)
class DashRuleRow:
    """One colour of a selector bar: the residues it matches (all of them) and its colour."""

    aa: list[str]
    colour: str


@dataclass(frozen=True)
class DashBarRow:
    pos: int = 0  # 0 with rules: a selector bar (DashBarRules)
    colours: dict[str, str] = field(default_factory=dict)
    legend: list[LegendEntry] = field(default_factory=list)
    rules: list[DashRuleRow] = field(default_factory=list)
    # AD's fallback for residues ``colours`` does not name (render.DashBar.fallback): drawn in AD's
    # palette, labelled beside the bar, as the AD-drawn pages are. Position bars only.
    fallback: bool = False


@dataclass(frozen=True)
class StrainRow:
    """A labelled leaf: exactly one of ``leaf_id`` (the tree's leaf key, EPI_ISL|accession on
    af-built trees; ``reason`` says how it was chosen) or ``leaf`` (a leaf name, which must name
    exactly one leaf)."""

    text: str
    leaf_id: str | None = None
    leaf: str | None = None
    reason: str | None = None
    # How far below its row the label sits, as a fraction of the page height (a hand offset
    # from the round's reference page). Needs a dy_reason.
    dy: float = 0.0
    dy_reason: str | None = None


@dataclass(frozen=True)
class LabelHideRow:
    """A label not printed (rule 9): the label on the common ancestor of two leaf ids, with its
    text as printed, and why."""

    first: str
    last: str
    text: str
    reason: str


@dataclass(frozen=True)
class TreeVersion:
    dataset: str
    version: str
    manifest_sha256: str


@dataclass(frozen=True)
class AeWeeklyPin:
    """AD/ae's own weekly tree file, drawn with the af records and clades of ``tree``
    (af.tree.draw.ae_weekly; Sarah, Q635-Q638, 10 Dec 2026). ``run`` names the ae run it came
    from (e.g. the o directory); ``reason`` says why this round draws on it."""

    tjz: Path
    sha256: str
    run: str
    reason: str


@dataclass(frozen=True)
class LabelPinRow:
    """A substitution label pinned by hand (af.tree.draw.figure.LabelPin): the node is the MRCA of
    leaves ``first`` and ``last`` (leaf ids), the box's top-left at node + (dx, dy) x the page."""

    first: str
    last: str
    text: str
    dx: float
    dy: float
    reason: str
    x_by: str = "height"
    optional: bool = False


@dataclass(frozen=True)
class HideLeafRow:
    """A leaf not drawn, by its tree name (af.tree.draw.layout.HideRules.names)."""

    name: str
    reason: str
    decided: str


@dataclass(frozen=True)
class SubtypeTrees:
    title: str
    tree: TreeVersion
    hide_flags: list[str] = field(default_factory=list)
    dash_bars: list[DashBarRow] = field(default_factory=list)
    strains: list[StrainRow] = field(default_factory=list)
    geometry: Geometry = field(default_factory=Geometry)  # layout and text sizes, figure units
    clade_label_sizes: dict[str, float] = field(default_factory=dict)  # clade -> label size
    clade_label_horizontal: list[str] = field(default_factory=list)  # names written across
    drawn_title: str | None = None
    # Label rule values that differ from af's defaults for this subtype (defaults.toml [labels])
    labels: dict[str, float | bool | dict[str, float]] = field(default_factory=dict)
    hide_labels: list[LabelHideRow] = field(default_factory=list)
    label_pins: list[LabelPinRow] = field(default_factory=list)
    hide_leaves: list[HideLeafRow] = field(default_factory=list)
    # Long-branch hide (HideRules.min_edge, ae's "edge >=" node rule): a node whose branch is at
    # least this long is not drawn, nor anything under it. Off unless set; needs
    # hide_min_edge_reason.
    hide_min_edge: float | None = None
    hide_min_edge_reason: str = ""
    # Hide every leaf whose date_precision is "year" (HideRules.year_only). Track N sets it
    # (Q522 (c), Sarah 9 Dec 2026); V and V2 leave it off so their pages keep matching the
    # shipped ones. Needs hide_year_only_reason. A setting that hides no leaf is an error.
    hide_year_only: bool = False
    hide_year_only_reason: str = ""
    # Draw only the leaves listed in this file (HideRules.keep_ids): one leaf id per line, "#"
    # comments; every other leaf is hidden and counted. Relative to this file; needs
    # keep_leaves_reason.
    keep_leaves: Path | None = None
    keep_leaves_reason: str = ""
    # This subtype's own leaf-book switch, over the round's leaf_book; needs leaf_book_reason
    leaf_book: bool | None = None
    leaf_book_reason: str = ""
    # The hz-band switch for this subtype (FigureConfig.sections); needs sections_reason
    sections: str | None = None
    sections_reason: str = ""
    # Labels moved or hidden by hand in the label editor (af.tree.draw.hand): the file it saved,
    # beside this one, owned by whoever moves the labels. It wins over the rows above on the same
    # label. Named only once the file exists (a named file that is missing stops the build).
    hand_labels: Path | None = None
    # Draw from the MRCA of two leaves, not the tree's root (figure.RootAt: first, last leaf ids
    # and a reason): for a tree whose shown leaves all hang off a long trunk to an old root, which
    # the page would otherwise spend most of its width on. Off unless set.
    root_at: RootAt | None = None
    # Draw on AD/ae's weekly tree (topology, branch lengths, ancestral amino acids) instead of
    # ``tree``'s own; ``tree`` then supplies only the records and af's clades. Off unless set.
    ae_weekly: AeWeeklyPin | None = None


@dataclass(frozen=True)
class TreesConfig:
    window_start: str
    window_end: str
    subtypes: dict[str, SubtypeTrees]
    leaf_names: bool  # searchable name layer on the report tree page
    leaf_book: bool  # the readable multi-page tree beside each figure
    # The round's figure-style file ([fonts]: the figure fonts, as maps and geo use them) and the
    # clade nomenclature clones (each tree's clade set, for the older clade names on brackets).
    # Relative paths are from this file. Not given: DejaVu, and brackets print the name only.
    figures: Path | None = None
    nomenclature: Path | None = None
    # Write each figure's label editor beside it (figure.labels.html, af.tree.draw.editor): open
    # it in a browser, move or hide labels, Save, and put the file beside this one.
    label_editor: bool = False


def strain_offsets(
    subtype: str, rows: list[StrainRow], strains: list[tuple[str, str]], height: float
) -> dict[str, float]:
    """Leaf id -> offset in figure units for the rows that set a dy; a dy without a reason is
    refused."""
    out, problems = {}, []
    for row, (leaf_id, _) in zip(rows, strains, strict=False):
        if row.dy:
            if not row.dy_reason:
                problems.append(f"{row.text}: dy {row.dy} has no dy_reason")
            out[leaf_id] = row.dy * height
    if problems:
        raise RoundTreesError(f"{subtype}: strain offsets refused:\n  " + "\n  ".join(problems))
    return out


def resolve_strains(
    subtype: str, rows: list[StrainRow], tree: DrawTree, version: Path
) -> list[tuple[str, str]]:
    """(leaf id, text) per strain row. A row naming no leaf, or a name shared by several leaves
    (one per passage on af-built trees), is refused: the label would silently move or vanish."""
    ids = {str(tree.leaf_id[i]) for i in tree.leaves()}
    by_name: dict[str | None, list[str]] = {}
    for i in tree.leaves():
        by_name.setdefault(tree.name[i], []).append(str(tree.leaf_id[i]))
    out, problems = [], []
    for row in rows:
        if (row.leaf_id is None) == (row.leaf is None):
            problems.append(f"{row.text}: give exactly one of leaf_id and leaf")
        elif row.leaf_id is not None:
            if not row.reason:
                problems.append(f"{row.text}: leaf_id {row.leaf_id} has no reason")
            elif row.leaf_id not in ids:
                problems.append(f"{row.text}: leaf_id {row.leaf_id} is no leaf")
            else:
                out.append((row.leaf_id, row.text))
        else:
            found = by_name.get(row.leaf, [])
            if len(found) != 1:
                problems.append(
                    f"{row.text}: leaf name {row.leaf} names {len(found)} leaves {found[:5]}"
                )
            else:
                out.append((found[0], row.text))
    if problems:
        raise RoundTreesError(
            f"{subtype}: strain label rows refused in {version}:\n  " + "\n  ".join(problems)
        )
    return out


def read_keep_leaves(subtype: str, path: Path) -> frozenset[str]:
    """Leaf ids from a keep-list file: one per line, blank lines and ``#`` comments skipped. An
    empty list or an id listed twice is refused (the file would not say what it means)."""
    ids = [
        line.split("#", 1)[0].strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.split("#", 1)[0].strip()
    ]
    if not ids:
        raise RoundTreesError(f"{subtype}: keep list {path} lists no leaf")
    twice = sorted(i for i, n in Counter(ids).items() if n > 1)
    if twice:
        raise RoundTreesError(
            f"{subtype}: keep list {path} lists {len(twice)} id(s) twice {twice[:5]}"
        )
    return frozenset(ids)


def label_params(subtype: str, values: dict[str, float | bool | dict[str, float]]) -> LabelParams:
    """af's label defaults with this subtype's own values; an unknown key, or a value of another
    kind than the default's (a number for a switch), is refused."""
    base = load_defaults().labels
    out = {}
    for key, value in values.items():
        if key not in {f.name for f in dataclasses.fields(base)}:
            raise RoundTreesError(f"{subtype}: unknown label setting {key!r}")
        kind = type(getattr(base, key))
        if kind is int and isinstance(value, float) and value.is_integer():
            value = int(value)
        if kind is float and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        if not isinstance(value, kind) or (kind is not bool and isinstance(value, bool)):
            raise RoundTreesError(
                f"{subtype}: label setting {key} = {value!r} is not a {kind.__name__}"
            )
        out[key] = value
    return dataclasses.replace(base, **out)


def clade_display(config: TreesConfig, subtype: str, s: StoreTree) -> dict[str, str]:
    """Bracket text for the tree's clades from its own pinned clade set (``clade_set_version``,
    ``<repository>@<commit>``): the clone must be at that commit, or the load fails."""
    if config.nomenclature is None:
        return {}
    upstream, _, local = s.clade_set_version.partition("+local:")
    repository, _, commit = upstream.partition("@")
    if local:
        raise RoundTreesError(
            f"{subtype}: clade set {s.clade_set_version} has a local layer; not handled"
        )
    name = subtype_for_dataset(subtype)
    clade_set = load_clade_set(
        name, config.nomenclature, Pin(name, repository, commit), repository=repository
    )
    clades = sorted({c for c in s.tree.clade if c})
    return legacy_clade_display(clade_set, [c for c in clades if c in clade_set])


def ae_weekly_source(config: TreesConfig, subtype: str, store: Path) -> AeWeeklyTree | None:
    """The AD/ae weekly tree source for ``subtype``, or None when it draws its own tree."""
    c = config.subtypes[subtype]
    if c.ae_weekly is None:
        return None
    w = c.ae_weekly
    if not w.reason.strip() or not w.run.strip():
        raise RoundTreesError(f"{subtype}: ae_weekly needs a run and a reason")
    ref = StoreRef("trees", c.tree.dataset, c.tree.version, c.tree.manifest_sha256)
    return AeWeeklyTree(store, ref, w.tjz, w.sha256)


def job(config: TreesConfig, overrides: Path, subtype: str, store: Store, out: Path) -> TreeJob:
    """One subtype's figure (and leaf book) job: the pinned tree version resolved and verified in
    ``store``, the rows checked against that tree, and the outputs under ``out``."""
    pin = config.subtypes[subtype].tree
    ref = StoreRef("trees", pin.dataset, pin.version, pin.manifest_sha256)
    version = store.resolve(ref, verify=True)  # a wrong or altered version fails here
    weekly = ae_weekly_source(config, subtype, store.root)
    source: TreeSource = StoreVersion(store.root, ref) if weekly is None else weekly
    s = load_version(version) if weekly is None else weekly.load()
    tree = s.tree
    c = config.subtypes[subtype]
    strains = resolve_strains(subtype, c.strains, tree, version)
    hand_pins, hand_hides = load_hand_labels(c.hand_labels) if c.hand_labels else ([], [])
    save_as = c.hand_labels.name if c.hand_labels else f"labels-{subtype}.toml"
    if c.sections is not None and not c.sections_reason.strip():
        raise RoundTreesError(f"{subtype}: sections set without a sections_reason")
    if c.hide_min_edge is not None and not c.hide_min_edge_reason.strip():
        raise RoundTreesError(f"{subtype}: hide_min_edge set without a hide_min_edge_reason")
    if c.hide_year_only and not c.hide_year_only_reason.strip():
        raise RoundTreesError(f"{subtype}: hide_year_only set without a hide_year_only_reason")
    if c.keep_leaves is not None and not c.keep_leaves_reason.strip():
        raise RoundTreesError(f"{subtype}: keep_leaves set without a keep_leaves_reason")
    if any(b.fallback and b.rules for b in c.dash_bars):
        raise RoundTreesError(
            f"{subtype}: fallback is for position bars, not selector (rules) bars"
        )
    keep = read_keep_leaves(subtype, c.keep_leaves) if c.keep_leaves is not None else None
    if c.root_at is not None and not c.root_at.reason.strip():
        raise RoundTreesError(f"{subtype}: root_at set without a reason")
    fig = FigureConfig(
        c.title,
        config.window_start,
        config.window_end,
        hide=HideRules(
            min_edge=c.hide_min_edge,
            flag_reasons=frozenset(c.hide_flags),
            names=frozenset(r.name for r in c.hide_leaves),
            keep_ids=keep,
            year_only=c.hide_year_only,
        ),
        overrides=load_overrides(overrides, subtype),
        dash_bars=[
            DashBarRules(
                [DashRule(tuple(r.aa), r.colour) for r in b.rules],
                [(e.text, e.colour) for e in b.legend],
            )
            if b.rules
            else DashBar(
                b.pos, dict(b.colours), [(e.text, e.colour) for e in b.legend], fallback=b.fallback
            )
            for b in c.dash_bars
        ],
        strains=strains,
        strain_dy=strain_offsets(subtype, c.strains, strains, c.geometry.height),
        geometry=c.geometry,
        clade_label_sizes=dict(c.clade_label_sizes),
        clade_label_horizontal=frozenset(c.clade_label_horizontal),
        drawn_title=c.drawn_title,
        labels=label_params(subtype, c.labels),
        hide_labels=[LabelHide(h.first, h.last, h.text, h.reason) for h in c.hide_labels]
        + hand_hides,
        label_pins=[
            LabelPin(r.first, r.last, r.text, r.dx, r.dy, r.reason, r.x_by, r.optional)
            for r in c.label_pins
        ]
        + hand_pins,
        label_editor=save_as if config.label_editor else "",
        leaf_names=config.leaf_names,
        clade_display=clade_display(config, subtype, s),
        fonts=load_fonts(config.figures) if config.figures is not None else None,
        root_at=c.root_at,
    )
    if c.sections is not None:  # not set: af's default, as the round scripts left it
        fig = dataclasses.replace(fig, sections=c.sections)
    pdf = out / "tree" / subtype / "report" / "af" / "figure.pdf"
    # the leaf book: the same tree (store ref), rows and bands as the figure
    if c.leaf_book is not None and not c.leaf_book_reason.strip():
        raise RoundTreesError(f"{subtype}: leaf_book set without a leaf_book_reason")
    leaf_book = config.leaf_book if c.leaf_book is None else c.leaf_book
    book = out / "tree" / subtype / "book" / "af" / "book.pdf" if leaf_book else None
    # the text tree, always: AD and ae wrote one beside every report tree (af.tree.draw.text)
    text = out / "tree" / subtype / "text" / "af" / "tree.txt"
    return TreeJob(subtype, source, fig, pdf, book, text)
