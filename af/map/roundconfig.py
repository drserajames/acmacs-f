"""Read a round's ``maps.toml`` into the schema, and the curated vaccine list it names.

Kept apart from :mod:`af.map.build` so the loading rules (relative paths, dates, which key means
what) can be read and tested on their own, and so a caller that already has a
:class:`~af.map.config.MapsConfig` need not touch TOML at all.

Relative paths in the file resolve against the file's own directory, never the working directory,
so a config means the same thing wherever it is run from.
"""

from __future__ import annotations

import datetime as dt
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from af.chart.sera import REPORT
from af.clades.snapshot import REPLACED, source_from_toml
from af.map.config import (
    NO_SEQUENCE_CHOICES,
    BlockOffsetConfig,
    ChainUntilConfig,
    ColouringConfig,
    ColumnBaseConfig,
    Defaults,
    FrameConfig,
    FrameShiftConfig,
    HideConfig,
    LegendConfig,
    LegendCountsConfig,
    MapConfig,
    MapsConfig,
    MoveConfig,
    MoveToConfig,
    NoteConfig,
    Preparation,
    RecordedFrameConfig,
    RotationConfig,
    TableOnlyBasesConfig,
    TitlesConfig,
    VaccineChooseConfig,
    VaccineDisableConfig,
    VaccineMarksFrom,
    WindowConfig,
    parse_substitutions,
)
from af.map.drawn import CARRIED
from af.map.new_antigens import NewAntigenTier, OutlineGreys
from af.map.pins import PinError, PinnedChart, PinsConfig, pinned_chart, read_table
from af.map.region import RegionConfig


class ConfigError(ValueError):
    """The round's maps config does not make sense. The message says which key."""


def _optional_date(row: Mapping[str, Any], where: str) -> dt.date | None:
    """A row's ``decided`` date if it has one. Vaccine rules predate dated decisions, so the
    date is optional there; the figure records null and the report says it is missing."""
    return _date(row["decided"], where) if "decided" in row else None


def _date(value: Any, where: str) -> dt.date:
    if isinstance(value, dt.date):
        return value
    if isinstance(value, str):
        try:
            return dt.date.fromisoformat(value)
        except ValueError as exc:
            raise ConfigError(f"{where}: {exc}") from exc
    raise ConfigError(f"{where}: expected a date, got {value!r}")


def _known(table: dict[str, Any], allowed: set[str], where: str) -> None:
    """A key nobody declares is a typo that would otherwise leave a setting at its default."""
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {', '.join(unknown)}")


def _path(value: str, base: Path) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else (base / p).resolve()


def _new_antigen_tier(t: Any, base: Path, where: str) -> NewAntigenTier:
    _known(
        t,
        {"name", "since", "outline_width", "reason", "colour", "previous_maps", "stored_new"},
        where,
    )
    previous = t.get("previous_maps", {})
    if not isinstance(previous, Mapping):
        raise ConfigError(f"{where}: previous_maps must be a table of map folder = dataset@version")
    try:
        return NewAntigenTier(
            name=str(t["name"]),
            since=_date(t["since"], where),
            outline_width=float(t["outline_width"]),
            reason=str(t["reason"]),
            previous_maps={str(k): str(v) for k, v in previous.items()},
            colour=str(t.get("colour", "black")),
            stored_new=_stored_new(t.get("stored_new"), where),
        )
    except ValueError as exc:
        raise ConfigError(f"{where}: {exc}") from exc


def _stored_new(value: Any, where: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(
            f"{where}: stored_new must be an integer (ae's T.new value), not {value!r}"
        )
    return value


_GREY_RULES = {"suppress": True, "outline": False}


def _outline_greys(t: Any, where: str) -> OutlineGreys:
    """``[new_antigen_outline_greys]``: per kind of grey point, "suppress" (no outline; Sarah,
    26 Oct 2026) or "outline" (as ae's TC reports drew it). Both keys required when the table is
    given, so the choice is written out (Q456a)."""
    if not isinstance(t, dict):
        raise ConfigError(f"{where} must be a table")
    _known(t, {"window_grey", "unpainted", "reason"}, where)
    rules = {}
    for key in ("window_grey", "unpainted"):
        if key not in t:
            raise ConfigError(f"{where}: {key} is required (suppress or outline)")
        if t[key] not in _GREY_RULES:
            raise ConfigError(f"{where}: {key} must be suppress or outline, not {t[key]!r}")
        rules[key] = _GREY_RULES[t[key]]
    return OutlineGreys(**rules)


def load_maps_config(path: Path) -> tuple[MapsConfig, Path]:
    """Read ``maps.toml``; return the config and the path of the curated vaccine list."""
    path = Path(path)
    base = path.resolve().parent
    with path.open("rb") as f:
        data = tomllib.load(f)
    _known(
        data,
        {
            "defaults",
            "frames",
            "maps",
            "vaccine_list",
            "vaccine_defaults",
            "vaccine_marks_from",
            "colouring",
            "af_data",
            "figures",
            "titles",
            "legends",
            "label_abbreviations",
            "new_antigen_outlines",
            "new_antigen_outline_greys",
            "non_ferret_sera",
            "pins",
            "legend_counts",
        },
        str(path),
    )

    d = data.get("defaults")
    if not d:
        raise ConfigError(f"{path}: no [defaults]")
    _known(
        d,
        {
            "must_show_since",
            "windows",
            "min_common_points",
            "previous_round",
            "orientation_reference",
            "drawn_frame",
        },
        "defaults",
    )
    windows = tuple(
        WindowConfig(
            w["name"], _date(w["since"], f"window {w.get('name')}") if "since" in w else None
        )
        for w in d.get("windows", ())
    )
    if not windows:
        raise ConfigError("defaults.windows: at least one window is needed")
    try:
        defaults = Defaults(
            must_show_since=_date(d["must_show_since"], "defaults.must_show_since"),
            windows=windows,
            min_common_points=int(d.get("min_common_points", 50)),
            previous_round=_path(d["previous_round"], base) if "previous_round" in d else None,
            orientation_reference=d.get("orientation_reference", "previous-round"),
            drawn_frame=d.get("drawn_frame", CARRIED),
        )
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc

    frames = []
    for i, f in enumerate(data.get("frames", ())):
        _known(f, {"subtype", "assay", "size"}, f"frames[{i}]")
        frames.append(FrameConfig(f["subtype"], float(f["size"]), f.get("assay")))
    if not frames:
        raise ConfigError("frames: at least one frame size is needed")
    legends = []
    for i, g in enumerate(data.get("legends", ())):
        keys = ("text_size", "row_pitch", "text_left", "padding")  # LegendConfig's order
        _known(g, {"subtype", "assay", *keys}, f"legends[{i}]")
        if missing := [k for k in keys if k not in g]:
            raise ConfigError(f"legends[{i}]: missing {', '.join(missing)}")
        legends.append(
            LegendConfig(
                g["subtype"],
                text_size=float(g["text_size"]),
                row_pitch=float(g["row_pitch"]),
                text_left=float(g["text_left"]),
                padding=float(g["padding"]),
                assay=g.get("assay"),
            )
        )

    pins = _pins(data.get("pins"), base)
    try:
        pin_rows = read_table(pins) if pins is not None else None
    except PinError as exc:
        raise ConfigError(str(exc)) from exc
    maps = []
    for m in data.get("maps", ()):
        maps.append(_map(m, base, pins, pin_rows))
    if not maps:
        raise ConfigError("maps: nothing to build")

    if "af_data" not in data:
        raise ConfigError(
            f"{path}: af_data (the acmacs-f-data checkout) is required: the non-ferret sera "
            "markers and the store colouring's matching rules are read from it"
        )
    if "vaccine_list" not in data:
        raise ConfigError(f"{path}: vaccine_list (the curated list) is required")
    if "titles" not in data:
        raise ConfigError(f"{path}: [titles] (lab names and assay words in map titles) is required")
    marks_from = _vaccine_marks_from(data, maps, base, str(path))
    if "figures" not in data:
        raise ConfigError(
            f"{path}: figures (the round's figures.toml, naming the font files) is required"
        )
    try:
        config = MapsConfig(
            defaults=defaults,
            frames=tuple(frames),
            maps=tuple(maps),
            vaccine_defaults=_path(data["vaccine_defaults"], base)
            if "vaccine_defaults" in data
            else None,
            vaccine_marks_from=marks_from,
            colouring=_colouring(data.get("colouring"), base),
            non_ferret_sera=data.get("non_ferret_sera", REPORT),
            af_data=_path(data["af_data"], base) if "af_data" in data else None,
            figures=_path(data["figures"], base),
            titles=_titles(data["titles"]),
            legends=tuple(legends),
            legend_counts=_legend_counts(data.get("legend_counts"), f"{path} [legend_counts]"),
            label_abbreviations=_path(data["label_abbreviations"], base)
            if "label_abbreviations" in data
            else None,
            new_antigen_outlines=tuple(
                _new_antigen_tier(t, base, f"{path} new_antigen_outlines[{k}]")
                for k, t in enumerate(data.get("new_antigen_outlines", ()))
            ),
            **(
                {
                    "new_antigen_outline_greys": _outline_greys(
                        data["new_antigen_outline_greys"], f"{path} [new_antigen_outline_greys]"
                    )
                }
                if "new_antigen_outline_greys" in data
                else {}
            ),
        )
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    return config, _path(data["vaccine_list"], base)


def _legend_counts(v: Any, where: str) -> LegendCountsConfig | None:
    """[legend_counts]: rule, reason, decided (af.map.config.LegendCountsConfig)."""
    if v is None:
        return None
    if not isinstance(v, dict):
        raise ConfigError(f"{where}: expected a table with rule, reason and decided")
    _known(v, {"rule", "reason", "decided"}, where)
    if missing := [k for k in ("rule", "reason", "decided") if k not in v]:
        raise ConfigError(f"{where}: missing {', '.join(missing)}")
    try:
        return LegendCountsConfig(str(v["rule"]), str(v["reason"]), str(v["decided"]))
    except ValueError as exc:
        raise ConfigError(f"{where}: {exc}") from exc


def _vaccine_marks_from(
    data: Mapping[str, Any], maps: list[MapConfig], base: Path, where: str
) -> VaccineMarksFrom | None:
    """``[vaccine_marks_from]``: round, reason, decided. The shipped marks replace af's own
    selection, so a selection rule beside them would be ignored silently: refused instead."""
    v = data.get("vaccine_marks_from")
    if v is None:
        return None
    w = f"{where} [vaccine_marks_from]"
    if not isinstance(v, Mapping):
        raise ConfigError(f"{w}: expected a table with round, reason and decided")
    _known(dict(v), {"round", "reason", "decided"}, w)
    if missing := [k for k in ("round", "reason", "decided") if k not in v]:
        raise ConfigError(f"{w}: missing {', '.join(missing)}")
    if "vaccine_defaults" in data:
        raise ConfigError(f"{w}: vaccine_defaults is af's own selection, unused with shipped marks")
    if ruled := [m.folder for m in maps if m.vaccine_disable or m.vaccine_choose]:
        raise ConfigError(
            f"{w}: vaccine_disable/vaccine_choose on {', '.join(ruled)} would not be used with "
            "shipped marks"
        )
    return VaccineMarksFrom(_path(v["round"], base), str(v["reason"]), _date(v["decided"], w))


_COLOURING_PATHS = ("nomenclature", "sequence_pin", "chart_names")


def _versions(v: Any) -> tuple[tuple[str, str], ...]:
    """``[colouring] versions``: a table of ``"kind/dataset" = "version"``, kept sorted."""
    if not isinstance(v, dict) or not all(isinstance(x, str) for x in v.values()):
        raise ConfigError('colouring.versions: a table of "kind/dataset" = "version" strings')
    return tuple(sorted(v.items()))


def _colouring(c: dict[str, Any] | None, base: Path) -> ColouringConfig:
    """``[colouring]``. Absent means the bring-up stand-in, which each figure's provenance names;
    present, ``source`` must be said outright."""
    if c is None:
        return ColouringConfig("stand-in")
    if "af_data" in c:
        raise ConfigError(
            "colouring.af_data has moved to the top-level af_data: one root for acmacs-f-data"
        )
    if "acmacs_data" in c:
        raise ConfigError(f"colouring.acmacs_data: {REPLACED}")
    _known(
        c,
        {
            "source",
            "chart_names_sha256",
            "clade_tables",
            "keep_dead_rows",
            "vaccine_layer_fills",
            "paint_clade",
            "versions",
            *_COLOURING_PATHS,
        },
        "colouring",
    )
    if "source" not in c:
        raise ConfigError("colouring: source is required (stand-in or store)")
    paths = {k: _path(c[k], base) for k in _COLOURING_PATHS if k in c}
    try:
        tables = (
            source_from_toml(c["clade_tables"], base, "colouring") if "clade_tables" in c else None
        )
        return ColouringConfig(
            c["source"],
            tables,
            **paths,
            chart_names_sha256=c.get("chart_names_sha256"),
            keep_dead_rows=c.get("keep_dead_rows", False),
            vaccine_layer_fills=c.get("vaccine_layer_fills", False),
            paint_clade=c.get("paint_clade", "evidence"),
            versions=_versions(c.get("versions", {})),
        )
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc


_MOVE_TO_KEYS = {
    "name",
    "reason",
    "decided",
    "movers",
    "movers_file",
    "mover_region",
    "region_reference",
    "region_frame_rotations",
    "region_select",
    "region_substitutions",
    "region_legend",
    "target",
    "reference",
    "reference_round",
    "max_stress_rise",
    "max_from_target",
    "relax",
    "frame_rotations",
}


def _position(row: dict[str, Any], at: str) -> tuple[float, float] | None:
    """``to_position``: [x, y] in the drawn frame the block's region is stated in."""
    if "to_position" not in row:
        return None
    v = row["to_position"]
    if not (isinstance(v, list) and len(v) == 2 and all(isinstance(c, int | float) for c in v)):
        raise ConfigError(f"{at}: to_position must be [x, y], got {v!r}")
    return (float(v[0]), float(v[1]))


def _optional(row: dict[str, Any], at: str) -> bool:
    """``optional``: a refusal of this rule is carried past, not a build error (design rule 3)."""
    value = row.get("optional", False)
    if not isinstance(value, bool):
        raise ConfigError(f"{at}: optional must be true or false, got {value!r}")
    return value


def _region(row: dict[str, Any], at: str, *, sera_ok: bool = False) -> RegionConfig | None:
    """``mover_region`` with its frame (af.map.region). The vertices mean nothing without the
    round they were read in and the rotations in force, so both are required with them."""
    keys = ("region_reference", "region_frame_rotations")
    optional = ("region_select", "region_substitutions", "region_legend")
    if "mover_region" not in row:
        if stray := [k for k in optional if k in row]:
            raise ConfigError(f"{at}: {stray[0]} without mover_region")
        if stray := [k for k in keys if k in row]:
            raise ConfigError(f"{at}: {stray[0]} without mover_region")
        return None
    for key in keys:
        if key not in row:
            raise ConfigError(
                f"{at}: mover_region needs {key} (the frame the vertices were read in)"
            )
    verts, rot = row["mover_region"], row["region_frame_rotations"]
    ok = isinstance(verts, list) and all(
        isinstance(v, list) and len(v) == 2 and all(isinstance(c, int | float) for c in v)
        for v in verts
    )
    if not ok:
        raise ConfigError(f"{at}: mover_region must be a list of [x, y] vertices, got {verts!r}")
    if not isinstance(rot, list) or not all(isinstance(r, str) for r in rot):
        raise ConfigError(f"{at}: region_frame_rotations must be a list of rotation names")
    subs = row.get("region_substitutions", [])
    if not isinstance(subs, list) or not all(isinstance(v, str) for v in subs):
        raise ConfigError(f'{at}: region_substitutions must be a list of strings like "189R"')
    legend = row.get("region_legend", "")
    if not isinstance(legend, str):
        raise ConfigError(f"{at}: region_legend must be a legend row's name")
    kind = str(row.get("region_select", "antigens"))
    if kind != "antigens" and not sera_ok:
        raise ConfigError(
            f"{at}: region_select = {kind!r}: only moves_to moves sera (Q477); moves and "
            "blocks work on antigens"
        )
    try:
        parse_substitutions(at, subs)
        return RegionConfig(
            tuple((float(x), float(y)) for x, y in verts),
            str(row["region_reference"]),
            tuple(rot),
            kind,
            tuple(subs),
            legend,
        )
    except ValueError as exc:
        raise ConfigError(f"{at}: {exc}") from exc


def _move_to(mv: dict[str, Any], base: Path, where: str) -> MoveToConfig:
    """One ``[[maps.moves_to]]`` row (af.map.config.MoveToConfig). Where the target comes from
    (``reference_round`` for "shipped", ``reference`` for [x, y]) and ``relax`` are required: what
    the coordinates mean and what the cost includes have to be in the record."""
    name = mv.get("name", "?")
    at = f"{where} move_to {name!r}"
    _known(mv, _MOVE_TO_KEYS, f"{where} move_to")
    for key in ("name", "reason", "decided", "target", "max_stress_rise", "max_from_target",
                "relax"):  # fmt: skip
        if key not in mv:
            raise ConfigError(f"{at}: needs {key}")
    if not isinstance(mv["relax"], bool):
        raise ConfigError(f"{at}: relax must be true or false, got {mv['relax']!r}")
    target = mv["target"]
    if isinstance(target, list):
        if len(target) != 2 or not all(isinstance(v, int | float) for v in target):
            raise ConfigError(f'{at}: target must be "shipped" or [x, y], got {target!r}')
        target = (float(target[0]), float(target[1]))
    elif not isinstance(target, str):
        raise ConfigError(f'{at}: target must be "shipped" or [x, y], got {target!r}')
    rotations = mv.get("frame_rotations")
    if rotations is not None and (
        not isinstance(rotations, list) or not all(isinstance(r, str) for r in rotations)
    ):
        raise ConfigError(f"{at}: frame_rotations must be a list of rotation names")
    try:
        cfg = MoveToConfig(
            str(mv["name"]),
            str(mv["reason"]),
            _date(mv["decided"], at),
            tuple(mv.get("movers", ())),
            target,
            str(mv["reference"]) if "reference" in mv else None,
            float(mv["max_stress_rise"]),
            float(mv["max_from_target"]),
            mv["relax"],
            _path(mv["movers_file"], base) if "movers_file" in mv else None,
            tuple(rotations) if rotations is not None else None,
            _path(mv["reference_round"], base) if "reference_round" in mv else None,
            _region(mv, at, sera_ok=True),
        )
        cfg.load_movers()  # none, or both movers and movers_file: refused here, not at build
    except (ValueError, OSError) as exc:
        raise ConfigError(f"{where} {exc}") from exc
    return cfg


def _pins(p: Any, base: Path) -> PinsConfig | None:
    """``[pins]``: the round's pin table (af.map.pins) and which of its columns say what."""
    if p is None:
        return None
    keys = ("path", "sha256", "root", "key", "chart", "sha1")
    _known(p, set(keys), "pins")
    if missing := [k for k in keys if k not in p]:
        raise ConfigError(f"pins: missing {', '.join(missing)}")
    return PinsConfig(
        _path(p["path"], base), str(p["sha256"]).lower(), _path(p["root"], base),
        p["key"], p["chart"], p["sha1"],
    )  # fmt: skip


def _pinned(
    m: dict[str, Any], pins: PinsConfig | None, rows: dict[str, dict[str, str]] | None, where: str
) -> PinnedChart | None:
    """A map's ``pinned = true``: its chart, from its row of the round's pin table."""
    if "pinned" not in m:
        return None
    if m["pinned"] is not True:
        raise ConfigError(f"{where}: pinned must be true (or left out), got {m['pinned']!r}")
    if pins is None or rows is None:
        raise ConfigError(f"{where}: pinned = true needs the round's [pins] table")
    try:
        return pinned_chart(pins, rows, m["folder"])
    except PinError as exc:
        raise ConfigError(f"{where}: {exc}") from exc


def _may_hide(table: dict[str, Any], where: str) -> tuple[str, ...]:
    """A frame's may_hide: distinct, non-empty designations (af.map.config.FrameShiftConfig)."""
    may_hide = table.get("may_hide", [])
    if not isinstance(may_hide, list) or not all(isinstance(d, str) and d for d in may_hide):
        raise ConfigError(f"{where} may_hide: a list of designations")
    if len(set(may_hide)) != len(may_hide):
        raise ConfigError(f"{where} may_hide: a designation is listed twice")
    return tuple(may_hide)


def _map(
    m: dict[str, Any],
    base: Path,
    pins: PinsConfig | None = None,
    pin_rows: dict[str, dict[str, str]] | None = None,
) -> MapConfig:
    where = f"map {m.get('folder', '?')}"
    _known(
        m,
        {
            "folder",
            "clade_scheme",
            "chain",
            "chain_until",
            "scheme_stand_in",
            "layout_stand_in",
            "pinned",
            "colouring",
            "non_ferret_sera",
            "clade_tables",
            "title",
            "column_bases",
            "table_only_bases",
            "moves",
            "moves_to",
            "blocks",
            "hides",
            "rotations",
            "frame_shift",
            "frame",
            "vaccine_disable",
            "vaccine_choose",
            "hand_labels",
            "note",
        },
        where,
    )
    moves = []
    for mv in m.get("moves", ()):
        _known(
            mv,
            {
                "name",
                "reason",
                "decided",
                "movers",
                "movers_file",
                "mover_region",
                "region_reference",
                "region_frame_rotations",
                "region_select",
                "region_substitutions",
                "region_legend",
                "optional",
                "target_legend",
                "max_stress_rise",
                "max_from_target",
                "min_target_points",
            },
            f"{where} move",
        )
        moves.append(
            MoveConfig(
                mv["name"],
                mv["reason"],
                _date(mv["decided"], f"{where} move {mv['name']}"),
                tuple(mv.get("movers", ())),
                mv["target_legend"],
                float(mv["max_stress_rise"]),
                float(mv["max_from_target"]),
                int(mv.get("min_target_points", 5)),
                _path(mv["movers_file"], base) if "movers_file" in mv else None,
                _region(mv, f"{where} move {mv['name']}"),
                _optional(mv, f"{where} move {mv['name']}"),
            )
        )
    moves_to = [_move_to(mv, base, where) for mv in m.get("moves_to", ())]
    blocks = []
    for b in m.get("blocks", ()):
        _known(
            b,
            {
                "name",
                "reason",
                "decided",
                "movers",
                "movers_file",
                "mover_region",
                "region_reference",
                "region_frame_rotations",
                "region_select",
                "region_substitutions",
                "region_legend",
                "optional",
                "shift",
                "derived_from",
                "to",
                "to_position",
                "target_legend",
                "settled_against",
                "max_stress_rise",
                "settled_within",
                "min_settled",
                "max_other_move",
            },
            f"{where} block",
        )
        shift = b.get("shift")
        position = _position(b, f"{where} block {b['name']}")
        if position is not None:
            if any(k in b for k in ("to", "shift", "derived_from")) or "mover_region" not in b:
                raise ConfigError(
                    f"{where} block {b['name']}: to_position computes the shift from a location "
                    "in the region's frame: give mover_region, and no to, shift or derived_from"
                )
        elif "to" in b:
            from af.map.curate import TO_TARGET_MEDIAN

            if b["to"] != TO_TARGET_MEDIAN:
                raise ConfigError(
                    f"{where} block {b['name']}: to must be {TO_TARGET_MEDIAN!r}, not {b['to']!r}"
                )
            if "shift" in b or "derived_from" in b:
                raise ConfigError(
                    f"{where} block {b['name']}: to = {b['to']!r} computes the shift; "
                    "give no shift or derived_from"
                )
        elif not (isinstance(shift, list) and len(shift) == 2):
            raise ConfigError(f"{where} block {b['name']}: shift must be [dx, dy]")
        elif "derived_from" not in b:
            raise ConfigError(f"{where} block {b['name']}: a fixed shift needs derived_from")
        blocks.append(
            BlockOffsetConfig(
                b["name"],
                b["reason"],
                _date(b["decided"], f"{where} block {b['name']}"),
                tuple(b.get("movers", ())),
                (float(shift[0]), float(shift[1])) if shift is not None else None,
                b.get("derived_from"),
                b.get("target_legend", ""),
                float(b["max_stress_rise"]),
                float(b["settled_within"]),
                int(b["min_settled"]),
                float(b["max_other_move"]),
                _path(b["movers_file"], base) if "movers_file" in b else None,
                b.get("to"),
                b.get("settled_against", "start" if position is not None else "target"),
                _region(b, f"{where} block {b['name']}"),
                _optional(b, f"{where} block {b['name']}"),
                position,
            )
        )
    column_bases = []
    for c in m.get("column_bases", ()):
        _known(c, {"name", "reason", "decided", "sera", "value"}, f"{where} column_bases")
        column_bases.append(
            ColumnBaseConfig(
                c["name"],
                c["reason"],
                _date(c["decided"], f"{where} column_bases {c['name']}"),
                tuple(c["sera"]),
                float(c["value"]),
            )
        )
    table_only = None
    if (tb := m.get("table_only_bases")) is not None:
        _known(tb, {"name", "reason", "decided"}, f"{where} table_only_bases")
        if missing := [k for k in ("name", "reason", "decided") if not tb.get(k)]:
            raise ConfigError(f"{where} table_only_bases: missing {', '.join(missing)}")
        table_only = TableOnlyBasesConfig(
            tb["name"], tb["reason"], _date(tb["decided"], f"{where} table_only_bases {tb['name']}")
        )
    hides = []
    for h in m.get("hides", ()):
        _known(
            h,
            {"name", "reason", "decided", "designations", "designations_file", "preparations",
             "preparations_file", "substitutions", "no_sequence"},
            f"{where} hide",
        )  # fmt: skip
        preparations = []
        for k, pr in enumerate(h.get("preparations", ())):
            if not isinstance(pr, dict):
                raise ConfigError(f"{where} hide {h['name']} preparations[{k}]: expected a table")
            _known(pr, {"designation", "passage"}, f"{where} hide {h['name']} preparations[{k}]")
            fields = ("designation", "passage")
            if not all(isinstance(pr.get(x), str) and pr.get(x) for x in fields):
                raise ConfigError(
                    f"{where} hide {h['name']} preparations[{k}]: designation and passage, both"
                )
            preparations.append(Preparation(pr["designation"], pr["passage"]))
        substitutions = tuple(h.get("substitutions", ()))
        no_sequence = h.get("no_sequence", "")
        if not all(isinstance(s, str) for s in substitutions):
            raise ConfigError(f'{where} hide {h["name"]}: substitutions are strings, e.g. "159Y"')
        if substitutions and not no_sequence:
            # Design rule 4: the choice decides which viruses the page shows, so it is stated in
            # the config, never defaulted. "keep" is a legitimate answer; it has to be written.
            raise ConfigError(
                f"{where} hide {h['name']}: a hide by sequence must say no_sequence: one of "
                + ", ".join(NO_SEQUENCE_CHOICES)
            )
        if no_sequence and no_sequence not in NO_SEQUENCE_CHOICES:
            raise ConfigError(
                f"{where} hide {h['name']}: no_sequence {no_sequence!r}: one of "
                + ", ".join(NO_SEQUENCE_CHOICES)
            )
        if not substitutions and "no_sequence" in h:
            raise ConfigError(
                f"{where} hide {h['name']}: no_sequence is for a hide by sequence; this rule has "
                "no substitutions"
            )
        has_list = bool(h.get("designations") or "designations_file" in h or preparations
                        or "preparations_file" in h)  # fmt: skip
        if substitutions and has_list and no_sequence != "designations":
            # The list would otherwise hide points the predicate had already judged, which is the
            # silent inheritance Q222 forbids: say so, or keep them as separate rules.
            raise ConfigError(
                f"{where} hide {h['name']}: a hide by sequence that also carries a list must say "
                'no_sequence = "designations" (the list then applies only where af has no '
                "sequence); for a plain union, make them separate rules"
            )
        if no_sequence == "designations" and not has_list:
            raise ConfigError(
                f'{where} hide {h["name"]}: no_sequence = "designations" falls back to this '
                "rule's own list, and it has none"
            )
        rule = HideConfig(
            h["name"],
            h["reason"],
            _date(h["decided"], f"{where} hide {h['name']}"),
            tuple(h.get("designations", ())),
            _path(h["designations_file"], base) if "designations_file" in h else None,
            tuple(preparations),
            _path(h["preparations_file"], base) if "preparations_file" in h else None,
            substitutions,
            no_sequence,
        )
        try:  # a predicate that cannot be read fails here, not in the middle of a build
            rule.load_substitutions()
        except ValueError as exc:
            raise ConfigError(f"{where}: {exc}") from exc
        hides.append(rule)
    rotations = []
    for r in m.get("rotations", ()):
        _known(
            r, {"name", "reason", "decided", "degrees", "reference", "reflect"}, f"{where} rotation"
        )
        if "reference" not in r:
            raise ConfigError(
                f"{where} rotation {r.get('name')!r}: needs reference, the previous round it was "
                "decided against (it turns the map from that round's orientation)"
            )
        rotations.append(
            RotationConfig(
                r["name"],
                r["reason"],
                _date(r["decided"], f"{where} rotation {r['name']}"),
                float(r["degrees"]),
                str(r["reference"]),
                bool(r.get("reflect", False)),
            )
        )
    shift = None
    if (fs := m.get("frame_shift")) is not None:
        _known(fs, {"name", "reason", "decided", "dx", "dy", "may_hide"}, f"{where} frame_shift")
        may_hide = _may_hide(fs, f"{where} frame_shift")
        shift = FrameShiftConfig(
            fs["name"],
            fs["reason"],
            _date(fs["decided"], f"{where} frame_shift {fs['name']}"),
            float(fs["dx"]),
            float(fs["dy"]),
            may_hide,
        )
    given = None
    if (fr := m.get("frame")) is not None:
        _known(fr, {"name", "reason", "decided", "x", "y", "may_hide"}, f"{where} frame")
        if missing := [k for k in ("name", "reason", "decided", "x", "y") if k not in fr]:
            raise ConfigError(f"{where} frame: missing {', '.join(missing)}")
        given = RecordedFrameConfig(
            fr["name"], fr["reason"], _date(fr["decided"], f"{where} frame {fr['name']}"),
            float(fr["x"]), float(fr["y"]), _may_hide(fr, f"{where} frame"),
        )  # fmt: skip
    disable = []
    for v in m.get("vaccine_disable", ()):
        _known(v, {"name", "reason", "passage", "optional", "decided"}, f"{where} vaccine_disable")
        disable.append(
            VaccineDisableConfig(
                v["name"],
                v["reason"],
                v.get("passage", "any"),
                bool(v.get("optional", False)),
                _optional_date(v, f"{where} vaccine_disable {v['name']}"),
            )
        )
    choose = []
    for v in m.get("vaccine_choose", ()):
        _known(
            v,
            {"name", "reason", "passage_class", "passage", "optional", "decided"},
            f"{where} vaccine_choose",
        )
        choose.append(
            VaccineChooseConfig(
                v["name"],
                v["reason"],
                v["passage_class"],
                v["passage"],
                bool(v.get("optional", False)),
                _optional_date(v, f"{where} vaccine_choose {v['name']}"),
            )
        )
    until = None
    if "chain_until" in m:
        u = m["chain_until"]
        _known(u, {"table", "reason", "decided"}, f"{where} chain_until")
        until = ChainUntilConfig(
            u["table"], u["reason"], _date(u["decided"], f"{where} chain_until")
        )
    note = None
    if "note" in m:
        n = m["note"]
        if not isinstance(n, Mapping):
            raise ConfigError(f"{where} note: expected a table with text, reason and decided")
        _known(dict(n), {"text", "reason", "decided"}, f"{where} note")
        text = n.get("text")
        if not isinstance(text, list) or not all(isinstance(t, str) for t in text):
            raise ConfigError(f"{where} note: text must be a list of strings")
        try:
            note = NoteConfig(
                tuple(text), str(n.get("reason", "")), _date(n["decided"], f"{where} note")
            )
        except KeyError as exc:
            raise ConfigError(f"{where} note: no {exc.args[0]}") from exc
        except ValueError as exc:
            raise ConfigError(f"{where} {exc}") from exc
    return MapConfig(
        folder=m["folder"],
        clade_scheme=m["clade_scheme"],
        chain=m.get("chain"),
        chain_until=until,
        layout_stand_in=_path(m["layout_stand_in"], base) if "layout_stand_in" in m else None,
        pinned=_pinned(m, pins, pin_rows, where),
        scheme_stand_in=_path(m["scheme_stand_in"], base) if "scheme_stand_in" in m else None,
        title=m.get("title"),
        column_bases=tuple(column_bases),
        table_only_bases=table_only,
        moves=tuple(moves),
        moves_to=tuple(moves_to),
        blocks=tuple(blocks),
        hides=tuple(hides),
        rotations=tuple(rotations),
        frame_shift=shift,
        frame=given,
        vaccine_disable=tuple(disable),
        vaccine_choose=tuple(choose),
        colouring=m.get("colouring"),
        non_ferret_sera=m.get("non_ferret_sera"),
        clade_tables=(
            source_from_toml(m["clade_tables"], base, where) if "clade_tables" in m else None
        ),
        hand_labels=_path(m["hand_labels"], base) if "hand_labels" in m else None,
        note=note,
    )


def _titles(t: Any) -> TitlesConfig:
    if not isinstance(t, Mapping):
        raise ConfigError("titles: expected a table")
    _known(dict(t), {"labs", "assays", "assay_subtypes"}, "titles")
    for key in ("labs", "assays"):
        table = t.get(key, {})
        if not isinstance(table, Mapping) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in table.items()
        ):
            raise ConfigError(f"titles.{key}: expected a table of strings")
    subtypes = t.get("assay_subtypes", [])
    if not isinstance(subtypes, list) or not all(isinstance(s, str) for s in subtypes):
        raise ConfigError("titles.assay_subtypes: expected a list of subtype names")
    return TitlesConfig(dict(t.get("labs", {})), dict(t.get("assays", {})), tuple(subtypes))


def load_vaccine_list(path: Path) -> dict[str, list[Any]]:
    """The curated vaccine list, as its tables.

    Kept as a mapping rather than flattened: the transition-period file holds a table per subtype
    plus "-disabled", "-seasonal" and historical tables, and flattening them marks superseded and
    other-subtype strains as vaccines. The caller picks the table for the chart's subtype.
    """
    from af.map.vaccines import read_org_vaccine_tables

    path = Path(path)
    if path.suffix == ".py":
        return {k: list(v) for k, v in read_org_vaccine_tables(path.read_text()).items()}
    raise ConfigError(f"{path}: unsupported vaccine list format")
