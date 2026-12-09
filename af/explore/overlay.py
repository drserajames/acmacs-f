"""A variant's keys laid over a production chain config: the bridge between explore and produce.

An explore variant is written in the SAME keys as a production chain config (TWO-MODE proposal,
9 Dec 2026), so promoting a variant means copying its keys into the round's chain file, with no
rewriting. This module makes that literal: the variant is a partial chain file, laid over the
base, and the result is validated by the one schema production uses (`ChainSettings`, through
`af.util.config.parse_config`). So a key the schema does not know is refused with its dotted
path (design rule 1), every problem is listed at once, and a variant cannot use a key production
would not read.

Merging rules, each chosen so the overlay equals a hand-edit of the base file:
- tables merge key by key, recursively;
- anything else in the variant REPLACES the base's value, arrays included (`[[select.remove]]`,
  `[[reference]]`, `exclude`): appending could never take a base rule out, and a hand-edit that
  states an array states all of it.

That second rule has a sharp edge, and the page prints it rather than leaving it here: a variant
stating one `[[adjust_column_bases]]` row drops EVERY row the base had. 06-v5 walked into it on
9 Dec 2026 — a prediction that all 68 sera would move by exactly the stated amount, and 67 of
them moving in both directions instead, because the base's own `remove_forced` rule had gone
with it. `Overlay.replaced_lists` records what a variant replaced, with both row counts, so the
page can say so before any number is read.

`common` variants are laid over the base BEFORE the variant and belong to BOTH arms of a
comparison (`--window` is the one that exists). They are kept apart from the variant because
they are not what is being tested: they change what is compared, and the control arm must get
them too, or the two arms are different datasets and the comparison means nothing.

Paths: a relative path is resolved against the directory of the file that states it (as
`af.util.config` does for one file). The base's are made absolute before the merge, so the
effective config means the same thing wherever it is written. A RELATIVE PATH IN THE VARIANT IS
REFUSED: resolving it against the base's directory would be silent and wrong, and resolving it
against the variant's would make the variant mean something else once copied into the round's
chain file. Write it absolute (or `~/...`).

The effective config is written as TOML (`effective_toml`) so it can be read by the normal
`load_chain_config`, which carries production's other checks (explicit `minimum_column_basis`,
store tables). The writer covers the value types a chain file holds, and the text is read back
and compared to the merged mapping before it is used: a value it cannot write faithfully is an
error, never an approximation.

WHERE that file is written would otherwise change what it MEANS, which is the same silent-wrong
fault the relative-path refusal exists to stop (07-chains-v19's review, 9 Dec 2026). A chain
config takes two things from its own location, both through `af.chain.config.data_root`, which
walks up to the directory holding `chains/`:

- `[select] non_ferret_markers`, when the file does not state it: `<data root>/rules/sera/
  non_ferret_markers.tsv`, whose contents and sha go into the map's `SeraPolicy`;
- the matcher's rules, for `[select] by_sequence` (either spelling).

So an effective file in a scratch directory either fails for want of a `chains/` above it or,
written under some OTHER data repo, silently reads THAT repo's markers. `overlay` therefore
resolves both against the BASE's location at merge time: the markers path is pinned into the
merged mapping (absolute, unless the files already state one), and a base that uses
A sequence rule is REFUSED, because the matcher's rules have no config key to pin them with
and explore must not guess a data root. `write_effective` then refuses to write anywhere with a
`chains/` directory above it, so nothing can resolve against the wrong tree by accident.

The dataset a chain belongs to also comes from the config's path in production
(`af.chain.__main__.dataset_from_path`), never from `[tables] dataset` alone. Explore does not
write to a store, but it must not borrow a production dataset name for its work area either, so
`Overlay.dataset` carries the base's and `explore_dataset` derives a distinct one from it.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import tomllib
import types
import typing
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_args, get_origin

from af.chain.__main__ import dataset_from_path
from af.chain.config import ChainSettings, data_root
from af.util.config import ConfigError, parse_config


class OverlayError(ValueError):
    """The variant cannot be laid over the base (refused before anything runs)."""


@dataclass(frozen=True)
class Overlay:
    """The merged mapping (paths absolute, location-dependent keys pinned), what it parses to,
    the two files it came from, and the production dataset the base belongs to."""

    base: Path
    variant: Path
    merged: dict[str, Any]
    settings: ChainSettings
    dataset: str
    # Lists the variant REPLACED, with how many rows each side had: `{key: (base, variant)}`.
    # A list in a variant replaces the base's whole list rather than appending to it — that is
    # the only rule under which a variant can take a rule away — but it means a variant adding
    # one `[[adjust_column_bases]]` row silently drops every row the base had. That is a trap
    # worth naming: 06-v5 walked into it on 9 Dec, predicting every serum would move by exactly
    # the stated amount and finding 67 of 68 moving by assorted amounts, because the base's own
    # `remove_forced` rule had gone with it. The comparison page prints this.
    replaced_lists: dict[str, Any] = field(default_factory=dict)
    # Variants laid over the base before `variant`, belonging to BOTH arms (`--window`).
    common: tuple[Path, ...] = ()

    def explore_dataset(self, name: str) -> str:
        """A dataset name for this run's work area: never the production one (07's review)."""
        if not name or "/" in name:
            raise OverlayError(f"explore run name must be one path segment, not {name!r}")
        return f"{self.dataset}/explore-{name}"


def read_toml(path: Path) -> dict[str, Any]:
    """A TOML file as a mapping; a missing file or a syntax error is fatal (design rule 4)."""
    with Path(path).open("rb") as file:
        try:
            return tomllib.load(file)
        except tomllib.TOMLDecodeError as error:
            raise ConfigError(path, [f"TOML syntax: {error}"]) from error


def overlay(base: Path, variant: Path, *, common: Sequence[Path] = ()) -> Overlay:
    """Lay `variant` over `base` and validate the result as a chain config.

    `common` is laid over the base BEFORE the variant and belongs to both arms of a comparison
    — `--window` is the one that exists. It is kept separate from the variant rather than
    folded into it because it is not the thing being tested: it changes what is compared, and
    the control arm must get it too or the comparison is of two different datasets.

    The dataset name comes from `base`'s own path, so the base must stay where production keeps
    it. Writing a windowed copy into the work area and overlaying THAT would lose the name (and
    with it the sera rules the path resolves): tried on 9 Dec 2026, refused by
    `dataset_from_path`, and this argument is the fix.
    """
    base, variant = Path(base).resolve(), Path(variant).resolve()
    common = tuple(Path(p).resolve() for p in common)
    base_data = _absolute_paths(read_toml(base), ChainSettings, base.parent)
    merged = base_data
    for path in (*common, variant):
        data = read_toml(path)
        relative = _relative_paths(data, ChainSettings, "")
        if relative:
            raise ConfigError(
                path,
                [
                    f"{key}: relative path {value!r}; a variant states paths absolute"
                    " (af.explore.overlay)"
                    for key, value in relative
                ],
            )
        merged = deep_merge(merged, data, ChainSettings)
    _refuse_sequence_rules(base, variant, merged)
    merged = _pin_markers(base, merged)
    sources = " + ".join(str(p) for p in (base, *common, variant))
    settings = parse_config(merged, ChainSettings, base_dir=base.parent, source=sources)
    return Overlay(
        base,
        variant,
        merged,
        settings,
        dataset_from_path(base),
        replaced_lists(base_data, read_toml(variant)),
        common,
    )


def replaced_lists(base_data: dict[str, Any], variant_data: dict[str, Any]) -> dict[str, Any]:
    """Which of the base's non-empty lists the variant replaced, and the two row counts.

    Only lists the base actually had: replacing nothing takes nothing away, so it is not worth
    a line on the page. Nested one level, because a chain file's rule lists live either at the
    top (`[[adjust_column_bases]]`) or under one table (`[select] [[remove]]`).
    """
    out: dict[str, Any] = {}
    for key, value in variant_data.items():
        was = base_data.get(key)
        if isinstance(value, list) and isinstance(was, list) and was:
            out[key] = {"base": len(was), "variant": len(value)}
        elif isinstance(value, dict) and isinstance(was, dict):
            for inner, rows in replaced_lists(was, value).items():
                out[f"{key}.{inner}"] = rows
    return out


def _refuse_sequence_rules(base: Path, variant: Path, merged: dict[str, Any]) -> None:
    """`[select] by_sequence` needs the matcher's rules, which production finds from the
    config's own location and no key can pin. Explore refuses rather than guess a data root."""
    sel = merged.get("select", {})
    if sel.get("by_sequence") or sel.get("remove_by_sequence"):
        raise ConfigError(
            f"{base} + {variant}",
            [
                "select.remove_by_sequence: explore cannot run a config with sequence rules"
                " (their matcher rules come from the data repo the chain file lives in, and no"
                " key states them). To explore this map without them, the variant sets both"
                ' "remove_by_sequence = []" and "sequences = {}" under [select] (Selection'
                " refuses pinned sequences with no rule) — but then neither arm includes those"
                " removals, and promoting the variant must not carry that emptying into the"
                " round's config"
            ],
        )


def _pin_markers(base: Path, merged: dict[str, Any]) -> dict[str, Any]:
    """The non-ferret markers file as the BASE's location resolves it, written into the mapping
    so the effective file cannot pick up another data repo's (07-chains-v19's review)."""
    select = merged.get("select", {})
    if not isinstance(select, dict):
        return merged  # not a table: parse_config reports it
    if select.get("non_ferret_markers") is not None:
        return merged
    root = data_root(base)
    if root is None:
        raise ConfigError(
            base,
            [
                "select.non_ferret_markers: not stated, and no chains/ directory above the base"
                " config to resolve it from"
            ],
        )
    markers = root / "rules" / "sera" / "non_ferret_markers.tsv"
    if not markers.is_file():
        raise ConfigError(base, [f"select.non_ferret_markers: {markers} does not exist"])
    return deep_merge(merged, {"select": {"non_ferret_markers": str(markers)}}, ChainSettings)


def deep_merge(
    base: dict[str, Any], variant: dict[str, Any], schema: type | None = None
) -> dict[str, Any]:
    """`variant` over `base`. Neither input is modified.

    A TOML table is merged key by key only where the SCHEMA says it is a structure — a nested
    dataclass such as `[options]` or `[select]`. A table that is a schema field's VALUE, such as
    `[select] sequences` (`dict[str, str]`), replaces the base's, like an array: otherwise an
    explicitly empty table could never clear one, and `sequences = {}` would silently keep the
    base's pins. Without a schema every table is merged structurally, which is what the markers
    pin wants.
    """
    out = dict(base)
    fields = _dataclass_fields(schema)
    for key, value in variant.items():
        both_tables = isinstance(value, dict) and isinstance(out.get(key), dict)
        structural = both_tables and (schema is None or key in fields)
        out[key] = deep_merge(out[key], value, fields.get(key)) if structural else value
    return out


def _dataclass_fields(schema: type | None) -> dict[str, type]:
    """The schema's fields that are themselves dataclasses, by name: the tables that merge."""
    if schema is None:
        return {}
    if not (dataclasses.is_dataclass(schema) and isinstance(schema, type)):
        return {}
    hints = typing.get_type_hints(schema)
    out = {}
    for f in dataclasses.fields(schema):
        for option in _options(hints[f.name]):
            if dataclasses.is_dataclass(option) and isinstance(option, type):
                out[f.name] = option
    return out


# --- paths -------------------------------------------------------------------------------------


def _path_hint(hint: Any) -> str | None:
    """What a field's annotation says about paths: "path", "dataclass", "list" or None.

    A container this does not walk but that COULD hold a Path is an error, not a None: a future
    `dict[str, Path]` in the schema would otherwise slip past the relative-path refusal silently
    (07-chains-v19's review). `ChainSettings` has no such field today, and this keeps it that way.
    """
    if hint is Path:
        return "path"
    if dataclasses.is_dataclass(hint) and isinstance(hint, type):
        return "dataclass"
    if get_origin(hint) in (list, tuple):
        return "list"
    if _holds_path(hint):
        raise OverlayError(
            f"af.explore.overlay does not walk {hint!r} for paths: teach _path_hint about it"
        )
    return None


def _holds_path(hint: Any) -> bool:
    """Does this annotation have a Path anywhere inside it?"""
    if hint is Path:
        return True
    args = get_args(hint)
    if any(_holds_path(a) for a in args):
        return True
    return bool(
        dataclasses.is_dataclass(hint)
        and isinstance(hint, type)
        and any(_holds_path(h) for h in typing.get_type_hints(hint).values())
    )


def _options(hint: Any) -> tuple[Any, ...]:
    if get_origin(hint) in (typing.Union, types.UnionType):
        return tuple(a for a in get_args(hint) if a is not type(None))
    return (hint,)


def _walk(data: Any, schema: type, key: str, visit: typing.Callable[[str, str], str | None]) -> Any:
    """A copy of `data` with every Path-typed value passed through `visit(key, value)`; keys the
    schema does not declare are kept as they are (parse_config refuses them, with their path)."""
    if not isinstance(data, dict):
        return data
    hints = typing.get_type_hints(schema)
    names = {f.name for f in dataclasses.fields(schema) if f.init}
    out = {}
    for name, value in data.items():
        out[name] = (
            _walk_value(value, hints[name], f"{key}.{name}" if key else name, visit)
            if name in names
            else value
        )
    return out


def _walk_value(
    value: Any, hint: Any, key: str, visit: typing.Callable[[str, str], str | None]
) -> Any:
    for option in _options(hint):
        kind = _path_hint(option)
        if kind == "path" and isinstance(value, str):
            new = visit(key, value)
            return value if new is None else new
        if kind == "dataclass" and isinstance(value, dict):
            return _walk(value, option, key, visit)
        if kind == "list" and isinstance(value, list):
            args = get_args(option)
            item = args[0] if args else Any
            return [_walk_value(v, item, f"{key}[{i}]", visit) for i, v in enumerate(value)]
    return value


def _is_relative(value: str) -> bool:
    return not Path(value).expanduser().is_absolute()


def _relative_paths(data: dict[str, Any], schema: type, key: str) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []

    def visit(k: str, v: str) -> None:
        if _is_relative(v):
            found.append((k, v))
        return None

    _walk(data, schema, key, visit)
    return found


def _absolute_paths(data: dict[str, Any], schema: type, base_dir: Path) -> dict[str, Any]:
    def visit(_: str, v: str) -> str | None:
        return str((base_dir / v).resolve()) if _is_relative(v) else None

    return typing.cast(dict[str, Any], _walk(data, schema, "", visit))


# --- writing the effective config ----------------------------------------------------------------


def write_effective(result: Overlay, path: Path) -> Path:
    """Write the effective config to `path`, which must have no `chains/` directory above it.

    A chain config under a `chains/` tree takes meaning from that tree (`data_root`): writing an
    explore run's config under one would make it resolve against a data repo nobody chose. The
    keys that depend on it are pinned by `overlay`, so the refusal is belt and braces, and it is
    cheap: a scratch area never looks like a data repo unless something has gone wrong.
    """
    path = Path(path).resolve()
    if (root := data_root(path)) is not None:
        raise OverlayError(
            f"{path} is inside the data repo {root}: an explore config goes in a scratch area,"
            " not under a chains/ tree"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(effective_toml(result.merged))
    return path


def effective_toml(merged: dict[str, Any]) -> str:
    """`merged` as TOML text, read back and compared before it is returned."""
    text = _table(merged, [])
    if tomllib.loads(text) != merged:
        raise OverlayError("the effective config does not survive being written as TOML")
    return text


def _scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        if isinstance(value, float) and value != value:  # NaN
            raise OverlayError("a NaN in a chain config cannot be written")
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)  # a JSON string is a TOML basic string
    if isinstance(value, (datetime.date, datetime.datetime, datetime.time)):
        return value.isoformat()
    if isinstance(value, list):
        return "[" + ", ".join(_scalar(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_key(k)} = {_scalar(v)}" for k, v in value.items()) + "}"
    raise OverlayError(f"cannot write {type(value).__name__} as TOML")


def _key(name: str) -> str:
    bare = name and all(c.isalnum() or c in "-_" for c in name) and name.isascii()
    return name if bare else json.dumps(name)


def _is_table_array(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(v, dict) for v in value)


def _table(data: dict[str, Any], path: list[str]) -> str:
    lines: list[str] = []
    nested: list[str] = []
    for name, value in data.items():
        here = [*path, _key(name)]
        if isinstance(value, dict):
            nested.append(f"\n[{'.'.join(here)}]\n" + _table(value, here))
        elif _is_table_array(value):
            for item in value:
                nested.append(f"\n[[{'.'.join(here)}]]\n" + _table(item, here))
        else:
            lines.append(f"{_key(name)} = {_scalar(value)}")
    return "\n".join(lines) + ("\n" if lines else "") + "".join(nested)
