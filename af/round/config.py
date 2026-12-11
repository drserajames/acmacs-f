"""``round.toml``: the schema, and finding the round a command was run in.

Every key is declared (af.util.config): an unknown key or a missing required one is an error,
all reported at once. Relative paths are resolved against the round folder.

    release = "fe9421ae3673"          # the af release that draws this round
    [paths]
    releases = "/…/af-releases"       # holds <release>/bin/af
    store = "/…/store"                # the store the pins name; read only
    [guards]                          # each stated, true or false: none is assumed
    store_untouched = true            # the store gains or changes no file while a verb runs
    drawn_at_pins = true              # after maps: every figure at its chain's pin
    no_pinned_maps = true             # the maps config may hold no pinned (AD/ae) chart
    [pins]                            # dataset = version; the round's only link to the store
    "chains/<lab>/<dataset>/<name>" = "<version>"
    "serology/<dataset>" = "<version>"  # every kind a figure cites is pinned (Q709, Q711)
    [maps.main]                       # one table per variant; a lone variant needs no name
    config = "config/maps.toml"
    figures = "figures"
    [report.main]
    config = "config/report.toml"
    figures = "figures"
    out = "report"
    manifest = "report/manifest.json" # optional
    [selectors]                       # optional: words for selections (af.util.select)
    aliases = { h1 = "h1pdm" }
    groups = { neut = [] }
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

from af.store import StoreError
from af.store.ref import check_dataset, check_kind
from af.util.config import ConfigError, load_config
from af.util.select import Vocabulary

ROUND_FILE = "round.toml"
WORKSPACE_FILE = "af.toml"
RELEASE_ID = re.compile(r"[0-9a-f]{12}")
VERSION_ID = re.compile(r"[0-9a-f]{16}")


_Step = TypeVar("_Step")


class RoundError(ValueError):
    """A round that cannot be used as configured."""


@dataclass(frozen=True)
class Paths:
    releases: Path
    store: Path


@dataclass(frozen=True)
class Guards:
    store_untouched: bool
    drawn_at_pins: bool
    no_pinned_maps: bool


@dataclass(frozen=True)
class MapsStep:
    config: Path
    figures: Path


@dataclass(frozen=True)
class ReportStep:
    config: Path
    figures: Path
    out: Path
    manifest: Path | None = None


@dataclass(frozen=True)
class SelectorWords:
    aliases: dict[str, str] = field(default_factory=dict)
    groups: dict[str, list[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class RoundConfig:
    release: str
    paths: Paths
    guards: Guards
    pins: dict[str, str]
    maps: dict[str, MapsStep] = field(default_factory=dict)
    report: dict[str, ReportStep] = field(default_factory=dict)
    selectors: SelectorWords = field(default_factory=SelectorWords)


@dataclass(frozen=True)
class Round:
    """A loaded round: its folder, its ``round.toml`` (path and sha256) and the config."""

    root: Path
    path: Path
    sha256: str
    config: RoundConfig

    @property
    def vocabulary(self) -> Vocabulary:
        return Vocabulary(self.config.selectors.aliases, self.config.selectors.groups)

    def variant(self, table: dict[str, _Step], step: str, name: str | None) -> tuple[str, _Step]:
        """The named variant of a step, or its only one. No variant is guessed among several."""
        if not table:
            raise RoundError(f"{self.path} has no [{step}.<variant>] table")
        if name is None:
            if len(table) > 1:
                raise RoundError(
                    f"{step} has variants {', '.join(table)}: say which with --variant"
                )
            name = next(iter(table))
        if name not in table:
            raise RoundError(f"{step} has no variant {name!r} (it has {', '.join(table)})")
        return name, table[name]


def load_round(path: Path) -> Round:
    """Read and check ``round.toml``. A missing file, key or malformed pin is fatal."""
    path = Path(path).resolve()
    data = path.read_bytes()
    try:
        config = load_config(path, RoundConfig)
    except ConfigError as error:
        raise RoundError(str(error)) from error
    problems = []
    if not RELEASE_ID.fullmatch(config.release):
        problems.append(f"release {config.release!r} is not a 12-character release id")
    for dataset, version in config.pins.items():
        kind, _, name = dataset.partition("/")
        try:
            check_kind(kind)
            check_dataset(name)
        except StoreError as error:
            problems.append(f"pin {dataset!r} is not <kind>/<dataset>: {error}")
        if not VERSION_ID.fullmatch(version):
            problems.append(f"pin {dataset}: {version!r} is not a 16-character version id")
    if problems:
        raise RoundError(f"{path}: " + "; ".join(problems))
    return Round(path.parent, path, hashlib.sha256(data).hexdigest(), config)


def find_round(start: Path) -> tuple[str, Path] | None:
    """The nearest layer at or above ``start``: ``("round", round.toml)`` or
    ``("workspace", af.toml)``, or None. One folder holding both is an error."""
    for folder in (start.resolve(), *start.resolve().parents):
        found = [
            (kind, folder / name)
            for kind, name in (("round", ROUND_FILE), ("workspace", WORKSPACE_FILE))
            if (folder / name).is_file()
        ]
        if len(found) > 1:
            raise RoundError(f"{folder} holds both {ROUND_FILE} and {WORKSPACE_FILE}: one only")
        if found:
            return found[0]
    return None
