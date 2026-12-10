"""``af.toml``: the workspace's schema.

release = "b0323fdefa82"
[paths]
releases = "/…/af-releases"          # holds <release>/bin/af
store = "/…/store"                   # the store the workspace writes (through af.ops)
staging = "/…/staging"               # where af fetch stages published versions from the site
plans = "ops-plans"                  # the plans of every --go, kept (in the repo: text only)
rounds = "/…/rounds"                 # read only: which round pins which version
tables_config = "/…/tables.toml"     # af.tables.update's config
gisaid_extractor = "/…/gisaid-extractor"   # optional: af pull runs its own command
[site]
file = "/…/sites/o.toml"             # referenced, never copied (o's details stay out of git)
synced = "/…/synced"                 # a path ON the site: its copy of tables and trees
[place]                              # how af … place writes the store: exactly one of
marker = "FIDELITY-STORE"            #   a file the store must hold, or
live = true                          #   a store with no marker, said on purpose
[selectors]
aliases = { h1 = "h1pdm" }
groups = { neut = ["fra", "prn", "hint"] }   # Q627
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from af.round.config import RELEASE_ID, WORKSPACE_FILE, SelectorWords
from af.util.config import ConfigError, load_config
from af.util.select import Vocabulary

__all__ = ["WORKSPACE_FILE", "Workspace", "WorkspaceConfig", "WorkspaceError", "load_workspace"]


class WorkspaceError(ValueError):
    """A workspace that cannot be used as configured."""


@dataclass(frozen=True)
class Paths:
    releases: Path
    store: Path
    staging: Path
    plans: Path
    rounds: Path
    tables_config: Path
    gisaid_extractor: Path | None = None


@dataclass(frozen=True)
class SiteRef:
    file: Path
    synced: str  # a path on the site, not resolved here


@dataclass(frozen=True)
class Placing:
    marker: str | None = None
    live: bool = False


@dataclass(frozen=True)
class WorkspaceConfig:
    release: str
    paths: Paths
    site: SiteRef
    place: Placing
    selectors: SelectorWords = field(default_factory=SelectorWords)


@dataclass(frozen=True)
class Workspace:
    root: Path
    path: Path
    sha256: str
    config: WorkspaceConfig

    @property
    def vocabulary(self) -> Vocabulary:
        return Vocabulary(self.config.selectors.aliases, self.config.selectors.groups)

    def place_flags(self) -> list[str]:
        place = self.config.place
        return ["--live"] if place.live else ["--marker", str(place.marker)]


def load_workspace(path: Path) -> Workspace:
    """Read and check ``af.toml``. A missing file or key is fatal; so is a [place] that names
    both or neither of a marker and live."""
    path = Path(path).resolve()
    data = path.read_bytes()
    try:
        config = load_config(path, WorkspaceConfig)
    except ConfigError as error:
        raise WorkspaceError(str(error)) from error
    problems = []
    if not RELEASE_ID.fullmatch(config.release):
        problems.append(f"release {config.release!r} is not a 12-character release id")
    if (config.place.marker is None) == (not config.place.live):
        problems.append('[place] names exactly one of marker = "…" or live = true')
    if not config.site.synced.startswith("/"):
        problems.append(f"site.synced {config.site.synced!r} is not an absolute path on the site")
    if problems:
        raise WorkspaceError(f"{path}: " + "; ".join(problems))
    return Workspace(path.parent, path, hashlib.sha256(data).hexdigest(), config)
