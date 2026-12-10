"""A workspace (af.toml) beside a round, on synthetic stores, for af.workspace and af.cli tests."""

from __future__ import annotations

import hashlib
from pathlib import Path

from ..round.helpers import make_round

RELEASE = "0123456789ab"


def make_workspace(
    tmp_path: Path, *, place: str = 'marker = "TEST-STORE"', extractor: bool = False
) -> dict:
    """The round of tests.round.helpers (its store is the workspace's), and af.toml beside it."""
    r = make_round(tmp_path / "rounds", release=RELEASE)
    (r["store"] / "TEST-STORE").write_text("")
    root = tmp_path / "ws"
    root.mkdir()
    (root / "tables.toml").write_text("# the tables config af.tables.update reads\n")
    (tmp_path / "o.toml").write_text("# a site file\n")
    extra = f'gisaid_extractor = "{tmp_path / "gx"}"\n' if extractor else ""
    (root / "af.toml").write_text(
        f'release = "{RELEASE}"\n'
        "[paths]\n"
        f'releases = "{tmp_path / "releases"}"\n'
        f'store = "{r["store"]}"\n'
        f'staging = "{tmp_path / "staging"}"\n'
        'plans = "ops-plans"\n'
        f'rounds = "{tmp_path / "rounds"}"\n'
        'tables_config = "tables.toml"\n'
        f"{extra}"
        "[site]\n"
        f'file = "{tmp_path / "o.toml"}"\n'
        'synced = "/site/synced"\n'
        f"[place]\n{place}\n"
        '[selectors]\naliases = { h1 = "h1pdm" }\n'
        'groups = { neut = ["fra", "prn", "hint"] }   # Q627\n'
    )
    return {**r, "ws": root, "staging": tmp_path / "staging", "site": tmp_path / "o.toml"}


def stage(staging: Path, kind: str, dataset: str, version: str, *, done: bool = True) -> Path:
    """A version as af fetch stages it: <kind>/<dataset>@<version>/store/…/MANIFEST.json, DONE."""
    here = staging / kind / f"{dataset}@{version}"
    manifest = here / "store" / kind / dataset / "versions" / version / "MANIFEST.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(hashlib.sha256(version.encode()).hexdigest())
    if done:
        (here / "DONE").write_text("{}\n")
    return here
