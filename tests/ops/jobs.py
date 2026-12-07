"""Helpers for the af.ops tests: a weekly tree ready for its next build, and its job spec."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

from af.store import Store
from af.tree import stages

from ..tree.test_stages import exported_project, with_clades


def head(clone: Path) -> str:
    done = subprocess.run(
        ["git", "-C", str(clone), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


def write_spec(weekly: dict, *, pins: dict[str, str] | None = None, trunk: str = "") -> Path:
    root = weekly["root"]
    if pins is None:
        export = root / "export" / "export.json"
        pins = {"export/export.json": hashlib.sha256(export.read_bytes()).hexdigest()}
    lines = [
        f'run_config = "{weekly["config"].name}"',
        'subtype = "h3"',
        f'previous = "{weekly["previous"]}"',
        "cmaple_in_release = false",
        "trunk_previous = []",
        "trunk_new = []",
    ]
    lines += [f'[[pins]]\npath = "{p}"\nsha256 = "{s}"' for p, s in pins.items()]
    spec = root / "weekly-job.toml"
    spec.write_text("\n".join(lines) + "\n" + trunk)
    return spec


def make_weekly(tmp_path: Path) -> dict:
    """A weekly h3 tree published from a pinned clone, and a run config for the next one."""
    root = tmp_path / "p"
    config = exported_project(root, purpose=stages.WEEKLY_PURPOSE)
    with_clades(config)
    pin = head(root / "clones" / "synthetic_HA")
    config.write_text(config.read_text() + f'clade_pin = "{pin}"\n')
    stages.run(config)
    previous = Store.open(root / "store").current("trees", "h3/weekly").version
    nxt = root / "next.toml"
    text = config.read_text().replace('work = "work"\n', 'work = "work-next"\n', 1)
    nxt.write_text(text + f'previous = "store/trees/h3/weekly/versions/{previous}/tree.nwk"\n')
    return {"root": root, "config": nxt, "previous": previous, "pin": pin}


def write_seeded(weekly: dict, target: str = "new", seed: dict | None = None) -> Path:
    """A build of another dataset (purpose "seeded") from the weekly dataset's tree."""
    config = weekly["config"]
    seeded = 'purpose = "seeded"\nincremental = true'  # the seed is used: CMAPLE starts from it
    config.write_text(config.read_text().replace('purpose = "weekly"', seeded))
    store = Store.open(weekly["root"] / "store")
    ref = store.current("trees", "h3/weekly")
    named = {"dataset": "h3/weekly", "version": ref.version, "manifest_sha256": ref.manifest_sha256}
    named.update(seed or {})
    path = write_spec(weekly)
    text = path.read_text().replace(f'previous = "{weekly["previous"]}"\n', "")
    head = f'target = "{target}"\n'
    table = "[seed]\n" + "".join(f'{k} = "{v}"\n' for k, v in named.items())
    path.write_text(head + text + table)
    return path


def write_scratch(weekly: dict, target: str = "new", keep_previous: bool = False) -> Path:
    """A build of another dataset (purpose "scratch") from no starting tree (Q505)."""
    config = weekly["config"]
    text = config.read_text().replace('purpose = "weekly"', 'purpose = "scratch"')
    if not keep_previous:
        text = "".join(line for line in text.splitlines(True) if not line.startswith("previous"))
    config.write_text(text)
    path = write_spec(weekly)
    spec = path.read_text().replace(f'previous = "{weekly["previous"]}"\n', "")
    path.write_text(f'target = "{target}"\n' + spec)
    return path
