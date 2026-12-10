"""A synthetic round: a store with chain datasets, a maps.toml drawing them, and round.toml."""

from __future__ import annotations

import datetime
import json
from pathlib import Path

from af.store import Provenance, Store

T0 = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)

MAPS_HEAD = """
vaccine_list = "vaccines.py"
af_data = "shared/acmacs-f-data"
figures = "figures.toml"
vaccine_defaults = "shared/vaccine-defaults.toml"

[titles]
labs = { LABA = "Lab A" }
assays = { HI = "HI", NEUT = "Neut" }
assay_subtypes = ["A(H3N2)"]

[defaults]
must_show_since = 2025-09-01
previous_round = "../previous"

[[defaults.windows]]
name = "all"

[[frames]]
subtype = "A(H3N2)"
size = 25
"""

# slot folder -> chain dataset under chains/ (invented names)
SLOTS = {
    "h3-hint-laba": "laba/h3-hint-laba/main",
    "h3-neut-labb": "labb/h3-prn-labb/main",
    "h1-labb": "labb/h1pdm-hi-turkey-labb/main",
}


def publish(store: Store, dataset: str, payload: str) -> str:
    """Publish one version of ``chains/<dataset>``; its version id."""
    with store.build("chains", dataset) as build:
        (build.path / "chain.json").write_text(json.dumps({"payload": payload}))
        ref = build.publish(
            Provenance(step="test", inputs=(), parameters={}, started=T0, finished=T0)
        )
    return ref.version


def make_round(tmp_path: Path, *, pin_all: bool = True, release: str = "0123456789ab") -> dict:
    store_root = tmp_path / "store"
    store = Store.create(store_root)
    versions = {f"chains/{d}": publish(store, d, d) for d in SLOTS.values()}
    root = tmp_path / "round"
    (root / "config").mkdir(parents=True)
    blocks = "".join(
        f'\n[[maps]]\nfolder = "{folder}"\nclade_scheme = "clades-v2"\nchain = "{chain}"\n'
        for folder, chain in SLOTS.items()
    )
    (root / "config" / "maps.toml").write_text(MAPS_HEAD + blocks)
    pins = versions if pin_all else dict(list(versions.items())[:-1])
    pin_lines = "".join(f'"{k}" = "{v}"   # why this pin\n' for k, v in pins.items())
    (root / "round.toml").write_text(
        f'release = "{release}"\n'
        "[paths]\n"
        f'releases = "{tmp_path / "releases"}"\n'
        f'store = "{store_root}"\n'
        "[guards]\nstore_untouched = true\ndrawn_at_pins = true\nno_pinned_maps = true\n"
        "[pins]\n"
        f"{pin_lines}"
        '\n[maps.main]\nconfig = "config/maps.toml"\nfigures = "figures"\n'
        '[report.main]\nconfig = "config/report.toml"\nfigures = "figures"\nout = "report"\n'
        '[selectors]\naliases = { h1 = "h1pdm" }\n'
        'groups = { neut = ["fra", "prn", "hint"] }   # Q627\n'
    )
    return {"root": root, "store": store_root, "versions": versions}


def draw_figure(figures: Path, folder: str, dataset: str, version: str) -> Path:
    """A figure.i7.json as af.map.build writes it, with only what the drawn check reads."""
    path = figures / "map" / folder / "all" / "v1" / "figure.i7.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    chain = {"dataset": dataset, "version": version}
    path.write_text(json.dumps({"provenance": {"inputs": {"chain": chain}}}))
    return path
