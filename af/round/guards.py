"""The checks around drawing a round, moved here from the V2 rounds' ``./build`` scripts.

- :func:`pin_rows` / :func:`pin_problems`: every chain the maps draw is pinned, and every pinned
  dataset's CURRENT is its pin. Checked before anything is drawn: the release resolves CURRENT,
  so this is what makes a drawing a pinned one.
- :func:`pinned_map_problems`: a round whose ``no_pinned_maps`` guard is on draws no pinned
  (AD/ae) chart (a V2 report holds no AD/ae map, Sarah 9 Dec 2026).
- :func:`drawn_problems`: after drawing, every map figure's provenance names its chain at the
  pinned version, and every pinned chain drew a figure (00-v47, 9 Dec: a comment is not an
  assertion). It reads the whole figure folder, so figures left from an earlier drawing at
  another version are caught too.
- :func:`store_changes`: the store gained or changed no file while the round was drawn (the
  store is read only to a round).
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from af.map.roundconfig import load_maps_config
from af.store import Store, StoreError

CHAINS = "chains"
MAP_FIGURES = "map/*/*/v1/figure.i7.json"


@dataclass(frozen=True)
class Slot:
    """One map of the round's maps config: its folder (the report's slot name), the chain
    dataset it draws (``chains/<…>``, or None) and whether it is a pinned chart."""

    folder: str
    chain: str | None
    pinned: bool


@dataclass(frozen=True)
class PinRow:
    dataset: str
    pinned: str | None
    current: str | None
    note: str  # "" when the pin is the CURRENT

    @property
    def ok(self) -> bool:
        return not self.note


def slots(maps_config: Path) -> list[Slot]:
    """The maps config's slots, in its order, read by af.map's own loader."""
    config, _ = load_maps_config(maps_config)
    return [
        Slot(m.folder, f"{CHAINS}/{m.chain}" if m.chain else None, m.pinned is not None)
        for m in config.maps
    ]


def current_version(store: Store, dataset: str) -> str:
    kind, name = dataset.split("/", 1)
    return store.current(kind, name).version


def pin_rows(store_root: Path, pins: Mapping[str, str], drawn: Sequence[str]) -> list[PinRow]:
    """Every pinned dataset, then every drawn chain that is not pinned, against CURRENT."""
    store = Store.open(store_root)
    rows = []
    for dataset in [*pins, *(d for d in dict.fromkeys(drawn) if d not in pins)]:
        pinned = pins.get(dataset)
        try:
            current: str | None = current_version(store, dataset)
        except StoreError as error:
            current, note = None, f"no CURRENT: {error}"
        else:
            note = ""
            if pinned is None:
                note = "drawn by the maps but not pinned"
            elif pinned != current:
                note = f"CURRENT {current} is not the pin {pinned}"
        rows.append(PinRow(dataset, pinned, current, note))
    return rows


def pin_problems(rows: Sequence[PinRow]) -> list[str]:
    return [f"PIN: {r.dataset}: {r.note}" for r in rows if not r.ok]


def pinned_map_problems(round_slots: Sequence[Slot]) -> list[str]:
    return [f"PINNED MAP: {s.folder} is a pinned chart" for s in round_slots if s.pinned]


def drawn_problems(figures: Path, pins: Mapping[str, str]) -> tuple[list[str], str]:
    """Problems with the drawn figures' chain versions, and a one-line summary."""
    wanted = {k.removeprefix(f"{CHAINS}/"): v for k, v in pins.items() if k.startswith(CHAINS)}
    seen: dict[str, int] = {}
    bad = []
    for path in sorted(figures.glob(MAP_FIGURES)):
        chain = json.loads(path.read_text())["provenance"]["inputs"].get("chain")
        if chain is None:
            bad.append(f"DRAWN: {path}: no chain in provenance")
            continue
        want = wanted.get(chain["dataset"])
        if want is None:
            bad.append(f"DRAWN: {path}: chain {chain['dataset']} not pinned")
        elif chain["version"] != want:
            bad.append(
                f"DRAWN: {path}: {chain['dataset']} drawn at {chain['version']}, pinned {want}"
            )
        seen[chain["dataset"]] = seen.get(chain["dataset"], 0) + 1
    bad += [f"DRAWN: pinned chain {d} drew no figure" for d in wanted if d not in seen]
    summary = (
        f"drawn provenance: {sum(seen.values())} figures, {len(seen)} chains, all at their"
        " pinned versions"
        if not bad
        else "DRAWN CHECK FAILED"
    )
    return bad, summary


def store_changes(store_root: Path, since_ns: int, limit: int = 5) -> list[str]:
    """Paths under the store (directories too) modified after ``since_ns``, up to ``limit``.
    A ``.lock`` path is skipped, as the scripts skipped it."""
    changed: list[str] = []
    for folder, directories, files in os.walk(store_root):
        directories[:] = [d for d in directories if d != ".lock"]
        for name in [*directories, *files]:
            if name == ".lock":
                continue
            path = Path(folder) / name
            if path.lstat().st_mtime_ns > since_ns:
                changed.append(str(path))
                if len(changed) >= limit:
                    return changed
    return changed
