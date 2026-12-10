"""``af status`` in the workspace: each dataset's CURRENT, and which rounds pin which version.

Why the rounds: CURRENT alone says what the store holds; the question asked most often is
which report would change if rebuilt (00-v51, 10 Dec). So every round under ``[paths] rounds``
whose ``round.toml`` pins a dataset is named beside it, and a pin older than CURRENT is marked.
Read only: the store is opened, never written, and a round.toml that does not load is a line in
the output (named, with its error), never skipped silently.

Not shown yet: whether the tables moved since a chain's CURRENT. A chain's provenance cites its
tables as files on the site, not as store versions, so there is no recorded link to compare;
that waits for chains.toml to name each chain's tables dataset.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from af.round.config import ROUND_FILE, RoundError, load_round
from af.store import Store, StoreError

KINDS = ("chains", "trees")


@dataclass(frozen=True)
class RoundPins:
    """Every round's pins; the rounds that could not be read, with why."""

    pins: dict[str, dict[str, str]] = field(default_factory=dict)  # round name -> pins
    unreadable: dict[str, str] = field(default_factory=dict)  # round name -> error


@dataclass(frozen=True)
class DatasetRow:
    dataset: str  # <kind>/<dataset>
    current: str | None  # None: retired
    pinned_by: tuple[tuple[str, str], ...]  # (round, version), by round name

    @property
    def older(self) -> list[str]:
        """The rounds pinning a version other than CURRENT: rebuilt, their figures change."""
        return [name for name, version in self.pinned_by if version != self.current]


def round_pins(rounds: Path) -> RoundPins:
    """The pins of every ``<rounds>/*/round.toml``."""
    found = RoundPins()
    for path in sorted(Path(rounds).glob(f"*/{ROUND_FILE}")):
        name = path.parent.name
        try:
            found.pins[name] = dict(load_round(path).config.pins)
        except (RoundError, ValueError, OSError) as error:
            found.unreadable[name] = str(error)
    return found


def dataset_rows(store_root: Path, pins: RoundPins) -> list[DatasetRow]:
    """One row per chains and trees dataset the store holds, retired ones included, and one
    per dataset a round pins that the store does not hold (current None)."""
    store = Store.open(store_root)
    current: dict[str, str | None] = {}
    for kind in KINDS:
        for ref in store.list_datasets(kind):
            current[f"{kind}/{ref.dataset}"] = ref.version
        for dataset in store.retired_datasets(kind):
            current[f"{kind}/{dataset}"] = None
    pinned: dict[str, list[tuple[str, str]]] = {}
    for name, round_pins_ in sorted(pins.pins.items()):
        for dataset, version in round_pins_.items():
            pinned.setdefault(dataset, []).append((name, version))
    for dataset in pinned:
        if dataset not in current:
            kind, _, key = dataset.partition("/")
            try:
                current[dataset] = store.current(kind, key).version
            except (StoreError, ValueError):
                current[dataset] = None
    return [
        DatasetRow(dataset, current[dataset], tuple(pinned.get(dataset, ())))
        for dataset in sorted(current)
    ]


def render(rows: list[DatasetRow], pins: RoundPins) -> str:
    lines = []
    for row in rows:
        state = row.current or "none (retired, or not in this store)"
        lines.append(f"{row.dataset}  CURRENT {state}")
        for name, version in row.pinned_by:
            mark = "" if version == row.current else "   <- older than CURRENT: rebuilt, it changes"
            lines.append(f"    {name} pins {version}{mark}")
    for name, error in sorted(pins.unreadable.items()):
        lines.append(f"ROUND NOT READ: {name}: {error}")
    behind = sorted({name for row in rows for name in row.older})
    lines.append(
        f"{len(rows)} dataset(s); {len(pins.pins)} round(s) read"
        + (f", {len(pins.unreadable)} not read" if pins.unreadable else "")
        + (f"; pinning older versions: {', '.join(behind)}" if behind else "; every pin at CURRENT")
    )
    return "\n".join(lines) + "\n"
