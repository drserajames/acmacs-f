"""A round's pins for report tests whose subject is not the pins themselves.

Every dataset a figure cites must be pinned by the round (Q709; 00-v55's ruling under Q711), so
a test that builds a report from a store needs pins. :func:`cited_pins` pins each dataset the
unpinned slots cite at the one version they cite; a test about pins states them by hand.
"""

from __future__ import annotations

from pathlib import Path

from af.report import build, provenance
from af.report.config import load


def cited_pins(cfg: Path, root: Path) -> dict[str, str]:
    """``kind/dataset`` -> version for every dataset the report's figures cite directly. A
    dataset the unpinned slots cite at two versions is an error: the test must say which."""
    figs = build.resolve_all(load(cfg), root)
    found: dict[str, set[str]] = {}
    for r in figs.values():
        if r.figure.placeholder:
            continue
        compared = provenance.comparison_refs(r)
        for ref in provenance.figure_refs(r):
            if ref not in compared and not r.pinned:
                found.setdefault(provenance.pin_key(ref), set()).add(ref.version)
    kept: dict[str, set[str]] = {}
    for r in figs.values():  # a dataset only pinned slots cite: its one version
        if r.pinned and not r.figure.placeholder:
            for ref in provenance.figure_refs(r):
                kept.setdefault(provenance.pin_key(ref), set()).add(ref.version)
    found.update({key: v for key, v in kept.items() if key not in found})
    several = {key: sorted(v) for key, v in found.items() if len(v) > 1}
    if several:
        raise ValueError(f"cited at several versions, pin by hand: {several}")
    return {key: next(iter(v)) for key, v in sorted(found.items())}


def write_round(folder: Path, store: Path, pins: dict[str, str]) -> Path:
    """A minimal round.toml pinning ``pins`` (af.round.config's schema)."""
    folder.mkdir(parents=True, exist_ok=True)
    lines = "".join(f'"{key}" = "{version}"\n' for key, version in pins.items())
    path = folder / "round.toml"
    path.write_text(
        'release = "0123456789ab"\n[paths]\n'
        f'releases = "{folder / "releases"}"\nstore = "{store}"\n'
        "[guards]\nstore_untouched = true\ndrawn_at_pins = true\nno_pinned_maps = true\n"
        f"[pins]\n{lines}"
    )
    return path


def pinned_round(tmp: Path, cfg: Path, root: Path, store: Path) -> Path:
    """A round.toml pinning what the figures cite (:func:`cited_pins`)."""
    return write_round(tmp / "round", store, cited_pins(cfg, root))
