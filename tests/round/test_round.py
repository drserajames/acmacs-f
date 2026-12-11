"""round.toml, the checks around drawing, and pinning (af.round)."""

import time
from pathlib import Path

import pytest

from af.round import RoundError, find_round, load_round
from af.round.guards import drawn_problems, pin_problems, pin_rows, slots, store_changes
from af.round.pin import rewrite_pins, write_pins
from af.store import Store

from .helpers import SLOTS, draw_figure, make_round, publish


def test_a_round_loads_and_is_found_from_below(tmp_path: Path) -> None:
    r = make_round(tmp_path)
    deeper = r["root"] / "figures" / "map"
    deeper.mkdir(parents=True)
    assert find_round(deeper) == ("round", r["root"] / "round.toml")
    round_ = load_round(r["root"] / "round.toml")
    assert round_.config.pins == r["versions"]
    assert round_.config.maps["main"].figures == r["root"] / "figures"  # relative to the round
    assert [s.folder for s in slots(round_.config.maps["main"].config)] == list(SLOTS)


def test_a_missing_guard_or_a_bad_pin_is_fatal(tmp_path: Path) -> None:
    r = make_round(tmp_path)
    path = r["root"] / "round.toml"
    text = path.read_text()
    path.write_text(text.replace("no_pinned_maps = true\n", ""))
    with pytest.raises(RoundError, match="guards.no_pinned_maps: required key missing"):
        load_round(path)
    first = next(iter(r["versions"].values()))
    path.write_text(text.replace(first, "abc"))
    with pytest.raises(RoundError, match="not a 16-character version id"):
        load_round(path)


def test_a_pin_may_name_any_store_kind_and_only_a_store_kind(tmp_path: Path) -> None:
    """Every dataset a figure cites is pinned (Q709, Q711), so a pin is any store kind and a
    dataset: serology/all as well as chains/<lab>/<dataset>/<name>."""
    r = make_round(tmp_path)
    path = r["root"] / "round.toml"
    text = path.read_text()
    extra = '"serology/all" = "0123456789abcdef"\n"sequences/h3" = "fedcba9876543210"\n'
    path.write_text(text.replace("[pins]\n", "[pins]\n" + extra))
    pins = load_round(path).config.pins
    assert pins["serology/all"] == "0123456789abcdef" and pins["sequences/h3"] == "fedcba9876543210"
    for bad, why in (("figures/all", "unknown store kind 'figures'"), ("serology", "bad dataset")):
        path.write_text(text.replace("[pins]\n", f'[pins]\n"{bad}" = "0123456789abcdef"\n'))
        with pytest.raises(RoundError, match=f"pin '{bad}' is not <kind>/<dataset>: {why}"):
            load_round(path)


def test_a_folder_with_both_layers_is_refused(tmp_path: Path) -> None:
    r = make_round(tmp_path)
    (r["root"] / "af.toml").write_text("")
    with pytest.raises(RoundError, match="holds both"):
        find_round(r["root"])


def test_pins_against_current_and_a_drawn_chain_not_pinned(tmp_path: Path) -> None:
    r = make_round(tmp_path, pin_all=False)
    round_ = load_round(r["root"] / "round.toml")
    drawn = [s.chain for s in slots(round_.config.maps["main"].config) if s.chain]
    rows = pin_rows(r["store"], round_.config.pins, drawn)
    assert [row.ok for row in rows] == [True, True, False]
    assert pin_problems(rows) == [
        f"PIN: chains/{SLOTS['h1-labb']}: drawn by the maps but not pinned"
    ]
    moved = publish(Store.open(r["store"]), SLOTS["h3-hint-laba"], "a second version")
    rows = pin_rows(r["store"], round_.config.pins, drawn)
    assert f"CURRENT {moved} is not the pin" in pin_problems(rows)[0]


def test_every_figure_must_be_drawn_at_its_pin(tmp_path: Path) -> None:
    r = make_round(tmp_path)
    figures = r["root"] / "figures"
    for folder, chain in SLOTS.items():
        draw_figure(figures, folder, chain, r["versions"][f"chains/{chain}"])
    bad, summary = drawn_problems(figures, r["versions"])
    assert not bad and summary.startswith("drawn provenance: 3 figures, 3 chains")
    draw_figure(figures, "h1-labb", SLOTS["h1-labb"], "f" * 16)
    bad, _ = drawn_problems(figures, r["versions"])
    assert bad == [
        f"DRAWN: {figures}/map/h1-labb/all/v1/figure.i7.json: {SLOTS['h1-labb']} drawn at"
        f" {'f' * 16}, pinned {r['versions']['chains/' + SLOTS['h1-labb']]}",
    ]


def test_a_store_write_is_seen_and_a_lock_is_not(tmp_path: Path) -> None:
    r = make_round(tmp_path)
    since = time.time_ns()
    time.sleep(0.01)
    (r["store"] / "chains" / ".lock").mkdir()
    # the lock itself is skipped; its folder changed, and is reported (as find -newer did)
    assert store_changes(r["store"], since) == [str(r["store"] / "chains")]
    (r["store"] / "chains" / "new.txt").write_text("x")
    assert store_changes(r["store"], since)  # the file, and its folder


def test_pinning_changes_only_the_version_and_keeps_the_comments(tmp_path: Path) -> None:
    r = make_round(tmp_path, pin_all=False)
    round_ = load_round(r["root"] / "round.toml")
    original = round_.path.read_text()
    first, missing = f"chains/{SLOTS['h3-hint-laba']}", f"chains/{SLOTS['h1-labb']}"
    new = {first: "a" * 16, missing: r["versions"][missing]}
    text = rewrite_pins(original, new)
    assert f'"{first}" = "{"a" * 16}"   # why this pin\n' in text
    added = text.index(f'"{missing}" = "{r["versions"][missing]}"\n')
    assert text.index("[pins]") < added < text.index("[maps.main]")
    assert len(text.splitlines()) == len(original.splitlines()) + 1
    backup = write_pins(round_, new)
    assert backup is not None and backup.read_text() == original
    again = load_round(round_.path)
    assert again.config.pins == {**round_.config.pins, **new}
    assert write_pins(again, new) is None  # nothing to change
