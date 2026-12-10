"""A round's tree config read into figure jobs, and ``python -m af.tree.draw``. Synthetic only."""

from __future__ import annotations

import datetime
from pathlib import Path

import pytest

pytest.importorskip("numpy", reason="numpy not installed: af.tree.draw needs it")

from af.store import Provenance, Store, StoreRef  # noqa: E402
from af.tree.draw import roundconfig as rc  # noqa: E402
from af.tree.draw.__main__ import main  # noqa: E402
from af.tree.io import i6  # noqa: E402
from af.tree.populate import populate  # noqa: E402
from af.util.config import ConfigError, load_config  # noqa: E402

from ..tree_fixtures import KEYS, built, records, states_for  # noqa: E402
from .synthetic import build, inner, leaf  # noqa: E402

MOMENT = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)


@pytest.fixture
def published(tmp_path: Path) -> tuple[Path, StoreRef]:
    """A store holding one small populated tree version (five leaves)."""
    tree, ids = built()
    populated = populate(tree, "h3", records(), states_for(ids), branch_scale="mutations")
    store = Store.create(tmp_path / "store")
    provenance = Provenance("trees.populate", (), {"backend": "stub"}, MOMENT, MOMENT)
    return store.root, i6.publish(store, populated, "report", provenance)


def write_config(tmp_path: Path, ref: StoreRef, subtype_rows: str = "") -> Path:
    path = tmp_path / "config" / "trees.toml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(
        f"""window_start = "2025-01-01"
window_end = "2025-12-31"
leaf_names = false
leaf_book = false

[subtypes.h3]
title = "TEST"
{subtype_rows}
[subtypes.h3.tree]
dataset = "{ref.dataset}"
version = "{ref.version}"
manifest_sha256 = "{ref.manifest_sha256}"
"""
    )
    return path


def overrides(tmp_path: Path) -> Path:
    path = tmp_path / "overrides.toml"
    path.write_text("[subtypes]\n")
    return path


def job_for(tmp_path: Path, published: tuple[Path, StoreRef], rows: str):
    root, ref = published
    config = load_config(write_config(tmp_path, ref, rows), rc.TreesConfig)
    return rc.job(config, overrides(tmp_path), "h3", Store.open(root), tmp_path / "out")


def test_a_leaf_id_row_needs_a_reason(tmp_path, published):
    rows = f'strains = [{{ text = "A", leaf_id = "{KEYS["a"]}" }}]\n'
    with pytest.raises(rc.RoundTreesError, match="has no reason"):
        job_for(tmp_path, published, rows)


def test_a_leaf_id_that_is_no_leaf_is_refused(tmp_path, published):
    rows = 'strains = [{ text = "A", leaf_id = "EPI_ISL_0000000", reason = "test" }]\n'
    with pytest.raises(rc.RoundTreesError, match="is no leaf"):
        job_for(tmp_path, published, rows)


def test_a_leaf_name_matching_no_leaf_is_refused(tmp_path, published):
    rows = 'strains = [{ text = "A", leaf = "no-such-leaf" }]\n'
    with pytest.raises(rc.RoundTreesError, match="names 0 leaves"):
        job_for(tmp_path, published, rows)


def test_a_leaf_name_matching_two_leaves_is_refused():
    """One name per passage on af-built trees: a name shared by two leaves cannot place a label."""
    tree = build(inner(leaf(1, "C1", name="twin"), leaf(2, "C1", name="twin"), leaf(3, "C1")))
    rows = [rc.StrainRow("A", leaf="twin"), rc.StrainRow("B", leaf="leaf-003")]
    with pytest.raises(rc.RoundTreesError, match="names 2 leaves"):
        rc.resolve_strains("h3", rows, tree, Path("v"))
    assert rc.resolve_strains("h3", rows[1:], tree, Path("v")) == [("EPI_ISL_0000003", "B")]


def test_a_row_must_give_exactly_one_of_leaf_id_and_leaf(tmp_path, published):
    rows = f'strains = [{{ text = "A", leaf_id = "{KEYS["a"]}", leaf = "x", reason = "t" }}]\n'
    with pytest.raises(rc.RoundTreesError, match="exactly one of leaf_id and leaf"):
        job_for(tmp_path, published, rows)


def test_an_unknown_label_setting_is_refused(tmp_path, published):
    with pytest.raises(rc.RoundTreesError, match="unknown label setting 'no_such_setting'"):
        job_for(tmp_path, published, "labels = { no_such_setting = 1.0 }\n")


def test_a_label_setting_of_the_wrong_kind_is_refused():
    switch = next(k for k, v in vars(rc.load_defaults().labels).items() if isinstance(v, bool))
    with pytest.raises(rc.RoundTreesError, match="is not a bool"):
        rc.label_params("h3", {switch: 1.0})


def test_sections_needs_a_reason(tmp_path, published):
    with pytest.raises(rc.RoundTreesError, match="sections set without a sections_reason"):
        job_for(tmp_path, published, 'sections = "none"\n')
    job = job_for(tmp_path, published, 'sections = "none"\nsections_reason = "test"\n')
    assert job.config.sections == "none"


def test_hide_min_edge_needs_a_reason(tmp_path, published):
    with pytest.raises(rc.RoundTreesError, match="hide_min_edge set without a hide_min_edge_rea"):
        job_for(tmp_path, published, "hide_min_edge = 0.25\n")
    job = job_for(tmp_path, published, 'hide_min_edge = 0.25\nhide_min_edge_reason = "test"\n')
    assert job.config.hide.min_edge == 0.25


def test_no_hide_min_edge_leaves_the_rule_off(tmp_path, published):
    assert job_for(tmp_path, published, "").config.hide.min_edge is None


def test_a_round_sets_the_dash_legend_side_in_its_geometry(tmp_path, published):
    rows = 'geometry = { legend_side = "right", legend_gap = 2.5 }\n'
    g = job_for(tmp_path, published, rows).config.geometry
    assert (g.legend_side, g.legend_gap) == ("right", 2.5)
    assert job_for(tmp_path, published, "").config.geometry.legend_side == "above"


def write_keep(tmp_path: Path, text: str) -> None:
    (tmp_path / "config").mkdir(exist_ok=True)
    (tmp_path / "config" / "keep.txt").write_text(text)


def test_keep_leaves_reads_ids_relative_to_the_config(tmp_path, published):
    write_keep(tmp_path, f"# kept\n{KEYS['a']}\n\n{KEYS['c']}  # second\n")
    rows = 'keep_leaves = "keep.txt"\nkeep_leaves_reason = "test"\n'
    assert job_for(tmp_path, published, rows).config.hide.keep_ids == {KEYS["a"], KEYS["c"]}


def test_keep_leaves_needs_a_reason(tmp_path, published):
    write_keep(tmp_path, f"{KEYS['a']}\n")
    with pytest.raises(rc.RoundTreesError, match="keep_leaves set without a keep_leaves_reason"):
        job_for(tmp_path, published, 'keep_leaves = "keep.txt"\n')


@pytest.mark.parametrize(
    ("text", "message"), [("# nothing\n", "lists no leaf"), ("x\nx\n", "1 id\\(s\\) twice")]
)
def test_an_empty_or_repeating_keep_list_is_refused(tmp_path, published, text, message):
    write_keep(tmp_path, text)
    with pytest.raises(rc.RoundTreesError, match=message):
        job_for(tmp_path, published, 'keep_leaves = "keep.txt"\nkeep_leaves_reason = "test"\n')


def test_a_subtype_leaf_book_needs_a_reason(tmp_path, published):
    with pytest.raises(rc.RoundTreesError, match="leaf_book set without a leaf_book_reason"):
        job_for(tmp_path, published, "leaf_book = true\n")
    job = job_for(tmp_path, published, 'leaf_book = true\nleaf_book_reason = "test"\n')
    assert job.book == tmp_path / "out" / "tree" / "h3" / "book" / "af" / "book.pdf"


def test_a_strain_dy_needs_a_reason(tmp_path, published):
    rows = f'strains = [{{ text = "A", leaf_id = "{KEYS["a"]}", reason = "t", dy = 0.01 }}]\n'
    with pytest.raises(rc.RoundTreesError, match="has no dy_reason"):
        job_for(tmp_path, published, rows)


def test_a_pin_row_cannot_set_the_label_editors_own_fields(tmp_path, published):
    """The config schema stays the round scripts': ``hand`` is written by the label editor only."""
    rows = (
        f'label_pins = [{{ first = "{KEYS["a"]}", last = "{KEYS["b"]}", text = "K2E", '
        'dx = 0.0, dy = 0.0, reason = "t", hand = true }]\n'
    )
    with pytest.raises(ConfigError):
        job_for(tmp_path, published, rows)


def test_bad_arguments_print_the_usage():
    with pytest.raises(SystemExit) as stop:
        main(["only-one"])
    assert "usage: python -m af.tree.draw" in str(stop.value.code)


@pytest.mark.parametrize("slot", [0, 1, 2, 3, 4])
def test_an_unknown_option_is_refused_wherever_it_sits(tmp_path, published, slot):
    """09, 9 Dec: a flag in a positional slot was taken as a path (in OUT's, the figures would be
    drawn into a directory named after it, exit 0). It stops, names the flag, and writes nothing."""
    root, ref = published
    argv = [str(write_config(tmp_path, ref, "")), str(overrides(tmp_path)), "out", str(root)]
    argv = [*argv[:slot], "--hide-year-only", *argv[slot:]] if slot < 4 else [*argv, "--frob"]
    before = sorted(p.name for p in tmp_path.iterdir())
    with pytest.raises(SystemExit) as stop:
        main(argv)
    assert stop.value.code != 0 and "unknown option(s) --" in str(stop.value.code)
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_a_refused_row_stops_with_its_message(tmp_path, published):
    root, ref = published
    config = write_config(tmp_path, ref, 'sections = "none"\n')
    with pytest.raises(SystemExit) as stop:
        main([str(config), str(overrides(tmp_path)), str(tmp_path / "out"), str(root)])
    assert stop.value.code == "h3: sections set without a sections_reason"


def test_main_draws_the_figure(tmp_path, published, capsys):
    root, ref = published
    rows = f'strains = [{{ text = "Leaf A", leaf_id = "{KEYS["a"]}", reason = "test" }}]\n'
    config = write_config(tmp_path, ref, rows)
    out = tmp_path / "out"
    assert main([str(config), str(overrides(tmp_path)), str(out), str(root), "--jobs", "1"]) == 0
    figure = out / "tree" / "h3" / "report" / "af"
    for name in ("figure.pdf", "figure.i7.json", "figure.draw.json"):
        assert (figure / name).stat().st_size > 0
    assert not (out / "tree" / "h3" / "book").exists()
    assert (out / "tree" / "h3" / "text" / "af" / "tree.txt").stat().st_size > 0
    assert capsys.readouterr().err.startswith("h3: 5 rows, ")


def test_a_round_sets_root_at_with_a_reason(tmp_path, published):
    from af.tree.draw.figure import RootAt

    row = f'root_at = {{ first = "{KEYS["a"]}", last = "{KEYS["c"]}", reason = "trunk" }}\n'
    assert job_for(tmp_path, published, row).config.root_at == RootAt(KEYS["a"], KEYS["c"], "trunk")
    assert job_for(tmp_path, published, "").config.root_at is None


def test_root_at_needs_a_reason(tmp_path, published):
    row = f'root_at = {{ first = "{KEYS["a"]}", last = "{KEYS["c"]}", reason = " " }}\n'
    with pytest.raises(rc.RoundTreesError, match="root_at set without a reason"):
        job_for(tmp_path, published, row)


def test_hide_year_only_needs_a_reason(tmp_path, published):
    """Q522 (c), Sarah 9 Dec 2026: Track N hides year-precision leaves, with a reason on record."""
    with pytest.raises(rc.RoundTreesError, match="hide_year_only set without a hide_year_only_re"):
        job_for(tmp_path, published, "hide_year_only = true\n")
    job = job_for(
        tmp_path, published, 'hide_year_only = true\nhide_year_only_reason = "Q522 (c)"\n'
    )
    assert job.config.hide.year_only is True


def test_no_hide_year_only_leaves_the_rule_off(tmp_path, published):
    """V and V2 keep matching the shipped pages, which draw year-only leaves."""
    assert job_for(tmp_path, published, "").config.hide.year_only is False


def test_a_round_bar_carries_ad_fallback_and_it_is_off_by_default(tmp_path, published):
    rows = 'dash_bars = [{pos = 2, colours = {K = "transparent"}, fallback = true}]\n'
    (bar,) = job_for(tmp_path, published, rows).config.dash_bars
    assert isinstance(bar, rc.DashBar) and bar.fallback
    rows = 'dash_bars = [{pos = 2, colours = {K = "transparent"}}]\n'
    (bar,) = job_for(tmp_path, published, rows).config.dash_bars
    assert isinstance(bar, rc.DashBar) and not bar.fallback


def test_fallback_on_a_selector_bar_is_refused(tmp_path, published):
    rows = 'dash_bars = [{rules = [{aa = ["2N"], colour = "#e72f27"}], fallback = true}]\n'
    with pytest.raises(rc.RoundTreesError, match="fallback is for position bars"):
        job_for(tmp_path, published, rows)
