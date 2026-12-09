"""`python -m af.explore`: the whole thing from a command line, on synthetic tables.

A command line that only type-checks is not a command line, so this runs `main()` end to end
and then reads what it wrote. The refusals matter as much as the run: explore must not publish,
and a misspelt key must come back as a message rather than a traceback.
"""

import json

import pytest

from af.chart.ace import write_chart
from af.explore.__main__ import RunSettings, main, parse_args, window_variant
from af.explore.merge import ExploreError
from af.util.config import ConfigError, load_config

from ..chain.sera_markers import write_markers
from ..chain.synthetic import make_tables
from .test_maps import BASE, GROUP, _seed_map, _variant

RUN = """\
site = "test"
optimiser = "core"
threads = 1
publish = false

[paths]
store = "{store}"
work = "{work}"
"""


@pytest.fixture
def world(tmp_path):
    """A base config, a run config, a work area and a seed map: one explore run's whole world."""
    pytest.importorskip("af.map.optimise")
    write_markers(tmp_path / "data" / "rules" / "sera" / "non_ferret_markers.tsv")
    base = tmp_path / "data" / "chains" / "examplelab" / GROUP / "merged.toml"
    base.parent.mkdir(parents=True)
    base.write_text(BASE)
    make_tables(base.parent / "tables", GROUP, n_tables=4)

    work = tmp_path / "work"
    work.mkdir()
    run = tmp_path / "run.toml"
    run.write_text(RUN.format(store=tmp_path / "store", work=work))

    # a published map to seed from, made the way the production one was
    from af.explore.merge import timed_merges
    from af.explore.overlay import overlay

    arm, _, _ = timed_merges(
        overlay(base, _variant(tmp_path, "")), tmp_path / "seedwork", tmp_path / "store"
    )
    seed = tmp_path / "published.ace"
    write_chart(_seed_map(arm), seed)
    return base, run, seed, work


def _argv(world, variant_text, *extra, name="run1"):
    base, run, seed, _ = world
    variant = _variant(base.parent.parent.parent.parent, variant_text, name=f"{name}.toml")
    return [
        str(base), str(variant), str(run),
        "--name", name, "--seed-from", str(seed), "--threads", "1", *extra,
    ]  # fmt: skip


def test_a_whole_run_writes_a_page_and_a_record(world):
    _, _, _, work = world
    assert main(_argv(world, "")) == 0
    out = work / "explore" / "run1"
    page, record = out / "explore.html", out / "record.json"
    assert page.exists() and record.exists()
    rec = json.loads(record.read_text())
    assert rec["name"] == "run1"
    assert rec["map_comparison"]["procrustes_rmsd"] < 1e-9  # an empty variant changes nothing
    assert "Explore: run1" in page.read_text()


def test_a_variant_that_changes_the_map_is_reported_as_a_finding(world):
    _, _, _, work = world
    lower = (
        '[[adjust_column_bases]]\nrule = "lower"\nby = 1.0\n'
        'reason = "explore: a known-direction variant"\ndecided = "test"\n'
    )
    assert main(_argv(world, lower, name="lower")) == 0
    rec = json.loads((work / "explore" / "lower" / "record.json").read_text())
    assert rec["map_comparison"]["above_control"] is True
    assert rec["column_bases"]["sera_changed"] == rec["column_bases"]["sera_paired"]


def test_the_out_directory_can_be_chosen(world, tmp_path):
    out = tmp_path / "elsewhere"
    assert main(_argv(world, "", "--out", str(out), name="placed")) == 0
    assert (out / "placed" / "explore.html").exists()


def test_a_window_narrows_both_arms_so_the_variant_is_still_the_only_difference(world):
    """`--window` is not a variant: it changes what is being compared, on both sides."""
    _, _, _, work = world
    assert main(_argv(world, "", "--window", "2021-03-01", name="win")) == 0
    rec = json.loads((work / "explore" / "win" / "record.json").read_text())
    assert rec["window"]["base"]["date_from"] == "2021-03-01"
    assert rec["window"]["variant"]["date_from"] == "2021-03-01"
    assert rec["window"]["base"]["n_tables_merged"] == rec["window"]["variant"]["n_tables_merged"]
    assert rec["window"]["base"]["n_tables_merged"] < 4
    assert rec["map_comparison"]["procrustes_rmsd"] < 1e-9  # still the null comparison


def test_a_windowed_run_says_on_its_page_that_its_floor_is_higher(world):
    """A window narrows both arms, so the control starts further from the published map and the
    run is blunter. On the real vidrl h1pdm map the floor goes from 0.0003 to 0.305, which is a
    limit a reader must have, so the page states it."""
    _, _, _, work = world
    assert main(_argv(world, "", "--window", "2021-03-01", name="winpage")) == 0
    page = (work / "explore" / "winpage" / "explore.html").read_text()
    assert "its floor is much higher than the full map" in page
    assert main(_argv(world, "", name="fullpage")) == 0
    assert (
        "its floor is much higher"
        not in (work / "explore" / "fullpage" / "explore.html").read_text()
    )


def test_a_window_may_state_both_ends(tmp_path):
    path = window_variant("2021-02-01:2021-03-31", tmp_path / "v.toml", tmp_path / "w.toml")
    assert 'date_from = "2021-02-01"' in path.read_text()
    assert 'date_to = "2021-03-31"' in path.read_text()


def test_a_window_with_no_dates_is_refused(tmp_path):
    with pytest.raises(ExploreError, match="neither a start nor an end"):
        window_variant(":", tmp_path / "v.toml", tmp_path / "w.toml")


def test_scratch_starts_are_not_seeded(world):
    """The expensive arm. One start on a tiny map, only to prove it is a different question:
    nothing is seeded, so the before/after stress is not a before/after."""
    _, _, _, work = world
    assert main(_argv(world, "", "--scratch", "--starts", "1", name="scratch")) == 0
    rec = json.loads((work / "explore" / "scratch" / "record.json").read_text())
    # production's default: every start rough, the best scratch_refine refined fine
    assert rec["maps"]["base"]["placement"] == "scratch rough+refine"
    assert rec["maps"]["base"]["seeded_points"] == 0
    assert rec["maps"]["base"]["seed_stress_is_comparable"] is False


def test_a_run_config_that_publishes_is_refused(world, tmp_path):
    """Explore publishes nothing; a run config copied from production must say so out loud."""
    base, run, _, _ = world
    publishing = tmp_path / "publishing.toml"
    publishing.write_text(run.read_text().replace("publish = false", "publish = true"))
    with pytest.raises(ExploreError, match="publishes nothing"):
        load_config(publishing, RunSettings)


def test_a_misspelt_key_in_the_variant_is_refused_by_name(world):
    with pytest.raises(ConfigError) as caught:
        main(_argv(world, '[tables]\ndate_fromm = "2021-03-01"\n', name="typo"))
    assert "date_fromm: unknown key" in str(caught.value)


def test_the_arguments_a_run_needs_are_required(world):
    with pytest.raises(SystemExit):
        parse_args([])  # no base, variant, run, --name or --seed-from
    args = parse_args(["b.toml", "v.toml", "r.toml", "--name", "n", "--seed-from", "s.ace"])
    assert args.starts == 1 and args.seed == 1 and args.threads is None
    assert args.scratch is False and args.window is None
