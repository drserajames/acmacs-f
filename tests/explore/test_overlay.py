"""The explore overlay: a variant is a partial chain file over a production one, validated by the
production schema, and equal to hand-editing the base."""

import dataclasses
import datetime
import tomllib
from pathlib import Path

import pytest

from af.chain.config import ChainSettings, data_root, load_chain_config
from af.explore.overlay import (
    OverlayError,
    deep_merge,
    effective_toml,
    overlay,
    write_effective,
)
from af.util.config import ConfigError, load_config

from ..chain.sera_markers import write_markers
from ..chain.synthetic import make_tables

GROUP = "h9-hi-example-lab"

BASE = """\
name = "h9-hi-example-lab"
seed = 1
[tables]
directory = "tables"
group = "h9-hi-example-lab"
date_from = "2021-01-01"
exclude = []
[options]
minimum_column_basis = "none"
merge_all = true
scratch_starts = 1000
[[select.remove]]
what = "antigens"
name = "EXAMPLETOWN"
reason = "example"
[[reference]]
label = "previous"
chart = "round/example/map.ace"
"""


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _as_pinned(settings, base):
    """`settings` as the overlay returns it: the markers file pinned from the base's location,
    which a plain `load_config` leaves unset for `load_chain_config` to resolve from the path."""
    root = data_root(base)
    assert root is not None, "the fixture puts the base under a chains/ directory"
    markers = root / "rules" / "sera" / "non_ferret_markers.tsv"
    return dataclasses.replace(
        settings, select=dataclasses.replace(settings.select, non_ferret_markers=markers)
    )


@pytest.fixture
def base(tmp_path):
    """A base config where production would keep one: `<data repo>/chains/<lab>/<group>/
    <variant>.toml`, with the data repo's sera markers file where `data_root` finds it. Both
    matter: the dataset and the markers come from this LOCATION, not from the config's keys."""
    write_markers(tmp_path / "data" / "rules" / "sera" / "non_ferret_markers.tsv")
    path = _write(tmp_path / "data" / "chains" / "examplelab" / GROUP / "merged.toml", BASE)
    make_tables(path.parent / "tables", GROUP, n_tables=3)  # what `directory = "tables"` means
    return path


def test_a_misspelt_key_is_refused_and_named(base, tmp_path):
    variant = _write(tmp_path / "v" / "v.toml", "[options]\nscratch_strats = 20\n")
    with pytest.raises(ConfigError) as error:
        overlay(base, variant)
    assert error.value.problems == ["options.scratch_strats: unknown key"]


def test_every_problem_is_listed_at_once(base, tmp_path):
    variant = _write(
        tmp_path / "v" / "v.toml", 'colour = "red"\n[options]\nsd_limt = 2.0\nmerge_all = "yes"\n'
    )
    with pytest.raises(ConfigError) as error:
        overlay(base, variant)
    assert sorted(error.value.problems) == [
        "colour: unknown key",
        "options.merge_all: expected bool, got str 'yes'",
        "options.sd_limt: unknown key",
    ]


def test_the_overlay_equals_hand_editing_the_base(base, tmp_path):
    variant = _write(
        tmp_path / "v" / "v.toml",
        '[options]\nsd_limit = 2.0\ncolumn_bases = "table-only"\n'
        '[tables]\ndate_from = "2021-06-01"\n',
    )
    edited = BASE.replace('date_from = "2021-01-01"', 'date_from = "2021-06-01"').replace(
        "scratch_starts = 1000\n",
        'scratch_starts = 1000\nsd_limit = 2.0\ncolumn_bases = "table-only"\n',
    )
    by_hand = load_config(_write(base.parent / "edited.toml", edited), ChainSettings)
    assert overlay(base, variant).settings == _as_pinned(by_hand, base)


def test_an_empty_variant_is_the_base(base, tmp_path):
    variant = _write(tmp_path / "v" / "v.toml", "")
    assert overlay(base, variant).settings == _as_pinned(load_config(base, ChainSettings), base)


def test_an_array_in_the_variant_replaces_the_base_array(base, tmp_path):
    variant = _write(
        tmp_path / "v" / "v.toml",
        '[select]\nremove = []\n[[reference]]\nlabel = "another"\nchart = "x/y.ace"\n',
    )
    settings = overlay(base, variant).settings
    assert settings.select.remove == []  # the base's one rule is gone, not merged with
    assert [r.label for r in settings.reference] == ["another"]  # replaced, not appended
    assert settings.options.scratch_starts == 1000  # untouched keys stay


def test_a_table_that_is_a_value_replaces_rather_than_merges():
    """`[select] sequences` is a `dict[str, str]` VALUE, not a structure: a variant stating it
    states all of it, as for an array. Merging it key by key would mean an explicitly empty
    table could never clear one — the fault this rule was written for. Tested on `deep_merge`
    because a config carrying sequence rules is refused outright for its matcher rules."""
    merged = deep_merge(
        {"select": {"sequences": {"one": "v1", "two": "v2"}, "non_ferret_sera": "exclude"}},
        {"select": {"sequences": {"three": "v3"}}},
        ChainSettings,
    )
    assert merged["select"]["sequences"] == {"three": "v3"}  # replaced, not merged
    assert merged["select"]["non_ferret_sera"] == "exclude"  # [select] itself still merged
    assert (
        deep_merge(
            {"select": {"sequences": {"one": "v1"}}}, {"select": {"sequences": {}}}, ChainSettings
        )["select"]["sequences"]
        == {}
    )  # an empty table CLEARS


def test_a_nested_schema_table_still_merges_key_by_key(base, tmp_path):
    """The other half of the rule: `[options]` is a structure, so a variant naming one option
    leaves the rest of the base's alone."""
    variant = _write(tmp_path / "v" / "v.toml", "[options]\nsd_limit = 3.0\n")
    settings = overlay(base, variant).settings
    assert settings.options.sd_limit == 3.0
    assert settings.options.scratch_starts == 1000  # from the base
    assert settings.options.merge_all is True  # from the base


def test_deep_merge_leaves_its_inputs_alone():
    base = {"a": {"b": 1, "c": [1, 2]}, "d": 1}
    variant = {"a": {"c": [3]}, "e": 2}
    assert deep_merge(base, variant) == {"a": {"b": 1, "c": [3]}, "d": 1, "e": 2}
    assert base == {"a": {"b": 1, "c": [1, 2]}, "d": 1}


def test_a_relative_path_in_the_variant_is_refused(base, tmp_path):
    variant = _write(tmp_path / "v" / "v.toml", 'first_map = "seed.ace"\n')
    with pytest.raises(ConfigError, match=r"first_map: relative path 'seed.ace'"):
        overlay(base, variant)


def test_an_absolute_path_in_the_variant_is_kept(base, tmp_path):
    seed = tmp_path / "elsewhere" / "seed.ace"
    variant = _write(tmp_path / "v" / "v.toml", f'first_map = "{seed}"\n')
    assert overlay(base, variant).settings.first_map == seed


def test_the_bases_relative_paths_resolve_against_the_base(base, tmp_path):
    variant = _write(tmp_path / "v" / "v.toml", "")
    result = overlay(base, variant)
    assert result.settings.tables.directory == (base.parent / "tables").resolve()
    # written into the merged mapping absolute, so the effective file means the same anywhere
    assert Path(result.merged["tables"]["directory"]).is_absolute()
    # a string that is not a Path in the schema is left as written (a [[reference]] chart is
    # relative to the run config's references directory, not to the chain file)
    assert result.merged["reference"][0]["chart"] == "round/example/map.ace"


def test_the_effective_config_loads_through_productions_own_loader(base, tmp_path):
    """Not "it fails differently": the effective file must LOAD, and give what the base gives.

    This is the test that would have hidden the markers fault (07-chains-v19's review): a
    `pytest.raises(Exception)` here passes on the very error the pinning exists to prevent.
    """
    variant = _write(tmp_path / "v" / "v.toml", "")
    result = overlay(base, variant)
    effective = write_effective(result, tmp_path / "scratch" / "effective.toml")
    assert load_config(effective, ChainSettings) == result.settings

    from_base = load_chain_config(base)
    from_effective = load_chain_config(effective)
    # field by field, so a difference names itself; the sera policy carries the markers path
    for field in from_base.__dataclass_fields__:
        assert getattr(from_effective, field) == getattr(from_base, field), field
    assert from_effective.sera_policy.markers_path == from_base.sera_policy.markers_path
    assert from_effective.sera_policy.markers_sha256 == from_base.sera_policy.markers_sha256
    assert [t.table_id for t in from_effective.tables] == [t.table_id for t in from_base.tables]
    assert from_effective.tables  # a chain with no tables would make the comparison vacuous


def test_a_variant_reaches_the_map_options_through_that_loader(base, tmp_path):
    variant = _write(tmp_path / "v" / "v.toml", "[options]\nscratch_starts = 20\n")
    result = overlay(base, variant)
    effective = write_effective(result, tmp_path / "scratch" / "effective.toml")
    assert load_chain_config(base).options.scratch_starts == 1000
    assert load_chain_config(effective).options.scratch_starts == 20


def test_the_markers_file_is_pinned_from_the_bases_location(base, tmp_path):
    """Without pinning, an effective file elsewhere would resolve the markers against ITS own
    location: missing, or another data repo's."""
    result = overlay(base, _write(tmp_path / "v" / "v.toml", ""))
    expected = tmp_path / "data" / "rules" / "sera" / "non_ferret_markers.tsv"
    assert result.merged["select"]["non_ferret_markers"] == str(expected)
    assert result.settings.select.non_ferret_markers == expected


def test_a_variant_may_state_its_own_markers_file(base, tmp_path):
    mine = write_markers(tmp_path / "mine" / "markers.tsv")
    variant = _write(tmp_path / "v" / "v.toml", f'[select]\nnon_ferret_markers = "{mine}"\n')
    assert overlay(base, variant).settings.select.non_ferret_markers == mine


def test_the_effective_config_may_not_be_written_under_a_chains_tree(base, tmp_path):
    result = overlay(base, _write(tmp_path / "v" / "v.toml", ""))
    with pytest.raises(OverlayError, match="not under a chains/ tree"):
        write_effective(result, base.parent / "effective.toml")


def test_the_dataset_comes_from_the_bases_path_and_an_explore_run_renames_it(base, tmp_path):
    result = overlay(base, _write(tmp_path / "v" / "v.toml", ""))
    assert result.dataset == f"examplelab/{GROUP}/merged"
    assert result.explore_dataset("trial") == f"examplelab/{GROUP}/merged/explore-trial"
    with pytest.raises(OverlayError, match="one path segment"):
        result.explore_dataset("a/b")


def test_a_config_with_sequence_rules_is_refused(base, tmp_path):
    variant = _write(
        tmp_path / "v" / "v.toml",
        '[select]\nsequences = {example = "v1"}\n'
        '[[select.remove_by_sequence]]\nwhat = "antigens"\ntables_until = "2021-12-31"\n'
        'deletion = [1]\nunsequenced = "keep"\nties = "keep"\nreason = "example"\n',
    )
    with pytest.raises(ConfigError, match="explore cannot run a config with sequence rules"):
        overlay(base, variant)


def test_a_variant_may_empty_the_sequence_rules_as_the_refusal_says(base, tmp_path):
    """The refusal tells the user what to write; this is that instruction, run."""
    with_rules = BASE + (
        '[select]\nsequences = {example = "v1"}\n'
        '[[select.remove_by_sequence]]\nwhat = "antigens"\ntables_until = "2021-12-31"\n'
        'deletion = [1]\nunsequenced = "keep"\nties = "keep"\nreason = "example"\n'
    )
    rules_base = _write(base.parent / "with-rules.toml", with_rules)
    empty = _write(
        tmp_path / "v" / "empty.toml", "[select]\nremove_by_sequence = []\nsequences = {}\n"
    )
    settings = overlay(rules_base, empty).settings
    assert settings.select.remove_by_sequence == []
    assert settings.select.sequences == {}


def test_a_relative_markers_path_in_a_variant_cannot_defeat_the_pin(base, tmp_path):
    """The relative-path refusal must fire on the very key the overlay pins, or a variant could
    point the markers file at whatever directory the effective config happens to sit in."""
    variant = _write(tmp_path / "v" / "v.toml", '[select]\nnon_ferret_markers = "markers.tsv"\n')
    with pytest.raises(ConfigError, match=r"select.non_ferret_markers: relative path"):
        overlay(base, variant)


def test_the_writer_round_trips_what_a_chain_file_holds():
    merged = {
        "name": 'quote " and unicode é',
        "seed": 3,
        "x": 1.5,
        "flag": False,
        "when": datetime.date(2024, 1, 2),
        "words": ["a", "b"],
        "dates": [datetime.date(2024, 1, 2)],
        "empty": [],
        "table": {"k": 1, "inner": {"j": "x"}},
        "rows": [{"a": 1, "b": ["c"]}, {"a": 2, "b": []}],
    }
    assert tomllib.loads(effective_toml(merged)) == merged
