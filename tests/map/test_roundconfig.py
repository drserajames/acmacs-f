"""Reading a round's maps.toml: what it accepts, and what it refuses."""

import datetime as dt
from pathlib import Path

import pytest

from af.map.roundconfig import ConfigError, load_maps_config

GOOD = """
vaccine_list = "vaccines.py"
af_data = "shared/acmacs-f-data"
figures = "figures.toml"
vaccine_defaults = "shared/vaccine-defaults.toml"

[titles]
labs = { LAB = "Lab" }
assays = { HI = "HI", NEUT = "Neut" }
assay_subtypes = ["A(H3N2)"]

[defaults]
must_show_since = 2025-09-01
previous_round = "../previous"

[[defaults.windows]]
name = "all"
[[defaults.windows]]
name = "12m"
since = 2025-09-01

[[frames]]
subtype = "A(H3N2)"
size = 25
[[frames]]
subtype = "B"
assay = "HI"
size = 15

[[maps]]
folder = "example-lab"
clade_scheme = "clades-v2"
layout_stand_in = "charts/example.ace"

  [[maps.moves]]
  name = "pull strays in"
  reason = "decided at the meeting"
  decided = 2026-09-22
  movers = ["ONE", "TWO"]
  target_legend = "a clade"
  max_stress_rise = 5.0
  max_from_target = 2.5

  [[maps.hides]]
  name = "H-1"
  reason = "outliers that did not hold"
  decided = 2026-09-23
  designations = ["ONE"]
"""


def write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "maps.toml"
    p.write_text(text)
    return p


def test_loads_and_resolves_paths_against_the_file(tmp_path: Path) -> None:
    config, vaccine_list = load_maps_config(write(tmp_path, GOOD))
    assert vaccine_list == (tmp_path / "vaccines.py").resolve()
    assert config.defaults.must_show_since == dt.date(2025, 9, 1)
    assert [w.name for w in config.defaults.windows] == ["all", "12m"]
    assert config.defaults.windows[0].since is None
    assert config.frame_size("A(H3N2)", "HINT") == 25  # subtype rule covers every assay
    assert config.frame_size("B", "HI") == 15
    one = config.maps[0]
    assert one.moves[0].decided == dt.date(2026, 9, 22)
    assert one.hides[0].load() == ("ONE",)
    assert one.layout_stand_in == (tmp_path / "charts/example.ace").resolve()


# Invented names, built rather than written out (see tools/WHO-DATA-GATE.md).
OLD_ONE = "/".join(("OLDTOWN", "1", "2009"))
OLD_TWO = "/".join(("OLDTOWN", "2", "2010"))
VACCINE_RULES = f"""
  [[maps.vaccine_disable]]
  name = "{OLD_ONE}"
  reason = "superseded"
  decided = 2026-09-20

  [[maps.vaccine_choose]]
  name = "{OLD_TWO}"
  reason = "the reference preparation"
  passage_class = "cell"
  passage = "MDCK1"
"""


def test_vaccine_rules_may_say_when_they_were_decided(tmp_path: Path) -> None:
    config, _ = load_maps_config(write(tmp_path, GOOD + VACCINE_RULES))
    (m,) = config.maps
    assert m.vaccine_disable[0].decided == dt.date(2026, 9, 20)
    assert m.vaccine_choose[0].decided is None  # optional: older rules carry no date
    bad = GOOD + VACCINE_RULES.replace("2026-09-20", '"20 Sep"')
    with pytest.raises(ConfigError, match="vaccine_disable"):
        load_maps_config(write(tmp_path, bad))


def test_unknown_key_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="unknown key"):
        load_maps_config(write(tmp_path, GOOD.replace("size = 25", "size = 25\nsized = 30")))


def test_frame_size_must_exist_for_the_subtype(tmp_path: Path) -> None:
    config, _ = load_maps_config(write(tmp_path, GOOD))
    with pytest.raises(ValueError, match="no frame size"):
        config.frame_size("A(H1N1)", "HI")


def test_a_map_needs_a_chain_or_a_stand_in(tmp_path: Path) -> None:
    text = GOOD.replace('layout_stand_in = "charts/example.ace"', "")
    with pytest.raises(ValueError, match="needs exactly one of chain, layout_stand_in or pinned"):
        load_maps_config(write(tmp_path, text))


def test_hide_designations_from_a_file(tmp_path: Path) -> None:
    (tmp_path / "hides.txt").write_text("# why\nONE\n\nTWO\n")
    text = GOOD.replace('designations = ["ONE"]', 'designations_file = "hides.txt"')
    config, _ = load_maps_config(write(tmp_path, text))
    assert config.maps[0].hides[0].load() == ("ONE", "TWO")


def test_windows_are_required(tmp_path: Path) -> None:
    text = "\n".join(
        ln
        for ln in GOOD.splitlines()
        if "windows" not in ln
        and ln.strip() not in ('name = "all"', 'name = "12m"', "since = 2025-09-01")
    )
    with pytest.raises(ConfigError, match="at least one window|must_show_since"):
        load_maps_config(write(tmp_path, text))


STORE_COLOURING = """
[colouring]
source = "store"
clade_tables = { snapshot = "shared/clade-tables/0123456789ab" }
nomenclature = "shared/nomenclature"
"""


def test_colouring_defaults_to_the_stand_in(tmp_path: Path) -> None:
    config, _ = load_maps_config(write(tmp_path, GOOD))
    assert config.colouring.source == "stand-in"


def test_store_colouring_resolves_its_paths(tmp_path: Path) -> None:
    config, _ = load_maps_config(write(tmp_path, GOOD + STORE_COLOURING))
    c = config.colouring
    assert c.source == "store"
    assert c.clade_tables is not None
    assert c.clade_tables.snapshot == (tmp_path / "shared/clade-tables/0123456789ab").resolve()
    assert config.af_data == (tmp_path / "shared/acmacs-f-data").resolve()


def test_store_colouring_reads_a_rounds_sequence_pin(tmp_path: Path) -> None:
    """A past round's maps colour only by the sequences it held (af.seq.round_pin)."""
    text = GOOD + STORE_COLOURING + 'sequence_pin = "pins/pin.toml"\n'
    config, _ = load_maps_config(write(tmp_path, text))
    assert config.colouring.sequence_pin == (tmp_path / "pins/pin.toml").resolve()
    unpinned, _ = load_maps_config(write(tmp_path, GOOD + STORE_COLOURING))
    assert unpinned.colouring.sequence_pin is None


SHA = "0123456789abcdef" * 4


def test_store_colouring_names_its_chart_names_table_by_path_and_hash(tmp_path: Path) -> None:
    """Q417: the join's lookup table is named by path AND content hash; no default."""
    names = f'chart_names = "pins/names.tsv"\nchart_names_sha256 = "{SHA}"\n'
    text = GOOD + STORE_COLOURING + names
    config, _ = load_maps_config(write(tmp_path, text))
    assert config.colouring.chart_names == (tmp_path / "pins/names.tsv").resolve()
    assert config.colouring.chart_names_sha256 == SHA
    plain, _ = load_maps_config(write(tmp_path, GOOD + STORE_COLOURING))
    assert (plain.colouring.chart_names, plain.colouring.chart_names_sha256) == (None, None)


@pytest.mark.parametrize(
    "lines",
    [
        'chart_names = "pins/names.tsv"\n',
        f'chart_names_sha256 = "{SHA}"\n',
        'chart_names = "pins/names.tsv"\nchart_names_sha256 = "not-a-hash"\n',
        'chart_names = "pins/names.tsv"\nchart_names_sha256 = 12\n',
    ],
)
def test_chart_names_needs_both_a_path_and_a_sha256(tmp_path: Path, lines: str) -> None:
    with pytest.raises(ConfigError, match="chart_names"):
        load_maps_config(write(tmp_path, GOOD + STORE_COLOURING + lines))


def test_store_colouring_keeps_dead_rows_only_when_asked(tmp_path: Path) -> None:
    """A fidelity setting: off unless the round's config turns it on, and a boolean."""
    plain, _ = load_maps_config(write(tmp_path, GOOD + STORE_COLOURING))
    assert plain.colouring.keep_dead_rows is False
    kept, _ = load_maps_config(write(tmp_path, GOOD + STORE_COLOURING + "keep_dead_rows = true\n"))
    assert kept.colouring.keep_dead_rows is True
    with pytest.raises(ConfigError, match="keep_dead_rows"):
        load_maps_config(write(tmp_path, GOOD + STORE_COLOURING + 'keep_dead_rows = "yes"\n'))


def test_colouring_versions_pin_sequences_and_clades_only(tmp_path: Path) -> None:
    """[colouring] versions: a past round pins the sequences and clades its colours were read
    from (so its nomenclature commit too); kept sorted; serology and non-versions refused."""
    plain, _ = load_maps_config(write(tmp_path, GOOD + STORE_COLOURING))
    assert plain.colouring.versions == ()
    text = (
        GOOD + STORE_COLOURING + "[colouring.versions]\n"
        '"clades/h3" = "0123456789abcdef"\n"clades/h1" = "fedcba9876543210"\n'
    )
    pinned, _ = load_maps_config(write(tmp_path, text))
    assert pinned.colouring.versions == (
        ("clades/h1", "fedcba9876543210"), ("clades/h3", "0123456789abcdef")
    )  # fmt: skip
    for bad in ('"serology/all" = "0123456789abcdef"', '"clades/h1" = "HEAD"'):
        with pytest.raises(ConfigError, match="versions"):
            load_maps_config(
                write(tmp_path, GOOD + STORE_COLOURING + f"[colouring.versions]\n{bad}\n")
            )


def test_paint_clade_defaults_to_evidence_and_takes_placement(tmp_path: Path) -> None:
    """Q455: [colouring] paint_clade is opt-in per round; anything but the two values is refused."""
    plain, _ = load_maps_config(write(tmp_path, GOOD + STORE_COLOURING))
    assert plain.colouring.paint_clade == "evidence"
    placed, _ = load_maps_config(
        write(tmp_path, GOOD + STORE_COLOURING + 'paint_clade = "placement"\n')
    )
    assert placed.colouring.paint_clade == "placement"
    with pytest.raises(ConfigError, match="paint_clade"):
        load_maps_config(write(tmp_path, GOOD + STORE_COLOURING + 'paint_clade = "tree"\n'))


def test_colouring_source_must_be_said(tmp_path: Path) -> None:
    text = GOOD + STORE_COLOURING.replace('source = "store"\n', "")
    with pytest.raises(ConfigError, match="source is required"):
        load_maps_config(write(tmp_path, text))


def test_store_colouring_needs_its_inputs(tmp_path: Path) -> None:
    text = GOOD + STORE_COLOURING.replace('nomenclature = "shared/nomenclature"\n', "")
    with pytest.raises(ConfigError, match="needs colouring.nomenclature"):
        load_maps_config(write(tmp_path, text))


def test_store_colouring_refuses_a_scheme_stand_in(tmp_path: Path) -> None:
    """Half a round on each source would draw one virus in two colours on facing pages."""
    text = (
        GOOD.replace(
            'layout_stand_in = "charts/example.ace"',
            'layout_stand_in = "charts/example.ace"\nscheme_stand_in = "charts/styled.ace"',
        )
        + STORE_COLOURING
    )
    with pytest.raises(ConfigError, match="still set scheme_stand_in: example-lab"):
        load_maps_config(write(tmp_path, text))


def test_unknown_colouring_source(tmp_path: Path) -> None:
    text = GOOD + STORE_COLOURING.replace('"store"', '"chart"')
    with pytest.raises(ConfigError, match="expected one of"):
        load_maps_config(write(tmp_path, text))


STAND_IN_DEFAULT = STORE_COLOURING.replace('source = "store"', 'source = "stand-in"')


def map_colouring(source: str) -> str:
    """GOOD with the example map's own colouring set."""
    scheme = 'clade_scheme = "clades-v2"'
    return GOOD.replace(scheme, f'{scheme}\ncolouring = "{source}"')


def test_one_map_can_switch_to_the_store(tmp_path: Path) -> None:
    """Sarah, 29 Sep: maps switch one at a time, each once its loss is within the limit."""
    text = map_colouring("store") + STAND_IN_DEFAULT
    config, _ = load_maps_config(write(tmp_path, text))
    assert config.colouring.source == "stand-in"
    assert config.colour_source(config.maps[0]) == "store"


def test_a_store_map_needs_the_store_inputs_even_under_a_stand_in_default(tmp_path: Path) -> None:
    text = map_colouring("store")
    with pytest.raises(ConfigError, match=r"store colouring \(example-lab\) needs"):
        load_maps_config(write(tmp_path, text))


def test_a_map_can_stay_on_the_stand_in_under_a_store_default(tmp_path: Path) -> None:
    text = (
        GOOD.replace(
            'layout_stand_in = "charts/example.ace"',
            'layout_stand_in = "charts/example.ace"\nscheme_stand_in = "charts/styled.ace"'
            '\ncolouring = "stand-in"',
        )
        + STORE_COLOURING
    )
    config, _ = load_maps_config(write(tmp_path, text))
    assert config.colour_source(config.maps[0]) == "stand-in"


def test_unknown_map_colouring(tmp_path: Path) -> None:
    text = map_colouring("chart")
    with pytest.raises((ConfigError, ValueError), match="expected one of"):
        load_maps_config(write(tmp_path, text))


def test_af_data_is_required(tmp_path: Path) -> None:
    """One root for acmacs-f-data, required: the sera markers are read for every map."""
    text = GOOD.replace('af_data = "shared/acmacs-f-data"\n', "")
    with pytest.raises(ConfigError, match="af_data .* is required"):
        load_maps_config(write(tmp_path, text))


def test_figures_is_required_and_resolves_against_the_file(tmp_path: Path) -> None:
    """The round's figures.toml names the font files every map is drawn in."""
    config, _ = load_maps_config(write(tmp_path, GOOD))
    assert config.figures == (tmp_path / "figures.toml").resolve()
    with pytest.raises(ConfigError, match="figures .* is required"):
        load_maps_config(write(tmp_path, GOOD.replace('figures = "figures.toml"\n', "")))


def test_titles_are_required_and_read(tmp_path: Path) -> None:
    config, _ = load_maps_config(write(tmp_path, GOOD))
    assert config.titles.labs == {"LAB": "Lab"} and config.titles.assay_subtypes == ("A(H3N2)",)
    block = '[titles]\nlabs = { LAB = "Lab" }\nassays = { HI = "HI", NEUT = "Neut" }\n'
    without = GOOD.replace(block + 'assay_subtypes = ["A(H3N2)"]\n', "")
    with pytest.raises(ConfigError, match=r"\[titles\] .* is required"):
        load_maps_config(write(tmp_path, without))
    typo = GOOD.replace("assay_subtypes =", "assay_subtype =")
    with pytest.raises(ConfigError, match="unknown key"):
        load_maps_config(write(tmp_path, typo))


def test_colouring_may_not_carry_its_own_af_data(tmp_path: Path) -> None:
    text = GOOD + STORE_COLOURING + 'af_data = "elsewhere"\n'
    with pytest.raises(ConfigError, match="moved to the top-level af_data"):
        load_maps_config(write(tmp_path, text))


BLOCK = """
  [[maps.blocks]]
  name = "outliers to the clade"
  reason = "decided at the meeting"
  decided = 2026-10-07
  movers = ["ONE", "TWO"]
  target_legend = "a clade"
  max_stress_rise = 60.0
  settled_within = 2.0
  min_settled = 2
  max_other_move = 4.0
"""


def test_a_block_takes_a_fixed_shift_or_a_target(tmp_path: Path) -> None:
    fixed = BLOCK + 'shift = [1.0, -2.0]\nderived_from = "the old layout"\n'
    config, _ = load_maps_config(write(tmp_path, GOOD + fixed))
    (b,) = config.maps[0].blocks
    assert b.shift == (1.0, -2.0) and b.to is None
    config, _ = load_maps_config(write(tmp_path, GOOD + BLOCK + 'to = "target-median"\n'))
    (b,) = config.maps[0].blocks
    assert b.to == "target-median" and b.shift is None and b.derived_from is None


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ('to = "target-median"\nshift = [1.0, 2.0]\n', "computes the shift"),
        ('to = "somewhere"\n', "to must be"),
        ("shift = [1.0, 2.0]\n", "needs derived_from"),
        ("", "shift must be"),
    ],
)
def test_a_block_placement_is_checked_on_load(tmp_path: Path, extra: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_maps_config(write(tmp_path, GOOD + BLOCK + extra))


FRAME_SHIFT = """
  [maps.frame_shift]
  name = "title crowding"
  reason = "old antigens crowd under the title; the shipped page keeps them clear"
  decided = 2026-10-23
  dx = -0.7
  dy = 2.1
"""


def test_a_map_may_shift_its_frame_by_hand_with_a_reason(tmp_path: Path) -> None:
    from af.map.build import shift_frame
    from af.map.viewport import Frame

    config, _ = load_maps_config(write(tmp_path, GOOD + FRAME_SHIFT))
    (m,) = config.maps
    assert m.frame_shift is not None and (m.frame_shift.dx, m.frame_shift.dy) == (-0.7, 2.1)
    moved, record = shift_frame(Frame(-7.2, 3.5, 15.0), m.frame_shift)
    assert (moved.x, moved.y, moved.size) == pytest.approx((-7.9, 5.6, 15.0))
    assert record["searched"] == [-7.2, 3.5, 15.0] and record["reason"].startswith("old antigens")
    assert load_maps_config(write(tmp_path, GOOD))[0].maps[0].frame_shift is None
    with pytest.raises(ConfigError, match="unknown key"):
        load_maps_config(
            write(tmp_path, GOOD + FRAME_SHIFT.replace("dy = 2.1", "dy = 2.1\nsize = 9"))
        )


NEW_ANTIGENS = """
[[new_antigen_outlines]]
name = "since the VCM"
since = 2026-09-21
outline_width = 3.0
reason = "thin, as ae's interim reports"
previous_maps = { "example-lab" = "lab/example/merged-strict@0123456789abcdef" }

[[new_antigen_outlines]]
name = "since the last interim"
since = 2026-09-21
outline_width = 6.0
reason = "thick: the first interim's cut-off is the VCM's"
"""


def test_new_antigen_outlines_are_read_in_order_and_off_by_default(tmp_path: Path) -> None:
    config, _ = load_maps_config(write(tmp_path, GOOD + NEW_ANTIGENS))
    vcm, interim = config.new_antigen_outlines
    assert (vcm.since, vcm.outline_width, vcm.colour) == (dt.date(2026, 9, 21), 3.0, "black")
    assert vcm.previous_map("example-lab") == ("lab/example/merged-strict", "0123456789abcdef")
    assert interim.outline_width == 6.0 and interim.previous_maps == {}
    assert load_maps_config(write(tmp_path, GOOD))[0].new_antigen_outlines == ()
    with pytest.raises(ConfigError, match="unknown key"):
        load_maps_config(
            write(tmp_path, GOOD + NEW_ANTIGENS.replace("outline_width = 3.0", "width = 3.0"))
        )


ROTATION = """
  [[maps.rotations]]
  name = "quarter turn"
  reason = "matches the reviewer's picture"
  decided = 2026-09-23
  degrees = 90.0
"""


def test_a_rotation_names_the_round_it_was_decided_against(tmp_path: Path) -> None:
    text = GOOD + ROTATION + '  reference = "previous"\n'
    config, _ = load_maps_config(write(tmp_path, text))
    (r,) = config.maps[0].rotations
    assert (r.name, r.degrees, r.reference, r.reflect) == ("quarter turn", 90.0, "previous", False)
    with pytest.raises(ConfigError, match="needs reference, the previous round"):
        load_maps_config(write(tmp_path, GOOD + ROTATION))


def test_a_rotation_is_refused_against_another_reference_or_none(tmp_path: Path) -> None:
    """A hand rotation turns the map from where the fit to its own reference leaves it: carried to
    a build oriented on a map that already holds the turn, it would turn the map twice."""
    from typing import Any, cast

    from af.map.build import BuildError, orientation_for

    (tmp_path / "cfg").mkdir()
    (tmp_path / "previous/example-lab").mkdir(parents=True)
    (tmp_path / "previous/example-lab/styled.ace").write_text("{}")
    text = GOOD + ROTATION + '  reference = "older-round"\n'
    config, _ = load_maps_config(write(tmp_path / "cfg", text))
    chart = cast(Any, None)
    with pytest.raises(BuildError, match="decided against older-round, but this build orients to"):
        orientation_for(chart, cast(Any, None), config.maps[0], config, "clades-v2")
    text = text.replace('previous_round = "../previous"\n', "")
    config, _ = load_maps_config(write(tmp_path / "cfg", text))
    with pytest.raises(BuildError, match="but this build orients to none"):
        orientation_for(chart, cast(Any, None), config.maps[0], config, "clades-v2")


MOVE_TO = """
  [[maps.moves_to]]
  name = "back where shipped"
  reason = "decided at the meeting"
  decided = 2026-11-24
  movers = ["ONE"]
  target = "shipped"
  reference_round = "rounds/2025-0921-example"
  max_stress_rise = 5.0
  max_from_target = 0.5
  relax = false
"""


def test_moves_to_reads_both_target_forms(tmp_path: Path) -> None:
    config, _ = load_maps_config(write(tmp_path, GOOD + MOVE_TO))
    (m,) = config.maps[0].moves_to
    assert (m.target, m.reference, m.relax, m.frame_rotations) == ("shipped", None, False, None)
    assert m.reference_round == (tmp_path / "rounds/2025-0921-example").resolve()
    assert m.load_movers() == ("ONE",)
    xy = MOVE_TO.replace(
        'target = "shipped"', "target = [1.5, -2]\n  frame_rotations = []"
    ).replace('reference_round = "rounds/2025-0921-example"', 'reference = "2025-0825-previous"')
    config, _ = load_maps_config(write(tmp_path, GOOD + xy))
    (m,) = config.maps[0].moves_to
    assert m.target == (1.5, -2.0) and m.frame_rotations == ()
    assert (m.reference, m.reference_round) == ("2025-0825-previous", None)


@pytest.mark.parametrize(
    "old, new, message",
    [
        ("relax = false", "", "needs relax"),
        ("relax = false", 'relax = "no"', "relax must be true or false"),
        ('reference_round = "rounds/2025-0921-example"', "", "needs reference_round"),
        (
            'reference_round = "rounds/2025-0921-example"',
            'reference_round = "rounds/x"\n  reference = "x"',
            "and no reference",
        ),
        ('target = "shipped"', 'target = "median"', 'expected "shipped" or'),
        ('target = "shipped"', "target = [1.0]", "target must be"),
        ('target = "shipped"', "target = [1.0, 2.0]", "needs frame_rotations"),
        (
            'target = "shipped"',
            "target = [1.0, 2.0]\n  frame_rotations = []",
            "and no reference_round",
        ),
        ("relax = false", "relax = false\n  frame_rotations = []", "for an \\[x, y\\] target only"),
        ("relax = false", "relax = false\n  relaxed = true", "unknown key"),
        ('movers = ["ONE"]', "", "no movers"),
        ('movers = ["ONE"]', 'movers = ["ONE"]\n  movers_file = "m.txt"', "not both"),
    ],
)
def test_moves_to_refuses(tmp_path: Path, old: str, new: str, message: str) -> None:
    (tmp_path / "m.txt").write_text("ONE\n")
    with pytest.raises(ConfigError, match=message):
        load_maps_config(write(tmp_path, GOOD + MOVE_TO.replace(old, new)))


def test_colouring_naming_acmacs_data_is_refused(tmp_path: Path) -> None:
    """Q435: no round reads acmacs-data's working tree; the message names the replacement."""
    old = STORE_COLOURING.replace(
        'clade_tables = { snapshot = "shared/clade-tables/0123456789ab" }',
        'acmacs_data = "shared/acmacs-data"',
    )
    with pytest.raises(ConfigError, match="colouring.acmacs_data: af no longer reads"):
        load_maps_config(write(tmp_path, GOOD + old))


def test_live_clade_tables_need_a_directory_of_their_own(tmp_path: Path) -> None:
    live = STORE_COLOURING.replace(
        'clade_tables = { snapshot = "shared/clade-tables/0123456789ab" }',
        'clade_tables = { live = "shared/acmacs-data" }',
    )
    with pytest.raises(ConfigError, match="live needs into"):
        load_maps_config(write(tmp_path, GOOD + live))


def test_a_map_may_name_its_own_clade_tables_snapshot(tmp_path: Path) -> None:
    """Opt-in (00-v34): a past round's map styled from another commit than the round's."""
    own = 'clade_tables = { snapshot = "shared/clade-tables/older" }\n'
    text = (GOOD + STORE_COLOURING).replace('folder = "', own + 'folder = "', 1)
    config, _ = load_maps_config(write(tmp_path, text))
    tables = config.maps[0].clade_tables
    assert tables is not None
    assert tables.snapshot == (tmp_path / "shared/clade-tables/older").resolve()
    assert all(m.clade_tables is None for m in config.maps[1:])


STORED = """
[[new_antigen_outlines]]
name = "new since the report before last"
since = 2026-02-23
outline_width = 3.0
reason = "ae -new-2, read from the pinned chart"
stored_new = 2

[[new_antigen_outlines]]
name = "new since the last report"
since = 2026-08-05
outline_width = 6.0
reason = "ae -new-1, read from the pinned chart"
stored_new = 1
"""

GREYS = """
[new_antigen_outline_greys]
window_grey = "outline"
unpainted = "outline"
reason = "as the shipped TC pages drew them (Q456a)"
"""


def test_a_pinned_round_reads_the_stored_flag_and_says_what_greys_get(tmp_path: Path) -> None:
    from af.map.new_antigens import SUPPRESS_GREYS, OutlineGreys

    config, _ = load_maps_config(write(tmp_path, GOOD + STORED))
    assert [t.stored_new for t in config.new_antigen_outlines] == [2, 1]
    assert config.new_antigen_outline_greys == SUPPRESS_GREYS  # Sarah, 26 Oct 2026, by default
    config, _ = load_maps_config(write(tmp_path, GOOD + STORED + GREYS))
    assert config.new_antigen_outline_greys == OutlineGreys(window_grey=False, unpainted=False)
    with pytest.raises(ConfigError, match="unpainted is required"):
        load_maps_config(write(tmp_path, GOOD + GREYS.replace('unpainted = "outline"\n', "")))
    with pytest.raises(ConfigError, match="must be suppress or outline"):
        load_maps_config(write(tmp_path, GOOD + GREYS.replace('"outline"', '"yes"', 1)))
    with pytest.raises(ConfigError, match="stored_new must be an integer"):
        text = GOOD + STORED.replace("stored_new = 2", 'stored_new = "2"')
        load_maps_config(write(tmp_path, text))
    with pytest.raises(ConfigError, match="give one"):
        load_maps_config(
            write(tmp_path, GOOD + STORED.replace(
                "stored_new = 2", 'stored_new = 2\nprevious_maps = { "x" = "a/b@0123" }'
            ))
        )  # fmt: skip


def test_non_ferret_sera_is_per_round_with_a_per_map_override(tmp_path: Path) -> None:
    """Sarah, Q463: exclude non-ferret sera from track N, include in track V. One round can draw
    both af's own charts and charts pinned to reproduce an AD map, so the policy is per map with a
    round default -- and the default is what every round did before Q463, so an existing config
    keeps building exactly what it built."""
    from af.chart.sera import REFUSE, REPORT

    config, _ = load_maps_config(write(tmp_path, GOOD))
    assert config.non_ferret_sera == REPORT
    assert all(m.non_ferret_sera is None for m in config.maps)
    assert all(config.non_ferret_policy(m) == REPORT for m in config.maps)

    config, _ = load_maps_config(write(tmp_path, f'non_ferret_sera = "{REFUSE}"\n' + GOOD))
    assert config.non_ferret_sera == REFUSE
    assert all(config.non_ferret_policy(m) == REFUSE for m in config.maps)

    # one map pinned to an AD chart keeps AD's sera while the rest of the round refuses
    second = '\n[[maps]]\nfolder = "other-lab"\nclade_scheme = "clades-v2"\n'
    second += 'layout_stand_in = "charts/example.ace"\n'
    text = (f'non_ferret_sera = "{REFUSE}"\n' + GOOD + second).replace(
        'folder = "', f'non_ferret_sera = "{REPORT}"\nfolder = "', 1
    )
    config, _ = load_maps_config(write(tmp_path, text))
    # two maps, so the override is checked against a map that does NOT set it: on a one-map
    # config the maps[1:] assertion below is an empty slice and all() passes vacuously
    assert [m.folder for m in config.maps] == ["example-lab", "other-lab"]
    assert config.non_ferret_policy(config.maps[0]) == REPORT
    assert [config.non_ferret_policy(m) for m in config.maps[1:]] == [REFUSE]


def test_an_unknown_non_ferret_policy_is_rejected_at_load(tmp_path: Path) -> None:
    """A typo must not leave the setting at its default and silently draw the serum (the reason
    this file validates every key at all)."""
    with pytest.raises(ConfigError, match="non_ferret_sera 'exclude': expected one of"):
        load_maps_config(write(tmp_path, 'non_ferret_sera = "exclude"\n' + GOOD))
    # a map's own bad value is raised by MapConfig itself, as a sibling key's is (see the
    # colouring case above): the loader does not wrap the per-map dataclass's ValueError
    text = GOOD.replace('folder = "', 'non_ferret_sera = "exclude"\nfolder = "', 1)
    with pytest.raises((ConfigError, ValueError), match="non_ferret_sera 'exclude': expected one"):
        load_maps_config(write(tmp_path, text))
    text = GOOD.replace('folder = "', 'non_ferret_seraa = "report"\nfolder = "', 1)
    with pytest.raises(ConfigError, match="non_ferret_seraa"):
        load_maps_config(write(tmp_path, text))


def test_the_drawn_chart_carries_its_frame_unless_the_round_says_baked(tmp_path: Path) -> None:
    config, _ = load_maps_config(write(tmp_path, GOOD))
    assert config.defaults.drawn_frame == "carried"  # as AD stores it (Q648)
    baked = GOOD.replace(
        'previous_round = "../previous"', 'previous_round = "../previous"\ndrawn_frame = "baked"'
    )
    config, _ = load_maps_config(write(tmp_path, baked))
    assert config.defaults.drawn_frame == "baked"
    wrong = GOOD.replace(
        'previous_round = "../previous"', 'previous_round = "../previous"\ndrawn_frame = "tilted"'
    )
    with pytest.raises(ConfigError, match="drawn_frame 'tilted'"):
        load_maps_config(write(tmp_path, wrong))
