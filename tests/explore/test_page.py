"""The comparison page and its record.

What is tested here is not that the page looks right — it is that the page cannot say something
the run did not find: that a count never appears without its names, that the control's floor is
printed beside the variant's movement, and that the record holds everything needed to run the
thing again.
"""

import dataclasses
import json
import re
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from af.explore.maps import column_base_changes, compare_maps, map_arm
from af.explore.merge import ExploreError, timed_merges
from af.explore.overlay import overlay
from af.explore.page import (
    Run,
    figure,
    frame,
    html_page,
    paired_layouts,
    record,
    verdict,
    write_page,
)

from ..chain.sera_markers import write_markers
from ..chain.synthetic import make_tables
from .test_maps import BASE, GROUP, _seed_map, _variant

LOWER = """\
[[adjust_column_bases]]
rule = "lower"
by = 1.0
reason = "explore: a change whose direction is known before it runs"
decided = "test"
"""


@pytest.fixture
def base(tmp_path):
    pytest.importorskip("af.map.optimise")
    write_markers(tmp_path / "data" / "rules" / "sera" / "non_ferret_markers.tsv")
    path = tmp_path / "data" / "chains" / "examplelab" / GROUP / "merged.toml"
    path.parent.mkdir(parents=True)
    path.write_text(BASE)
    make_tables(path.parent / "tables", GROUP, n_tables=4)
    return path


def _run(base, tmp_path, variant_text="", name="test"):
    """A whole explore run, as `python -m af.explore` will do it."""
    variant = _variant(tmp_path, variant_text, name=f"{name}.toml")
    result = overlay(base, variant)
    base_arm, var_arm, merge_cmp = timed_merges(result, tmp_path / f"work-{name}", tmp_path / "s")
    seed = _seed_map(base_arm)
    seed_path = tmp_path / f"seed-{name}.ace"
    from af.chart.ace import write_chart

    write_chart(seed, seed_path)
    b = map_arm(base_arm, seed, starts=1, seed=3, threads=1)
    v = map_arm(var_arm, seed, starts=1, seed=3, threads=1)
    return Run(
        name=name,
        overlay=result,
        base=base_arm,
        variant=var_arm,
        base_map=b,
        variant_map=v,
        merge_comparison=merge_cmp,
        map_comparison=compare_maps(base_arm, var_arm, b, v),
        column_bases=column_base_changes(base_arm, var_arm),
        seed_map=seed_path,
        starts=1,
        seed=3,
        threads=1,
    )


# ----------------------------------------------------------------------
# the record


def test_the_record_holds_everything_needed_to_run_it_again(base, tmp_path):
    """Acceptance criterion 5: variant, base config sha, af source, window, seeds, starts."""
    run = _run(base, tmp_path, LOWER)
    rec = record(run)
    assert rec["variant_toml"] == LOWER  # the text, not a path that can be edited later
    assert len(rec["base_config_sha256"]) == 64
    assert rec["af"]["source"] and rec["af"]["version"]
    assert rec["optimiser"] == {"starts": 1, "seed": 3, "threads": 1}
    assert rec["window"]["base"]["n_tables_merged"] == 4
    assert rec["window"]["variant"]["selection"] == rec["window"]["base"]["selection"]
    assert set(rec["cpu_seconds"]) == {"base_merge", "variant_merge", "base_map", "variant_map"}
    assert rec["seed_map_sha256"] and rec["dataset"]


def test_the_record_is_json_and_is_read_back_after_writing(base, tmp_path):
    run = _run(base, tmp_path)
    page, rec_path = write_page(run, tmp_path / "out")
    assert page.exists() and rec_path.exists()
    rec = json.loads(rec_path.read_text())
    assert rec["name"] == "test"
    assert rec["map_comparison"]["procrustes_rmsd"] < 1e-9


def test_a_window_variant_records_the_window_it_actually_merged(base, tmp_path):
    """A stated window and a merged one differ when the store holds no table for part of it."""
    run = _run(base, tmp_path, '[tables]\ndate_from = "2021-03-01"\n', name="window")
    rec = record(run)
    assert rec["window"]["variant"]["date_from"] == "2021-03-01"
    assert rec["window"]["variant"]["n_tables_merged"] < rec["window"]["base"]["n_tables_merged"]
    assert rec["window"]["variant"]["first_table"] != rec["window"]["base"]["first_table"]


# ----------------------------------------------------------------------
# what the page may and may not say


def test_an_identical_pair_is_called_identical_and_not_inconclusive(base, tmp_path):
    """A map that did not move has not been drowned in noise: it has not moved. The two are
    different findings, and the page said the weaker one until this test was written."""
    run = _run(base, tmp_path)
    line, cls = verdict(run)
    assert cls == "same" and "identical" in line
    page = html_page(run, record(run))
    assert "the floor does not come into it" in page
    assert "cannot tell the variant from the noise" not in page


def test_a_variant_below_the_control_floor_is_called_inconclusive(base, tmp_path):
    """Fabricated on purpose: a movement smaller than the control's must never read as a
    finding, whatever produced it."""
    run = _run(base, tmp_path)
    run = _with(run, procrustes_rmsd=1e-4, control_rmsd_to_seed_map=1e-2, above_control=False)
    line, cls = verdict(run)
    assert cls == "floor" and "Inconclusive" in line
    assert "cannot tell the variant" in html_page(run, record(run))


def test_a_variant_above_the_control_floor_is_called_a_finding(base, tmp_path):
    run = _run(base, tmp_path, LOWER, name="lower")
    line, cls = verdict(run)
    assert cls == "moved", line
    assert run.map_comparison["above_control"] is True
    page = html_page(run, record(run))
    assert "moved the map further than the control did" in page


def test_the_control_floor_is_printed_beside_the_variant_number(base, tmp_path):
    """The page's whole discipline in one assertion: the two numbers are in the same table."""
    run = _run(base, tmp_path, LOWER, name="lower")
    page = html_page(run, record(run))
    floor = f"{run.map_comparison['control_rmsd_to_seed_map']:.4f}"
    assert floor in page
    assert "the control's own RMSD to the published map" in page


def test_every_count_on_the_page_carries_its_names(base, tmp_path):
    """`name_the_rows`: a count with no names is not a finding anybody can check."""
    dropped = """\
[[select.remove]]
what = "antigens"
reason = "explore: a row removed so the page has a name to print"
name = "TEST-101"
"""
    run = _run(base, tmp_path, dropped, name="dropped")
    rec = record(run)
    page = html_page(run, rec)
    assert rec["table_comparison"]["antigen_rows_only_base"]["count"] == 1
    assert "TEST-101" in page  # the name, beside the count
    assert run.map_comparison["top_movers"]
    assert run.map_comparison["top_movers"][0]["name"] in page


def test_changed_titres_are_listed_with_their_antigen_and_serum(base, tmp_path):
    """A titre count alone says nothing about what changed; the rows are named.

    One reading dropped from one table, so the number of changed titres is known before the
    run: the map keeps the row and the serum, and exactly that cell differs.
    """
    from af.chart.ace import read_chart

    path = sorted((base.parent / "tables").glob("*.ace"))[0]
    chart = read_chart(path)
    # by designation, as the rule matches: a name alone can stand for several preparations
    antigen = chart.antigens[0].designation()
    serum = chart.sera[0].designation()
    drop = f"""\
[[select.drop_cell]]
table = "{path.stem}"
antigen = "{antigen}"
serum = "{serum}"
reason = "explore: one reading dropped, so exactly one cell changes"
decided = "test"
"""
    run = _run(base, tmp_path, drop, name="cell")
    rec = record(run)
    tbl = rec["table_comparison"]
    assert tbl["titres_changed"] >= 1
    assert tbl["cells_compared"] > tbl["titres_changed"]  # the denominator is printed too
    page = html_page(run, rec)
    assert "<th>Antigen</th><th>Serum</th>" in page
    assert tbl["titres"]["names"][0]["antigen"] in page


# ----------------------------------------------------------------------
# the figure


def test_every_panel_is_well_formed_svg_in_one_shared_frame(base, tmp_path):
    run = _run(base, tmp_path, LOWER, name="lower")
    paired = paired_layouts(run.base, run.variant, run.base_map, run.variant_map)
    svg, drawn = figure(paired)
    blocks = re.findall(r"<svg\b.*?</svg>", svg, re.S)
    assert len(blocks) == 3
    for block in blocks:
        ET.fromstring(block.replace("&gt;", ">"))
    assert drawn["n_drawn"] == len(paired.names)
    assert drawn["frame"]["side"] > 0


def test_the_arrows_panel_draws_the_points_that_moved(base, tmp_path):
    run = _run(base, tmp_path, LOWER, name="lower")
    paired = paired_layouts(run.base, run.variant, run.base_map, run.variant_map)
    svg, _ = figure(paired)
    arrows = re.findall(r"<svg\b.*?</svg>", svg, re.S)[2]
    note = re.search(r">(\d+) arrows", arrows)
    assert note is not None, "the arrows panel states how many arrows it drew"
    drawn = int(note.group(1))
    assert drawn == run.map_comparison["moved_gt_0.3"]
    assert drawn > 0, "a variant that moved the map must draw arrows"


def test_points_with_no_position_are_counted_on_the_panel_not_dropped_silently(base, tmp_path):
    run = _run(base, tmp_path)
    paired = paired_layouts(run.base, run.variant, run.base_map, run.variant_map)
    paired.variant[0] = np.nan
    paired.base[0] = np.nan
    svg, _ = figure(paired)
    assert "disconnected, no position" in svg
    assert f"{len(paired.names) - 1} of {len(paired.names)} points drawn" in svg


def test_the_frame_is_square_so_no_distance_is_distorted(base, tmp_path):
    points = np.array([[0.0, 0.0], [10.0, 1.0], [np.nan, np.nan]])
    x0, y0, side = frame(points)
    assert side > 10  # the wider axis, plus the margin
    assert x0 + side / 2 == pytest.approx(5.0)
    assert y0 + side / 2 == pytest.approx(0.5)


def test_a_figure_with_no_finite_point_is_refused(base, tmp_path):
    with pytest.raises(ValueError, match="no finite coordinates"):
        frame(np.full((3, 2), np.nan))


def _with(run, **changes):
    """A run with its map comparison altered, for the cases a real variant cannot produce."""
    import dataclasses

    return dataclasses.replace(run, map_comparison={**run.map_comparison, **changes})


def test_a_variant_that_replaces_a_list_the_base_had_says_so_on_the_page(base, tmp_path):
    """A list in a variant replaces the base's rather than adding to it, so a variant stating
    one rule drops every rule the base had. 06-v5 predicted the wrong answer on real data for
    exactly this reason on 9 Dec 2026; the page now says it before any number."""
    base.write_text(
        BASE + '[[adjust_column_bases]]\nrule = "remove_forced"\n'
        'reason = "the base config already adjusts"\ndecided = "test"\n'
    )
    run = _run(base, tmp_path, LOWER, name="replaces")
    rec = record(run)
    assert rec["replaced_lists"] == {"adjust_column_bases": {"base": 1, "variant": 1}}
    page = html_page(run, rec)
    assert "replaced lists the base config had" in page
    assert "the base's are gone" in page


def test_a_variant_that_replaces_nothing_says_nothing(base, tmp_path):
    """The warning must not appear where it does not apply, or it stops being read."""
    run = _run(base, tmp_path, LOWER, name="adds")
    assert record(run)["replaced_lists"] == {}
    assert "replaced lists the base config had" not in html_page(run, record(run))


def test_the_limitations_are_on_every_page(base, tmp_path):
    """A caveat is a claim: these hold whether or not this run tripped over them."""
    page = html_page(*_pair(_run(base, tmp_path)))
    assert "What this page cannot tell you" in page
    assert "replaces the base's, it does not add to it" in page
    assert "answers &ldquo;what does this change do to this map?&rdquo;" in page
    assert "is a finding" in page  # the floor, stated as a limit


def test_a_window_in_the_variant_does_not_claim_a_higher_floor(base, tmp_path):
    """The higher-floor warning belongs to `--window`, which narrows BOTH arms. A window stated
    in the variant leaves the control on the full merge, so its floor is the ordinary one and
    the warning would be false. (The `--window` case is tested in test_main.)"""
    windowed = _run(base, tmp_path, '[tables]\ndate_from = "2021-03-01"\n', name="win")
    assert "its floor is much higher" not in html_page(*_pair(windowed))


def _pair(run):
    return run, record(run)


def test_the_page_never_names_a_real_virus_in_a_test(base, tmp_path):
    """The page names real strains on real data — that is the point of it — so an explore
    directory is gitignored notes/ and never a fixture. Here every name is invented, and this
    test exists so that a future fixture built from real data fails loudly."""
    page = html_page(*_pair(_run(base, tmp_path, name="names")))
    assert "TEST-" in page  # the synthetic names
    for marker in ("A(H1N1)", "A(H3N2)", "B/", "EPI_ISL"):
        assert marker not in page


def test_the_arrows_are_the_distances_the_page_reports(base, tmp_path):
    """The figure fits the base onto the variant; the numbers fit the variant onto the base.
    Both are rigid, so both must give the same RMSD — if they ever did not, the arrows would be
    telling a different story from the table above them."""
    run = _run(base, tmp_path, LOWER, name="agree")
    paired = paired_layouts(run.base, run.variant, run.base_map, run.variant_map)
    _, drawn = figure(paired)
    assert drawn["rmsd_drawn"] == pytest.approx(run.map_comparison["procrustes_rmsd"], rel=1e-9)


def test_a_figure_whose_two_fits_disagree_is_refused(base, tmp_path, monkeypatch):
    """The check must actually refuse, not just be written down. One fit is perturbed so the
    two disagree, and the figure must decline to draw rather than quietly mislead."""
    import af.explore.page as page_module
    from af.chart.procrustes import procrustes as real

    calls = []

    def once(primary, secondary, *args, **kwargs):
        result = real(primary, secondary, *args, **kwargs)
        calls.append(result)
        if len(calls) == 2:  # the inverse fit
            return dataclasses.replace(result, rmsd=result.rmsd + 1.0)
        return result

    monkeypatch.setattr(page_module, "procrustes", once)
    run = _run(base, tmp_path, LOWER, name="disagree")
    paired = paired_layouts(run.base, run.variant, run.base_map, run.variant_map)
    with pytest.raises(ExploreError, match="does not agree with its inverse"):
        figure(paired)


def test_a_base_config_with_its_own_start_date_is_not_called_windowed(base, tmp_path):
    """Every production chain config states a start date for its dataset; that is not a window
    this run applied, and calling it one would put a false limitation on every full run. Caught
    on the real vidrl config, whose date_from is 2019-04-02, after the synthetic fixture (which
    has no date) let it through."""
    base.write_text(BASE.replace("[tables]", '[tables]\ndate_from = "2021-01-01"'))
    run = _run(base, tmp_path, "", name="dated")
    rec = record(run)
    assert rec["window"]["base"]["date_from"] == "2021-01-01"  # the config does state one
    assert rec["windowed_by_this_run"] is False  # but this run narrowed nothing
    assert "its floor is much higher" not in html_page(run, rec)
