"""A rebuilt map against the version it replaces: pairing, fit, cut-offs, the record on disk."""

import json
from pathlib import Path

import numpy as np
import pytest

from af.chain.continuity import Cutoff, Thresholds, continuity, load_thresholds, main, sentences
from af.chart.ace import write_chart
from af.chart.model import Antigen, Chart, Projection, Serum, Titres, empty_table
from af.util.config import ConfigError

THRESHOLDS = Thresholds(
    apart=[Cutoff(0.5, "invented half unit"), Cutoff(1.0, "invented one unit")],
    movers=Cutoff(1.0, "invented: name what moved more than one unit"),
)
TOML = """
[[apart]]
distance = 0.5
reason = "invented half unit"
[[apart]]
distance = 1.0
reason = "invented one unit"
[movers]
distance = 1.0
reason = "invented: name what moved more than one unit"
"""


def _chart(names: list[str], sera: list[str], layout, stress: float) -> Chart:
    antigens = [Antigen(f"A(H3N2)/EXAMPLETOWN/{n}/2021", passage="MDCK1") for n in names]
    sr = [Serum(f"A(H3N2)/EXAMPLETOWN/{n}/2021", serum_id=f"LABX F{n}/21") for n in sera]
    return Chart(
        info={"D": "20210115"},
        antigens=antigens,
        sera=sr,
        titres=Titres(empty_table(len(antigens), len(sr)), []),
        projections=[Projection(np.asarray(layout, dtype=float), stress=stress)],
    )


def _rotated(layout: np.ndarray, degrees: float, shift: tuple[float, float]) -> np.ndarray:
    t = np.radians(degrees)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return layout @ rot + np.asarray(shift)


BASE = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0], [5.0, 5.0], [-2.0, 1.0], [1.0, -3.0]])


def test_a_rotated_translated_copy_has_not_moved():
    new = _chart(["1", "2", "3", "4", "5"], ["1"], BASE, 100.0)
    prev = _chart(["1", "2", "3", "4", "5"], ["1"], _rotated(BASE, 37, (10, -4)), 90.0)
    c = continuity(new, prev, THRESHOLDS)
    assert c["procrustes"]["rmsd"] == pytest.approx(0, abs=1e-9)
    assert c["procrustes"]["compared"] == 6
    assert [a["count"] for a in c["procrustes"]["apart"]] == [0, 0]
    assert c["movers"] == []
    assert c["stress"] == pytest.approx(
        {"new": 100.0, "previous": 90.0, "difference": 10.0, "relative": 10 / 90}
    )


def test_points_pair_by_designation_not_index():
    # previous: same points in another order, one point (7) the rebuild dropped, and point 3
    # moved by 2 units; new adds point 6 and repeats point 5 (ambiguous: paired with nothing)
    order = [4, 0, 2, 1, 3]  # antigens 5, 1, 3, 2, 4 of BASE
    prev_layout = np.vstack([BASE[order], [[9.0, 9.0]], BASE[5:]])
    prev_layout[2] += [2.0, 0.0]  # antigen 3
    prev = _chart(["5", "1", "3", "2", "4", "7"], ["1"], prev_layout, 50.0)
    new_layout = np.vstack([BASE[:5], [[7.0, 7.0], [-2.0, 1.0]], BASE[5:]])
    new = _chart(["1", "2", "3", "4", "5", "6", "5"], ["1"], new_layout, 50.0)
    c = continuity(new, prev, THRESHOLDS)
    p = c["points"]
    assert (p["new"], p["previous"], p["paired"]) == (8, 7, 5)
    assert p["added"]["listed"]["antigens"] == ["A(H3N2)/EXAMPLETOWN/6/2021 MDCK1"]
    assert p["removed"]["listed"]["antigens"] == ["A(H3N2)/EXAMPLETOWN/7/2021 MDCK1"]
    assert p["ambiguous"]["count"] == 1
    # the fit is over 5 points with one of them off by 2: only antigen 3 moves past 1
    assert [m["point"] for m in c["movers"]] == ["A(H3N2)/EXAMPLETOWN/3/2021 MDCK1"]
    assert c["movers"][0]["distance"] > 1.0
    assert c["procrustes"]["apart"][1]["count"] == 1


def test_disconnected_points_are_counted_not_fitted():
    layout = BASE.copy()
    layout[1] = np.nan
    new = _chart(["1", "2", "3", "4", "5"], ["1"], layout, 1.0)
    prev = _chart(["1", "2", "3", "4", "5"], ["1"], BASE, 1.0)
    c = continuity(new, prev, THRESHOLDS)
    assert (c["procrustes"]["compared"], c["procrustes"]["disconnected"]) == (5, 1)


def test_thresholds_are_data_with_reasons(tmp_path):
    path = tmp_path / "t.toml"
    path.write_text(TOML)
    assert load_thresholds(path) == THRESHOLDS
    path.write_text(
        TOML.replace('"invented one unit"', '" "').replace("distance = 0.5", "distance = 0")
    )
    with pytest.raises(ConfigError) as e:
        load_thresholds(path)
    assert any("apart[0]: distance" in p for p in e.value.problems)
    assert any("apart[1]: reason is empty" in p for p in e.value.problems)


def _version(
    root: Path,
    version: str,
    parent: str | None,
    chart: Chart,
    params: dict,
    extra_inputs: tuple | list = (),
) -> None:
    v = root / "versions" / version
    (v / "steps" / "0000").mkdir(parents=True)
    write_chart(chart, v / "steps" / "0000" / "chosen.ace")
    (v / "chain.json").write_text(
        json.dumps({"steps": [{"directory": "steps/0000", "chosen_file": "chosen.ace"}]})
    )
    inputs = [{"store": {"dataset": "labx/h3", "kind": "tables", "version": "t1"}}, *extra_inputs]
    (v / "PROVENANCE.json").write_text(json.dumps({"inputs": inputs, "parameters": params}))
    with (root / "HISTORY.jsonl").open("a") as f:
        f.write(json.dumps({"event": "published", "version": version, "parent": parent}) + "\n")


@pytest.fixture
def store(tmp_path):
    root = tmp_path / "chains" / "labx" / "h3" / "merged"
    prev = _chart(["1", "2", "3", "4", "5"], ["1"], _rotated(BASE, 90, (1, 1)), 20.0)
    new = _chart(["1", "2", "3", "4", "5"], ["1"], BASE, 19.0)
    _version(root, "v1", None, prev, {"seed": 1})
    _version(root, "v2", "v1", new, {"seed": 1})
    _version(root, "v3", "v2", new, {"seed": 2})
    _version(root, "v4", "v2", new, {"seed": 1, "options": {"resolve_best": 3}})
    _version(root, "v5", "v2", new, {"seed": 1, "numerics": "test-fp-1"})
    _version(root, "v6", "v5", new, {"seed": 1, "numerics": "test-fp-2"})
    _version(root, "v7", "v2", new, {"seed": 1, "refine_best": 5})
    _version(root, "v8", "v7", new, {"seed": 1, "refine_best": 7})
    lower = {"seed": 1, "options": {"move_lower": True}, "move_lower_rule": {"name": "rule-1"}}
    _version(root, "v9", "v2", new, lower)
    _version(root, "v10", "v9", new, {**lower, "move_lower_rule": {"name": "rule-2"}})
    seeded = {"dataset": "labx/h3/merged", "version": "v1", "step": "0000"}
    source = {"store": {"dataset": "labx/h3/merged", "kind": "chains", "version": "v1"}}
    params = {"seed": 1, "adopted_from": seeded, "seeded_from": {**seeded, "starts": 50}}
    _version(root, "v11", "v2", new, params, extra_inputs=[source])
    (tmp_path / "t.toml").write_text(TOML)
    return tmp_path


def _run(store: Path, version: str, *extra: str) -> dict:
    args = [store / "chains", "labx/h3/merged", version, store / "t.toml", store / "records"]
    assert main([*(str(a) for a in args), *extra]) == 0
    return json.loads((store / "records/labx/h3/merged" / f"{version}.continuity.json").read_text())


def test_record_names_its_parent_and_whether_stresses_compare(store):
    drift = store / "records/labx/h3/merged/v1.tables-drift.json"
    drift.parent.mkdir(parents=True)
    drift.write_text("{}")
    rec = _run(store, "v2")
    assert rec["previous"]["version"] == "v1"
    assert rec["same_problem"] is True and rec["parameters_differ"] == []
    assert rec["retires"] == "labx/h3/merged/v1.tables-drift.json"
    assert rec["thresholds"]["movers"]["reason"].startswith("invented")
    assert len(rec["map_sha256"]) == 64 and rec["measured_by"]["script"] == "af.chain.continuity"
    text = sentences(rec)
    assert "stress 20.000 -> 19.000 (-5.00%)" in text[1]
    assert text[2].endswith("0 more than 0.5, 0 more than 1.")  # movers cut-off not repeated
    assert "retires" in text[-1]

    rec3 = _run(store, "v3")
    assert rec3["same_problem"] is False and rec3["parameters_differ"] == ["seed"]
    assert rec3["retires"] is None
    assert "NOT comparable: parameters seed differ" in sentences(rec3)[1]


def test_no_parent_and_no_overwrite(store):
    with pytest.raises(ValueError, match="no previous version"):
        _run(store, "v1")
    _run(store, "v2")
    with pytest.raises(FileExistsError):
        _run(store, "v2")


def test_a_filled_passage_or_serum_id_is_the_same_point():
    prev = _chart(["1", "2", "3", "4", "5"], ["1"], BASE, 1.0)
    prev.antigens[0].passage = ""  # the rebuild's merge took a partner's passage (R2)
    prev.sera[0].serum_id = ""  # the lab's blank serum id, filled in a later tables version
    prev.antigens[1].passage = ""  # two candidates in the new map: stays removed + added
    new = _chart(
        ["1", "2", "3", "4", "5", "2"], ["1"], np.vstack([BASE[:5], [[8, 8]], BASE[5:]]), 1.0
    )
    new.antigens[5].passage = "SIAT1"
    c = continuity(new, prev, THRESHOLDS)
    p = c["points"]
    assert p["filled"]["count"] == 2
    rec = {"previous": {"version": "v0"}, "points": p, "same_problem": True, "retires": None,
           "thresholds": {"movers": {"distance": 2.0}}, **c}  # fmt: skip
    text = sentences(rec)
    assert "2 the same point" in text[0] and "designation" not in text[0]
    assert text[2].endswith("0 more than 1; 0 more than 2.")
    assert p["filled"]["listed"] == [
        "A(H3N2)/EXAMPLETOWN/1/2021 -> A(H3N2)/EXAMPLETOWN/1/2021 MDCK1",
        "A(H3N2)/EXAMPLETOWN/1/2021 -> A(H3N2)/EXAMPLETOWN/1/2021 LABX F1/21",
    ]
    assert (p["paired"], p["added"]["antigens"], p["removed"]["antigens"]) == (3, 2, 1)
    assert c["procrustes"]["compared"] == 5 and c["procrustes"]["rmsd"] == pytest.approx(0)


def test_two_different_passages_are_not_a_fill():
    prev = _chart(["1", "2", "3", "4", "5"], ["1"], BASE, 1.0)
    prev.antigens[0].passage = "E5"
    c = continuity(_chart(["1", "2", "3", "4", "5"], ["1"], BASE, 1.0), prev, THRESHOLDS)
    assert c["points"]["filled"]["count"] == 0
    assert (c["points"]["added"]["antigens"], c["points"]["removed"]["antigens"]) == (1, 1)


def test_a_note_says_why_the_record_exists_and_is_read_first(store):
    plain = _run(store, "v2")
    assert plain["context"] is None
    note = "A one-off rebuild on the same tables, not a monthly record."
    rec = _run(store, "v3", "--note", note)
    assert rec["context"] == note
    assert sentences(rec)[0] == note
    assert sentences(rec)[1:] == sentences({**rec, "context": None})
    old = {k: v for k, v in plain.items() if k != "context"}  # a record from before --note
    assert sentences(old) == sentences(plain)


def test_an_empty_note_is_refused(store):
    with pytest.raises(ValueError, match="--note is empty"):
        _run(store, "v2", "--note", "  ")


def test_resolve_best_is_a_search_setting_not_a_new_problem(store):
    rec = _run(store, "v4")  # v2 has no options: resolve_best absent = 1
    assert rec["same_problem"] is True and rec["parameters_differ"] == []
    assert rec["search_differ"] == {"options.resolve_best": [1, 3]}
    assert "Only the search differs (options.resolve_best 1 -> 3)" in sentences(rec)[1]
    assert _run(store, "v2")["search_differ"] == {}


def test_move_lower_and_its_rule_are_search_settings_not_a_new_problem(store):
    rec = _run(store, "v9")  # v2 has no options: move_lower absent = off
    assert rec["same_problem"] is True and rec["parameters_differ"] == []
    assert rec["search_differ"] == {
        "options.move_lower": [False, True],
        "move_lower_rule": [None, {"name": "rule-1"}],
    }
    assert "move_lower_rule none -> rule-1" in sentences(rec)[1]
    rec = _run(store, "v10")
    assert rec["same_problem"] is True
    assert rec["search_differ"] == {"move_lower_rule": [{"name": "rule-1"}, {"name": "rule-2"}]}


def test_another_arithmetic_is_the_same_problem_and_is_said(store):
    rec = _run(store, "v5")  # v2 was made before the arithmetic had a name
    assert rec["same_problem"] is True and rec["parameters_differ"] == []
    assert rec["numerics_differ"] == [None, "test-fp-1"]
    assert "arithmetic differs (not named -> test-fp-1)" in sentences(rec)[1]
    rec = _run(store, "v6")
    assert rec["same_problem"] is True and rec["numerics_differ"] == ["test-fp-1", "test-fp-2"]
    plain = _run(store, "v2")
    assert plain["numerics_differ"] is None and "arithmetic" not in sentences(plain)[1]


def test_the_refine_count_is_a_search_setting_and_was_five_before_it_was_recorded(store):
    rec = _run(store, "v7")  # v2 does not record it: it used 5
    assert rec["same_problem"] is True and rec["parameters_differ"] == []
    assert rec["search_differ"] == {}
    rec = _run(store, "v8")
    assert rec["same_problem"] is True and rec["search_differ"] == {"refine_best": [5, 7]}
    assert "Only the search differs (refine_best 5 -> 7)" in sentences(rec)[1]


def test_a_seeded_map_cites_its_source_but_fits_the_same_problem(store):
    """af.chain.adopt --seeded-from: the source chain is a provenance input beside the tables;
    it is where the search started, not other tables, so the stresses still compare (Q309)."""
    rec = _run(store, "v11")
    assert rec["same_problem"] is True and rec["parameters_differ"] == []
    assert set(rec["search_differ"]) == {"adopted_from", "seeded_from"}
    assert "NOT comparable" not in sentences(rec)[1]
    assert "seeded_from none -> labx/h3/merged@v1" in sentences(rec)[1]


def test_each_version_is_compared_as_drawn_not_by_its_lowest_basin():
    """#0 is the map each version draws (af.chain.seed.DRAWN); a lower basin after it, as an adopt
    leaves, must not stand in for it."""
    new = _chart(["1", "2", "3", "4", "5"], ["1"], BASE, 100.0)
    lower = Projection(np.asarray(_rotated(BASE, 90, (0, 0)) * 2.0, dtype=float), stress=50.0)
    new.projections.append(lower)  # #0 still the drawn BASE map, a lower basin after it
    prev = _chart(["1", "2", "3", "4", "5"], ["1"], _rotated(BASE, 37, (10, -4)), 90.0)
    c = continuity(new, prev, THRESHOLDS)
    assert c["procrustes"]["rmsd"] == pytest.approx(0, abs=1e-9)  # best() would see a scaled map
    assert c["stress"]["new"] == 100.0  # #0's, not the lower basin's 50
