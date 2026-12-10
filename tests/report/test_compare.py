"""Comparison metrics on synthetic maps and trees (invented names only)."""

from __future__ import annotations

import datetime as dt
import json
import math
import random
from pathlib import Path
from typing import Any

import pytest

from af.report.compare import geo, maps, trees
from af.report.compare.reference_ae import (
    absolute_viewport,
    colour_labels,
    style_chain,
    transform,
    window_rules,
)
from af.report.compare.run import (
    Expected,
    Limits,
    MapLimits,
    apply_expected,
    compare_report,
    load_limits,
    map_checks,
    slot_status,
)
from af.util.config import ConfigError, load_config, parse_config


def _rotate(points: list[tuple[float, float]], degrees: float) -> list[tuple[float, float]]:
    t = math.radians(degrees)
    c, s = math.cos(t), math.sin(t)
    return [(x * c - y * s, x * s + y * c) for x, y in points]


def _cloud(n: int, seed: int, spread: float = 3.0) -> list[tuple[float, float]]:
    rng = random.Random(seed)
    return [(rng.gauss(0, spread), rng.gauss(0, spread)) for _ in range(n)]


def _map(
    points: list[tuple[float, float]],
    clades: list[str],
    stress: float | None = None,
    projection: int | None = None,
) -> dict[str, Any]:
    antigens = [
        {"id": f"TEST/{i}/2025", "name": f"TEST/{i}/2025", "passage_class": "cell",
         "xy": list(p), "shown": True, "in_viewport": True, "clade": c, "colour": "#000000",
         "greyed": False}
        for i, (p, c) in enumerate(zip(points, clades, strict=True))
    ]  # fmt: skip
    doc: dict[str, Any] = {"title": "synthetic", "map": {"antigens": antigens, "sera": []}}
    if stress is not None or projection is not None:
        doc["provenance"] = {"stress": stress, "projection": projection}
    return doc


def test_procrustes_ignores_rotation_and_translation_and_reports_the_angle() -> None:
    a = _cloud(50, 0)
    b = [(x + 5, y - 2) for x, y in _rotate(a, 30)]
    fit = maps.procrustes(a, b)
    assert fit.rmsd < 1e-9
    assert abs(fit.rotation_deg + 30) < 1e-6 and not fit.reflected


def test_procrustes_detects_reflection() -> None:
    a = _cloud(40, 1)
    fit = maps.procrustes(a, [(x, -y) for x, y in _rotate(a, 70)])
    assert fit.reflected and fit.rmsd < 1e-9


def test_procrustes_does_not_scale() -> None:
    a = _cloud(30, 2)
    assert maps.procrustes(a, [(2 * x, 2 * y) for x, y in a]).rmsd > 1.0


def test_adjusted_rand_ignores_label_names() -> None:
    x = ["a", "a", "b", "b", "c", "c"]
    assert maps.adjusted_rand(x, ["p", "p", "q", "q", "r", "r"]) == 1.0
    assert maps.adjusted_rand(x, ["p", "q", "p", "q", "p", "q"]) < 0.1


def test_a_shared_fill_labelled_a_or_b_matches_the_row_af_painted() -> None:
    # Two legend rows share one fill: the reference reader labels those points "A | B"; af labels
    # each by the row it painted. Same page, so full agreement. A third label still disagrees.
    pts = _cloud(12, 5)
    ref = _map(pts, ["A | B"] * 8 + ["C"] * 4)
    same = maps.compare(ref, _map(pts, ["A"] * 4 + ["B"] * 4 + ["C"] * 4))["antigens"]["clade"]
    assert same["adjusted_rand"] == 1.0 and same["label_agreement"] == 1.0
    other = maps.compare(ref, _map(pts, ["A"] * 4 + ["D"] * 4 + ["C"] * 4))["antigens"]["clade"]
    assert other["label_agreement"] == 8 / 12 and other["adjusted_rand"] < 1.0


def test_whole_clade_move_is_caught_by_centroids_not_p95() -> None:
    big = [(x * 0.3, y * 0.3) for x, y in _cloud(190, 3, 1.0)]
    small = [(6 + x * 0.3, y * 0.3) for x, y in _cloud(10, 4, 1.0)]
    clades = ["X"] * 190 + ["Y"] * 10
    moved = big + [(x + 4, y) for x, y in small]  # clade Y, 5% of points, moves 4 units
    res = maps.compare(_map(big + small, clades), _map(moved, clades))
    assert res["procrustes"]["p95"] < 0.5
    assert res["clade_centroids"]["max_abs_diff"] > 3.0


def test_missing_points_are_counted() -> None:
    pts = [(float(i), 0.0) for i in range(10)]
    res = maps.compare(_map(pts, ["X"] * 10), _map(pts[:8], ["X"] * 8))
    assert res["antigens"]["only_ref"] == 2 and res["antigens"]["common"] == 8


def test_duplicate_keys_are_dropped_and_counted() -> None:
    pts = [(float(i), 0.0) for i in range(6)]
    ref = _map(pts, ["X"] * 6)
    ref["map"]["antigens"][1]["name"] = ref["map"]["antigens"][0]["name"]
    res = maps.compare(ref, _map(pts, ["X"] * 6), how="name")
    assert res["antigens"]["ambiguous_dropped"]["ref"] == 2


def _random_tree(names: list[str], seed: int) -> trees.Tree:
    rng = random.Random(seed)
    nodes: list[Any] = [("leaf", n) for n in names]
    while len(nodes) > 1:
        i, j = sorted(rng.sample(range(len(nodes)), 2))
        b, a = nodes.pop(j), nodes.pop(i)
        nodes.append(("inner", [a, b]))
    tree = trees.Tree()
    stack = [(nodes[0], -1)]
    while stack:
        (kind, value), parent = stack.pop()
        me = tree.add(parent)
        if kind == "leaf":
            tree.leaf_name[me] = value
            tree.leaf_clades[me] = ["C" + value[-1]]
        else:
            stack.extend((child, me) for child in value)
    return tree


def test_rf_is_zero_for_the_same_tree_and_high_for_a_random_one() -> None:
    names = [f"TEST/{i}/2025" for i in range(200)]
    t1 = _random_tree(names, 1)
    same = trees.compare(t1, _random_tree(names, 1))
    assert same["splits_by_size"][">=2"]["rf"] == 0 and same["tip_sets_identical"]
    assert trees.compare(t1, _random_tree(names, 2))["rf_normalised"] > 0.9


def test_leaves_match_through_the_ae_hash_suffix() -> None:
    names = [f"TEST/{i}/2025" for i in range(50)]
    res = trees.compare(
        _random_tree(names, 3), _random_tree([n + "_OR_0A1B2C3D" for n in names], 3)
    )
    assert res["common_leaves"] == 50 and res["rf_normalised"] == 0


def test_tree_rejects_child_before_parent() -> None:
    with pytest.raises(ValueError):
        trees.Tree().add(5)


def test_reference_transform_and_viewport_follow_ae() -> None:
    # t = [a, b, c, d]: x' = a*x + c*y, y' = b*x + d*y (90 degrees here).
    assert transform([[1.0, 0.0], [0.0, 2.0]], [0.0, 1.0, -1.0, 0.0]) == [[0.0, 1.0], [-2.0, 0.0]]
    assert transform([[float("nan"), 0.0]], None) == [None]
    # Hull x 0..4, y 0..2: rounded size 5 x 3, centre (2, 1). Stored V is in the recentred frame.
    xy: list[list[float] | None] = [[0.0, 0.0], [4.0, 2.0]]
    assert absolute_viewport(xy, [1.0, 1.0, 3.0, 2.0]) == [0.5, 0.5, 3.0, 2.0]
    assert absolute_viewport(xy, None) == [-0.5, -0.5, 5, 3]


def test_reference_style_chain_and_colour_collisions_are_visible() -> None:
    styles = {
        "main": {"A": [{"R": "-base"}, {"F": "#111111", "L": {"t": "Clade Q"}}]},
        "-base": {"A": [{"F": "#111111", "L": {"t": "Clade P"}}, {"R": "-missing"}]},
    }
    assert len(style_chain(styles, "main")) == 2
    assert colour_labels(styles, "main") == {"#111111": "Clade P | Clade Q"}


def _checks(res: dict[str, Any]) -> list[dict[str, Any]]:
    return map_checks(res, MapLimits(rotation_deg_max=1.0))


def test_expected_difference_is_reported_and_a_stale_one_fails() -> None:
    a = _cloud(30, 5)
    turned = maps.compare(_map(a, ["X"] * 30), _map(_rotate(a, 8), ["X"] * 30))
    same = maps.compare(_map(a, ["X"] * 30), _map(a, ["X"] * 30))
    reason = [
        Expected(
            "map/test/all",
            "rotation deg",
            "deliberate hand rotation",
            "a reviewer",
            dt.date(2026, 9, 25),
        )
    ]
    checks = _checks(turned)
    assert slot_status(checks) == "FAIL"
    apply_expected("map/test/all", checks, reason)
    assert slot_status(checks) == "ok (expected differences)"
    checks = _checks(same)
    apply_expected("map/test/all", checks, reason)
    assert slot_status(checks) == "FAIL"  # the reason no longer applies: stale
    stale = next(c for c in checks if c["check"] == "rotation deg")
    assert "STALE" in stale["expected"] and "a reviewer, 2026-09-25" in stale["expected"]


def _geo(counts: dict[str, dict[str, int]]) -> dict[str, Any]:
    return {
        "periods": [
            {
                "period": month,
                "locations": [
                    {"name": loc, "points": [{"color": "#AA0000", "count": n}]}
                    for loc, n in locs.items()
                ],
            }
            for month, locs in counts.items()
        ]
    }


def test_geo_counts_dot_differences_per_month() -> None:
    ref = _geo({"2026-01": {"PLACE A": 3, "PLACE B": 1}, "2026-02": {"PLACE A": 2}})
    new = _geo({"2026-01": {"PLACE A": 3, "PLACE C": 1}, "2026-03": {"PLACE A": 1}})
    res = geo.compare(ref, new)
    assert res["months_compared"] == ["2026-01"]
    assert res["months_only_ref"] == ["2026-02"] and res["months_only_new"] == ["2026-03"]
    jan = res["per_month"]["2026-01"]["location"]
    assert jan["abs_diff"] == 2 and jan["frac_diff"] == 2 / 8
    assert res["per_month"]["2026-01"]["clade"]["frac_diff"] == 0


def test_geo_clades_are_tallied_by_colour_when_one_side_names_none() -> None:
    def doc(points: list[dict[str, Any]]) -> dict[str, Any]:
        return {"periods": [{"period": "2026-01", "locations": [{"name": "P", "points": points}]}]}

    # as shipped: colours only; af: the same dots with their clade names and drawn colours
    ref = doc([{"color": "#AA0000", "count": 3}, {"color": "transparent", "count": 1}])
    named = doc([{"color": "#aa0000", "count": 3, "clade": "Test 1"},
                 {"color": "transparent", "count": 1, "clade": None}])  # fmt: skip
    res = geo.compare(ref, named)
    assert res["clade_key"] == "colour"
    assert res["per_month"]["2026-01"]["clade"]["frac_diff"] == 0
    # both name clades: tallied by name, so a renamed clade in the same colour is a change
    renamed = doc([{"color": "#aa0000", "count": 3, "clade": "Test 2"},
                   {"color": "transparent", "count": 1}])  # fmt: skip
    res = geo.compare(named, renamed)
    assert res["clade_key"] == "name"
    assert res["per_month"]["2026-01"]["clade"]["abs_diff"] == 6


def test_expectation_without_approver_is_rejected(tmp_path: Path) -> None:
    limits = tmp_path / "limits.toml"
    limits.write_text(
        '[adoption]\nstatus = "final"\nadopted_by = "a reviewer"\nadopted = 2026-09-25\n'
        '[[expected]]\nslot = "map/test/all"\ncheck = "rotation deg"\nreason = "hand rotation"\n'
    )
    with pytest.raises(ConfigError, match="approved_by"):
        load_config(limits, Limits)


def test_limits_file_must_say_who_adopted_it() -> None:
    with pytest.raises(ConfigError, match="adoption"):
        parse_config({"map": {"p95_displacement_max": 0.5}}, Limits, base_dir=Path())


def test_provisional_limits_must_name_their_review(tmp_path: Path) -> None:
    limits = parse_config(
        {
            "adoption": {
                "status": "provisional",
                "adopted_by": "a reviewer",
                "adopted": dt.date(2026, 9, 25),
            }
        },
        Limits,
        base_dir=tmp_path,
    )
    manifest = {"report": "r", "built": "", "figures": []}
    with pytest.raises(ValueError, match="review"):
        compare_report(manifest, tmp_path, limits, "name")


def test_resolving_a_polytomy_keeps_reference_recovery_at_one() -> None:
    """A new tree that resolves a star the reference left collapsed recovers every ref split."""
    star = trees.Tree()
    root = star.add(-1)
    left, right = star.add(root), star.add(root)
    names = [f"TEST/{i}/2025" for i in range(8)]
    for i, name in enumerate(names):
        leaf = star.add(left if i < 4 else right)
        star.leaf_name[leaf] = name
        star.leaf_clades[leaf] = ["C"]
    resolved = _random_tree(names[:4], 7)  # a resolved left half, re-rooted under a new root
    full = trees.Tree()
    top = full.add(-1)
    offset = full.add(top)
    mapped: dict[int, int] = {}
    for node, parent in enumerate(resolved.parent):
        mapped[node] = full.add(offset if parent < 0 else mapped[parent])
    for node, name in resolved.leaf_name.items():
        full.leaf_name[mapped[node]] = name
        full.leaf_clades[mapped[node]] = ["C"]
    right_node = full.add(top)
    for name in names[4:]:
        leaf = full.add(right_node)
        full.leaf_name[leaf] = name
        full.leaf_clades[leaf] = ["C"]
    res = trees.compare(star, full)["splits_by_size"][">=2"]
    assert res["ref_recovered"] == 1.0 and res["rf"] > 0


def test_newick_reader_and_zero_length_collapse(tmp_path: Path) -> None:
    path = tmp_path / "t.nwk"
    path.write_text("((leaf1:1,leaf2:1):0,('leaf 3':1,leaf4:1)0.9:1,leaf5:1);")
    full = trees.read_newick(path)
    assert sorted(full.leaf_name.values()) == ["leaf 3", "leaf1", "leaf2", "leaf4", "leaf5"]
    assert len(full.parent) == 8
    collapsed = trees.read_newick(path, collapse_at_most=0.0)
    assert len(collapsed.parent) == 7  # the zero-length (1,2) node is gone
    res = trees.compare(full, collapsed)["splits_by_size"][">=2"]
    assert res["ref"] == 2 and res["new"] == 1 and res["shared"] == 1


def test_newick_rejects_unbalanced(tmp_path: Path) -> None:
    path = tmp_path / "bad.nwk"
    path.write_text("((A:1,B:1);")
    with pytest.raises(ValueError, match="unbalanced"):
        trees.read_newick(path)


def test_reference_greying_comes_from_the_window_rule_not_the_colour() -> None:
    styles = {
        "clades-12m": {"A": [{"R": "-clades"}, {"R": "-o12m-grey"}]},
        "clades": {"A": [{"R": "-clades"}]},
        "-clades": {"A": [{"T": {"C": "X"}, "F": "#111111", "L": {"t": "X"}}]},
        "-o12m-grey": {"A": [{"T": {"o12m": True}, "F": "grey"}]},
    }
    assert window_rules(styles, "clades-12m") == {"o12m": "grey"}
    assert window_rules(styles, "clades") == {}


def test_i7_rejects_a_drawn_point_without_colour() -> None:
    from af.report.i7 import I7Error, validate

    point = {"id": "p", "name": "point one", "passage_class": "cell", "xy": [0.0, 0.0],
             "shown": True, "in_viewport": True, "clade": None, "colour": None}  # fmt: skip
    doc = {
        "i7_version": 1, "kind": "map", "title": "t", "placeholder": False,
        "figure": {"pdf": "figure.pdf", "sha256": "0", "pages": 1}, "provenance": {},
        "map": {"chart": "c", "window": {"name": "all"}, "viewport": [0, 0, 1, 1],
                "clade_scheme": "s", "antigens": [point], "sera": [], "legend": []},
    }  # fmt: skip
    with pytest.raises(I7Error, match="drawn but colour is None"):
        validate(doc)


def test_the_passage_string_is_optional_so_the_frozen_references_stay_valid() -> None:
    """Both writers emit "passage" -- af.map.i7 always has, reference_ae since 30 Nov 2026 -- but
    it must NOT be required: the four frozen reference snapshots were extracted before it and are
    hash-pinned, so requiring it would invalidate every one of them to make a point. A document
    with it and a document without it both validate."""
    from af.report.i7 import OPTIONAL_POINT, REQUIRED_POINT, validate

    assert "passage" in OPTIONAL_POINT and "passage" not in REQUIRED_POINT

    def doc_with(**extra: Any) -> dict[str, Any]:
        point = {"id": "p", "name": "point one", "passage_class": "cell", "xy": [0.0, 0.0],
                 "shown": True, "in_viewport": True, "clade": None, "colour": "green",
                 **extra}  # fmt: skip
        return {
            "i7_version": 1, "kind": "map", "title": "t", "placeholder": False,
            "figure": {"pdf": "figure.pdf", "sha256": "0", "pages": 1}, "provenance": {},
            "map": {"chart": "c", "window": {"name": "all"}, "viewport": [0, 0, 1, 1],
                    "clade_scheme": "s", "antigens": [point], "sera": [], "legend": []},
        }  # fmt: skip

    validate(doc_with())  # a reference frozen before the field existed
    validate(doc_with(passage="SIAT4 (2021-11-20)"))  # and one written since

    # and the point of the field: it separates preparations that every other I7 key shares. The
    # name here is deliberately not strain-shaped; the real case is one isolate drawn three times,
    # as three cell passages taken on different days.
    group = [
        {"name": "point one", "passage_class": "cell", "date": "2019-12-24",
         "passage": f"SIAT4 (202{i}-01-01)"}
        for i in range(3)
    ]  # fmt: skip
    assert len({(p["name"], p["passage_class"], p["date"]) for p in group}) == 1
    assert len({p["passage"] for p in group}) == 3


def test_amendments_are_printed_with_the_status(tmp_path: Path) -> None:
    from af.report.compare.run import markdown

    limits = parse_config(
        {"adoption": {"status": "provisional", "adopted_by": "a reviewer",
                      "adopted": dt.date(2026, 9, 25), "review": "later",
                      "amendments": [{"date": dt.date(2026, 9, 26), "by": "a reviewer",
                                      "change": "tree limit withdrawn"}]}},
        Limits, base_dir=tmp_path,
    )  # fmt: skip
    text = markdown({"report": "r", "built": "b"}, [], "l.toml", "name", limits.adoption)
    assert "amended 2026-09-26 by a reviewer: tree limit withdrawn" in text


def test_excused_points_are_removed_and_a_stale_list_fails(tmp_path: Path) -> None:
    from af.report.compare.run import Excused, excuse_points

    pts = [(float(i), float(i % 3)) for i in range(12)]
    ref = _map(pts[:10], ["X"] * 10)
    new = _map(pts, ["X"] * 12)  # new shows two extra points
    keys = {maps.point_key(p, "name") for p in new["map"]["antigens"][10:]}
    keys_file = tmp_path / "keys.txt"
    keys_file.write_text("# dropped hide rule\n" + "\n".join(sorted(keys)) + "\n")
    entry = Excused(["map/x/all"], keys_file, "rule dropped", "a reviewer", dt.date(2026, 9, 25))
    notes = excuse_points("map/x/all", ref, new, [(entry, keys)], "name")
    assert notes[0]["stale"] == 0
    assert maps.compare(ref, new)["antigens"]["jaccard"] == 1.0
    again = _map(pts, ["X"] * 12)  # both sides now show them: the excuse no longer applies
    notes = excuse_points("map/x/all", _map(pts, ["X"] * 12), again, [(entry, keys)], "name")
    assert notes[0]["stale"] == 2 and "STALE" in notes[0]["note"]


def test_one_sided_points_are_listed_even_when_the_slot_passes(tmp_path: Path) -> None:
    from af.report.compare.run import markdown

    pts = [(float(i), float(i % 3)) for i in range(200)]
    res = maps.compare(_map(pts[:199], ["X"] * 199), _map(pts, ["X"] * 200))
    checks = map_checks(res, MapLimits(antigens_jaccard_min=0.99))
    row = {"slot": "map/x/all", "status": slot_status(checks), "checks": checks, "detail": res}
    limits = parse_config(
        {"adoption": {"status": "final", "adopted_by": "a reviewer",
                      "adopted": dt.date(2026, 9, 25)}},
        Limits, base_dir=tmp_path,
    )  # fmt: skip
    text = markdown({"report": "r", "built": "b"}, [row], "l.toml", "name", limits.adoption)
    assert row["status"] == "ok"  # Jaccard 0.995 passes the limit ...
    assert "antigens only in new (1)" in text  # ... but the point is still listed


def test_a_point_outside_one_frame_is_a_frame_difference_not_a_missing_virus() -> None:
    pts = [(float(i), float(i % 3)) for i in range(10)]
    ref, new = _map(pts, ["X"] * 10), _map(pts, ["X"] * 10)
    ref["map"]["antigens"][4]["in_viewport"] = False  # the reference frame cuts it off
    res = maps.compare(ref, new)["antigens"]
    assert res["jaccard"] == 1.0 and res["only_new"] == 0
    assert res["in_frame_only_new_keys"] == [maps.point_key(new["map"]["antigens"][4], "name")]


def test_map_flags_are_printed(tmp_path: Path) -> None:
    from af.report.compare.run import markdown

    pts = [(float(i), float(i % 3)) for i in range(10)]
    res = maps.compare(_map(pts, ["X"] * 10), _map(pts, ["X"] * 10))
    checks = map_checks(res, MapLimits())
    row = {"slot": "map/x/all", "status": "ok", "checks": checks, "detail": res,
           "flags": ["move refused: guard 4.5 u > cap 4.0 u"]}  # fmt: skip
    limits = parse_config(
        {"adoption": {"status": "final", "adopted_by": "a reviewer",
                      "adopted": dt.date(2026, 9, 25)}},
        Limits, base_dir=tmp_path,
    )  # fmt: skip
    text = markdown({"report": "r", "built": "b"}, [row], "l.toml", "name", limits.adoption)
    assert "- map/x/all: move refused: guard 4.5 u > cap 4.0 u" in text


def test_orientation_is_of_the_bulk_not_pulled_by_moved_points() -> None:
    a = _cloud(200, 11)
    b = list(a)
    for i in range(20):  # 10% of points move 6 units: a real change in the map
        b[i] = (b[i][0] + 6.0, b[i][1] + 2.0)
    res = maps.compare(_map(a, ["X"] * 200), _map(b, ["X"] * 200))["procrustes"]
    assert abs(res["rotation_deg"]) < 1e-6  # the bulk is not turned at all
    assert abs(res["rotation_deg_all_points"]) > abs(res["rotation_deg"])


def test_loose_matching_ignores_spelling_but_keeps_distinct_points_apart() -> None:
    ref = _map([(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)], ["X"] * 3)
    new = _map([(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)], ["X"] * 3)
    ref["map"]["antigens"][0]["name"] = "PORT-TOWN ONE"
    new["map"]["antigens"][0]["name"] = "PORT TOWN ONE"
    assert maps.compare(ref, new, "name")["antigens"]["jaccard"] < 1.0
    assert maps.compare(ref, new, "loose")["antigens"]["jaccard"] == 1.0
    assert maps.normalise_key("PORT TOWN ONE|cell", "loose") == maps.point_key(
        ref["map"]["antigens"][0], "loose"
    )


def test_reference_point_drawn_needs_the_flag_a_size_and_coordinates() -> None:
    from af.report.compare.reference_ae import drawn

    xy = [1.0, 2.0]
    # Size 0 is not drawn, whatever the flag: the shipped page paints a radius-0 circle.
    assert drawn({"s": 0}, xy) is False
    assert drawn({"s": 0.0, "+": True}, xy) is False
    # A sized point is still drawn: tiny dots, ordinary points, vaccine marks, a serum's 6.
    for size in (0.2, 1, 4.0, 60):
        assert drawn({"s": size}, xy) is True
    assert drawn({}, xy) is True  # no size: ae's default 1
    # The flag and the coordinates still decide on their own.
    assert drawn({"s": 5, "+": False}, xy) is False
    assert drawn({"s": 5}, None) is False


def test_reference_passage_class_uses_the_af_rule() -> None:
    from af.report.compare.reference_ae import passage_class

    # ae's attribute says cell here (last step MDCK); af's rule says egg (an egg step occurred).
    assert passage_class({"P": "E2/E1MDCK2", "T": {"p": "c"}}) == "egg"
    assert passage_class({"P": "SIAT1 (2026-01-02)"}) == "cell"
    assert passage_class({"P": "E3", "R": "NYMC X-1"}) == "reassortant"
    assert passage_class({"P": ""}) is None


def _tree_doc(names: list[str], clades: list[str], sections: list[tuple[str, int, int]],
              series: tuple[str, str] = ("2025-01", "2025-12")) -> dict[str, Any]:  # fmt: skip
    leaves = [{"id": n, "name": n, "date": None, "clade": c, "shown": True, "order": i}
              for i, (n, c) in enumerate(zip(names, clades, strict=True))]  # fmt: skip
    return {"title": "t", "tree": {
        "subtype": "x", "leaves": leaves,
        "sections": [{"clade": c, "prefix": "", "first_leaf": names[a], "last_leaf": names[b],
                      "n_leaves": b - a + 1} for c, a, b in sections],
        "time_series": {"first": series[0], "last": series[1]}}}  # fmt: skip


def test_tree_figures_identical_and_reversed() -> None:
    names = [f"leaf{i}" for i in range(40)]
    clades = ["P"] * 20 + ["Q"] * 20
    ref = _tree_doc(names, clades, [("P", 0, 19), ("Q", 20, 39)])
    same = trees.compare_figures(ref, _tree_doc(names, clades, [("P", 0, 19), ("Q", 20, 39)]))
    assert same["jaccard"] == 1.0 and same["order_spearman"] == 1.0
    assert same["sections"]["min_jaccard"] == 1.0 and same["time_series"]["same"]
    flipped = _tree_doc(names[::-1], clades[::-1], [("Q", 0, 19), ("P", 20, 39)])
    assert trees.compare_figures(ref, flipped)["order_spearman"] == -1.0


def test_tree_section_shift_and_window_change_are_measured() -> None:
    names = [f"leaf{i}" for i in range(40)]
    clades = ["P"] * 20 + ["Q"] * 20
    ref = _tree_doc(names, clades, [("P", 0, 19)])
    moved = _tree_doc(names, clades, [("P", 10, 29)], series=("2025-02", "2026-01"))
    res = trees.compare_figures(ref, moved)
    assert res["sections"]["matched"]["P"]["jaccard"] == 10 / 30
    assert not res["time_series"]["same"]
    checks = {c["check"]: c["ok"] for c in tree_checks_for(res)}
    assert checks["time series same"] is False


def tree_checks_for(res: dict[str, Any]) -> list[dict[str, Any]]:
    from af.report.compare.run import TreeLimits, tree_checks

    return tree_checks(res, TreeLimits())


def test_runner_compares_tree_slots(tmp_path: Path) -> None:
    from af.report.compare.run import compare_report, markdown

    names = [f"leaf{i}" for i in range(12)]
    doc = _tree_doc(names, ["P"] * 12, [("P", 0, 11)])
    (tmp_path / "tree.x.report.i7.json").write_text(json.dumps({**doc, "kind": "tree"}))
    new_path = tmp_path / "new.json"
    new_path.write_text(json.dumps({**doc, "kind": "tree"}))
    record = {
        "report": "r",
        "built": "b",
        "figures": [{"slot": "tree/x/report", "i7": str(new_path)}],
    }
    limits = parse_config({"adoption": {"status": "final", "adopted_by": "a reviewer",
                                        "adopted": dt.date(2026, 9, 25)}},
                          Limits, base_dir=tmp_path)  # fmt: skip
    rows, failed = compare_report(record, tmp_path, limits, "loose")
    assert failed == 0 and rows[0]["status"] == "ok"
    assert "| tree/x/report | ok | 0 / 0 |" in markdown(record, rows, "l", "loose", limits.adoption)


def test_section_bounds_with_an_ae_hash_suffix_resolve() -> None:
    names = [f"leaf{i}" for i in range(20)]
    ref = _tree_doc(names, ["P"] * 20, [("P", 0, 9)])
    ref["tree"]["sections"][0]["first_leaf"] = "leaf0_OR_0A1B2C3D"
    res = trees.compare_figures(ref, _tree_doc(names, ["P"] * 20, [("P", 0, 9)]))
    assert res["sections"]["matched"]["P"]["jaccard"] == 1.0
    assert res["sections"]["unresolved"] == {"ref": [], "new": []}


def test_unresolved_section_is_reported_and_fails() -> None:
    names = [f"leaf{i}" for i in range(20)]
    new = _tree_doc(names, ["P"] * 20, [("P", 0, 9)])
    new["tree"]["sections"][0]["last_leaf"] = "not drawn"
    res = trees.compare_figures(_tree_doc(names, ["P"] * 20, [("P", 0, 9)]), new)
    assert len(res["sections"]["unresolved"]["new"]) == 1
    assert {c["check"]: c["ok"] for c in tree_checks_for(res)}["sections resolved"] is False


def test_reference_time_series_records_the_last_month_drawn() -> None:
    from af.report.compare.reference_ae import _drawn_months

    assert _drawn_months(("2024-10", "2026-10")) == {"first": "2024-10", "last": "2026-09"}
    assert _drawn_months(("2025-02", "2026-01")) == {"first": "2025-02", "last": "2025-12"}


def _geo_i7(month: str, counts: dict[str, int]) -> dict[str, Any]:
    return {
        "kind": "geo",
        "title": "g",
        "geo": {
            "subtype": "x",
            "month": month,
            "locations": [
                {"name": loc, "points": [{"color": "#AA0000", "count": n}]}
                for loc, n in counts.items()
            ],
        },
    }


def test_geo_month_comparison_and_checks() -> None:
    from af.report.compare.run import GeoLimits, geo_checks, geo_month

    ref = _geo_i7("2026-04", {"PLACE A": 3, "PLACE B": 1})
    same = geo_checks(geo_month(ref, _geo_i7("2026-04", {"PLACE A": 3, "PLACE B": 1})),
                      GeoLimits(location_frac_diff_max=0.05))  # fmt: skip
    assert all(c["ok"] in (True, None) for c in same)
    shifted = geo_month(ref, _geo_i7("2026-04", {"PLACE A": 3, "PLACE C": 1}))
    assert shifted["month"]["location"]["frac_diff"] == 2 / 8
    wrong_month = geo_checks(geo_month(ref, _geo_i7("2026-05", {"PLACE A": 3})), GeoLimits())
    assert {c["check"]: c["ok"] for c in wrong_month}["same month"] is False


def test_spelling_key_keeps_non_latin_letters() -> None:
    # Two distinct places known only by their Chinese names must not collapse to one key.
    assert maps.spelling_key("\u6c5f\u82cf\u5e02 ONE") != maps.spelling_key(
        "\u6d59\u6c5f\u7701 ONE"
    )
    assert maps.spelling_key("PORT-TOWN ONE") == maps.spelling_key("PORT TOWN ONE") == "PORTTOWNONE"


def test_identical_layout_marks_displacement_not_tested() -> None:
    a = _cloud(30, 21)
    res = maps.compare(_map(a, ["X"] * 30), _map(_rotate(a, 5), ["X"] * 30))
    assert res["procrustes"]["identical_layout"]
    lim = MapLimits(p95_displacement_max=0.5, rotation_deg_max=1.0)
    checks = {c["check"]: c for c in map_checks(res, lim)}
    assert checks["p95 displacement"]["ok"] is None and checks["p95 displacement"]["not_tested"]
    assert checks["rotation deg"]["ok"] is False  # orientation is still tested
    moved = maps.compare(
        _map(a, ["X"] * 30), _map([(x + (i == 0), y) for i, (x, y) in enumerate(a)], ["X"] * 30)
    )
    assert not moved["procrustes"]["identical_layout"]


def test_section_bounds_use_recorded_positions_or_the_best_span() -> None:
    names = [f"leaf{i}" for i in range(30)]
    ref = _tree_doc(names, ["P"] * 30, [("P", 20, 29)])
    ref["tree"]["leaves"][5]["name"] = "leaf20"  # the first bound's name is drawn twice (5 and 20)
    res = trees.compare_figures(ref, _tree_doc(names, ["P"] * 30, [("P", 20, 29)]))
    assert res["sections"]["matched"]["P"]["jaccard"] > 0.99  # the 10-leaf span, not 5..29
    ref["tree"]["sections"][0].update(first_order=20, last_order=29)
    res = trees.compare_figures(ref, _tree_doc(names, ["P"] * 30, [("P", 20, 29)]))
    assert res["sections"]["matched"]["P"]["jaccard"] > 0.99


def test_canonical_mapping_takes_the_deepest_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import af.clades.labels as labels

    canonical = {"OLD.PARENT": "A", "A": "A", "A.1": "A.1", "local.x": "A.1"}
    depth = {"A": 1, "A.1": 2}

    def fake(labels_in: Any, clade_set: Any, allow_unmapped: bool = False) -> Any:
        given = [x for x in labels_in if x is not None]
        return SimpleNamespace(
            clade=lambda x: canonical[x],
            unmapped={x: "unknown" for x in given if x not in canonical},
            counts=lambda: {"subclade": len(given)},
        )

    monkeypatch.setattr(labels, "canonical_labels", fake)
    parent: dict[str, str | None] = {"A": None, "A.1": "A"}

    def is_within(name: str, ancestor: str) -> bool:
        node: str | None = name
        while node is not None:
            if node == ancestor:
                return True
            node = parent[node]
        return False

    clade_set = SimpleNamespace(depth=lambda c: depth[c], is_within=is_within)
    names = [f"leaf{i}" for i in range(12)]
    ref = _tree_doc(names, ["OLD.PARENT"] * 12, [])
    for leaf in ref["tree"]["leaves"][:6]:
        leaf["clade_tags"] = ["A", "A.1", "OLD.PARENT"]  # last tag coarser than an earlier one
    new = _tree_doc(names, ["A.1"] * 6 + ["local.x"] * 3 + ["mystery"] * 3, [])
    res = trees.compare_figures(ref, new, clade_set)
    assert res["clade"]["canonical"]["unmapped"] == {"mystery": "unknown"}
    # ref: 6 x A.1 (deepest of its tags), 6 x A; new: 9 x A.1, 3 x unmapped:mystery
    assert res["clade"]["label_agreement"] == 6 / 12


def test_sibling_clade_tags_are_ambiguous_not_picked(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import af.clades.labels as labels

    parent: dict[str, str | None] = {"R": None, "H": "R", "J": "R", "H.2": "H", "J.2": "J"}

    def depth(c: str) -> int:
        up = parent[c]
        return 0 if up is None else 1 + depth(up)

    def is_within(name: str, ancestor: str) -> bool:
        node: str | None = name
        while node is not None:
            if node == ancestor:
                return True
            node = parent[node]
        return False

    def fake(labels_in: Any, clade_set: Any, allow_unmapped: bool = False) -> Any:
        return SimpleNamespace(clade=lambda x: x, unmapped={}, counts=lambda: {})

    monkeypatch.setattr(labels, "canonical_labels", fake)
    clade_set = SimpleNamespace(depth=depth, is_within=is_within)
    names = [f"leaf{i}" for i in range(10)]
    ref = _tree_doc(names, ["J.2"] * 10, [])
    for leaf in ref["tree"]["leaves"][:4]:
        leaf["clade_tags"] = [
            "H",
            "H.2",
            "J.2",
        ]  # contradictory: H.2 and J.2 are siblings' children
    res = trees.compare_figures(ref, _tree_doc(names, ["J.2"] * 10, []), clade_set)
    canon = res["clade"]["canonical"]
    assert canon["ambiguous"] == {"H.2|J.2": 4} and canon["ambiguous_leaves"] == 4
    assert res["clade"]["label_agreement"] == 6 / 10  # the 4 are not silently counted as H.2 or J.2


def test_vaccine_marked_on_one_side_only_is_listed(tmp_path: Path) -> None:
    from af.report.compare.run import markdown

    pts = [(float(i), float(i % 3)) for i in range(10)]
    ref, new = _map(pts, ["X"] * 10), _map(pts, ["X"] * 10)
    ref["map"]["antigens"][2]["vaccine"] = True  # the reference marks preparation 2
    new["map"]["antigens"][3]["vaccine"] = True  # af marks preparation 3 of the same strain
    res = maps.compare(ref, new)
    assert res["antigens"]["vaccine_only_ref_keys"] == [
        maps.point_key(ref["map"]["antigens"][2], "name")
    ]
    checks = {c["check"]: c for c in map_checks(res, MapLimits())}
    assert (
        checks["vaccine marks differ"]["value"] == 2.0
        and checks["vaccine marks differ"]["ok"] is None
    )
    row = {"slot": "map/x/all", "status": "ok", "checks": list(checks.values()), "detail": res}
    adoption = {"status": "final", "adopted_by": "a reviewer", "adopted": dt.date(2026, 9, 25)}
    limits = parse_config({"adoption": adoption}, Limits, base_dir=tmp_path)
    text = markdown({"report": "r", "built": "b"}, [row], "l", "name", limits.adoption)
    assert "marked as a vaccine only in new (1)" in text


def test_clades_config_reads_nomenclature_from_paths(tmp_path: Path) -> None:
    from af.report.compare.run import load_clades
    from af.util.config import ConfigError

    body = (
        'local = "l.tsv"\nclade_tables = "t"\n'
        '[subtypes]\nx = "X"\n[paths]\nstore = "s"\nwork = "w"\n'
    )
    (tmp_path / "bare.toml").write_text(body)
    with pytest.raises(ConfigError, match="nomenclature"):
        load_clades(tmp_path / "bare.toml")
    (tmp_path / "ok.toml").write_text(body + 'nomenclature = "n"\n')
    assert load_clades(tmp_path / "ok.toml").paths.nomenclature is not None


def test_a_clades_config_naming_acmacs_data_is_refused(tmp_path: Path) -> None:
    """Q435: the round names a clade-tables snapshot, never acmacs-data's working tree."""
    from af.report.compare.run import load_clades
    from af.util.config import ConfigError

    (tmp_path / "old.toml").write_text(
        'local = "l.tsv"\nclades_json = "c.json"\n[subtypes]\nx = "X"\n'
        '[paths]\nstore = "s"\nwork = "w"\nnomenclature = "n"\n'
    )
    with pytest.raises(ConfigError, match="clades_json: af no longer reads acmacs-data"):
        load_clades(tmp_path / "old.toml")


def _with_depths(doc: dict[str, Any], depths: list[float]) -> dict[str, Any]:
    for leaf, d in zip(doc["tree"]["leaves"], depths, strict=True):
        leaf["depth"] = d
    return doc


def test_tree_depth_tells_a_rescale_from_a_local_change() -> None:
    names = [f"leaf{i}" for i in range(40)]
    clades = ["P"] * 40
    depths = [0.001 * (i + 1) for i in range(40)]
    ref = _with_depths(_tree_doc(names, clades, [("P", 0, 39)]), depths)
    # a uniform rescale: the fitted residual vanishes and the scale factor says by how much
    scaled = _with_depths(_tree_doc(names, clades, [("P", 0, 39)]), [d * 0.5 for d in depths])
    res = trees.compare_figures(ref, scaled)["depth"]
    assert res["tested"] and res["scale"] == pytest.approx(2.0)
    assert res["raw_p95"] > 0.01 and res["fitted_max"] == pytest.approx(0.0, abs=1e-12)
    # a local change (a stretch of leaves attached further down a lengthened edge) survives it
    local = [d + (0.01 if i < 10 else 0.0) for i, d in enumerate(depths)]
    res = trees.compare_figures(ref, _with_depths(_tree_doc(names, clades, [("P", 0, 39)]), local))
    res = res["depth"]
    assert res["fitted_p95"] > 0.003
    assert {m["name"] for m in res["movers"][:5]} <= {f"leaf{i}" for i in range(10)}


def test_the_depth_scale_says_which_tree_is_deeper() -> None:
    """The direction, pinned both ways and in words. Feb's B/Vic scale of 0.449 was read as af's
    depths being half the shipped tree's; it is reference / new, so af was 2.2x as deep. A bare
    ratio is not reported on its own any more (05 and 00-v26, 30 Nov 2026)."""
    from af.report.compare.run import depth_scale_text

    names = [f"leaf{i}" for i in range(40)]
    clades, sections = ["P"] * 40, [("P", 0, 39)]
    depths = [0.001 * (i + 1) for i in range(40)]
    ref = _with_depths(_tree_doc(names, clades, sections), depths)

    # the real shape: the new tree is DEEPER, which gives a scale BELOW 1
    deeper = _with_depths(_tree_doc(names, clades, sections), [d * 2.227 for d in depths])
    res = trees.compare_figures(ref, deeper)["depth"]
    assert res["scale"] == pytest.approx(1 / 2.227)
    assert res["scale"] < 1
    text = depth_scale_text(res["scale"])
    assert "reference / new" in text and "2.227x the reference's" in text and "af is deeper" in text

    # and the other way, so a sign error cannot pass: shallower gives a scale above 1
    shallower = _with_depths(_tree_doc(names, clades, sections), [d * 0.5 for d in depths])
    res = trees.compare_figures(ref, shallower)["depth"]
    assert res["scale"] == pytest.approx(2.0) and res["scale"] > 1
    assert "af is shallower" in depth_scale_text(res["scale"])
    assert "0.5x the reference's" in depth_scale_text(res["scale"])

    # the cross-round table's unit names the same direction as the number
    assert aggregate_meta("depth scale (not gated)") == "ratio of tree depths, reference / new"


def aggregate_meta(check: str) -> str:
    from af.report.compare.aggregate import CHECK_META

    return CHECK_META[check][0]


def test_tree_depth_not_tested_without_the_field() -> None:
    from af.report.compare.run import TreeLimits, tree_checks

    names = [f"leaf{i}" for i in range(10)]
    ref = _with_depths(_tree_doc(names, ["P"] * 10, []), [0.01] * 10)
    res = trees.compare_figures(ref, _tree_doc(names, ["P"] * 10, []))
    assert not res["depth"]["tested"]
    assert res["depth"]["reason"] == "10 of 10 common leaves lack a depth"
    checks = {c["check"]: c for c in tree_checks(res, TreeLimits())}
    depth_checks = [c for name, c in checks.items() if name.startswith("depth")]
    assert len(depth_checks) == 3
    assert all(c["ok"] is None and c["not_tested"] for c in depth_checks)


def test_tree_depth_units_are_recorded_and_a_mismatch_is_noted(tmp_path: Path) -> None:
    from af.report.compare.run import TreeLimits, markdown, tree_checks

    names = [f"leaf{i}" for i in range(10)]
    ref = _with_depths(_tree_doc(names, ["P"] * 10, []), [0.001 * (i + 1) for i in range(10)])
    new = _with_depths(_tree_doc(names, ["P"] * 10, []), [float(i + 1) for i in range(10)])
    new["tree"]["depth_unit"] = "mutations"
    res = trees.compare_figures(ref, new)
    assert res["depth"]["unit"] == {"ref": None, "new": "mutations"}
    row = {"slot": "tree/x/report", "status": "ok", "tree_checks": tree_checks(res, TreeLimits()),
           "detail": res}  # fmt: skip
    adoption = {"status": "final", "adopted_by": "a reviewer", "adopted": dt.date(2026, 9, 25)}
    limits = parse_config({"adoption": adoption}, Limits, base_dir=tmp_path)
    text = markdown({"report": "r", "built": "b"}, [row], "l", "name", limits.adoption)
    assert "depth unit recorded only in new (mutations)" in text
    assert "depth units differ" not in text
    ref["tree"]["depth_unit"] = "ml"
    res = trees.compare_figures(ref, new)
    row = {"slot": "tree/x/report", "status": "ok", "tree_checks": tree_checks(res, TreeLimits()),
           "detail": res}  # fmt: skip
    text = markdown({"report": "r", "built": "b"}, [row], "l", "name", limits.adoption)
    assert "depth units differ (ref ml, new mutations)" in text


def test_tree_depth_unchanged_leaves_are_not_movers() -> None:
    names = [f"leaf{i}" for i in range(20)]
    depths = [0.001 * (i + 1) for i in range(20)]
    ref = _with_depths(_tree_doc(names, ["P"] * 20, []), depths)
    same = trees.compare_figures(ref, _with_depths(_tree_doc(names, ["P"] * 20, []), depths))
    assert same["depth"]["n_differ"] == 0 and same["depth"]["movers"] == []
    two = [d + (0.002 if i in (3, 7) else 0.0) for i, d in enumerate(depths)]
    res = trees.compare_figures(ref, _with_depths(_tree_doc(names, ["P"] * 20, []), two))["depth"]
    assert res["n_differ"] == 2 and [m["name"] for m in res["movers"]] == ["leaf3", "leaf7"]


def test_tree_depth_scale_ignores_a_minority_of_changed_leaves() -> None:
    # 30 of 100 leaves attach further down (a local change): the scale stays 1, the whole change
    # stays on those 30 leaves, and the 70 unchanged leaves show no residual
    names = [f"leaf{i}" for i in range(100)]
    depths = [0.001 * (i + 1) for i in range(100)]
    ref = _with_depths(_tree_doc(names, ["P"] * 100, []), depths)
    local = [d + (0.005 if i % 10 < 3 else 0.0) for i, d in enumerate(depths)]
    res = trees.compare_figures(ref, _with_depths(_tree_doc(names, ["P"] * 100, []), local))
    res = res["depth"]
    assert res["scale"] == pytest.approx(1.0)
    assert res["fitted_median"] == pytest.approx(0.0, abs=1e-12)
    assert res["fitted_max"] == pytest.approx(0.005)
    assert {m["name"] for m in res["movers"]} <= {f"leaf{i}" for i in range(100) if i % 10 < 3}


def test_tree_depth_rounding_is_not_a_difference() -> None:
    # the same depths summed another way differ in the last digits: not a change, not a mover
    names = [f"leaf{i}" for i in range(20)]
    depths = [0.001 * (i + 1) for i in range(20)]
    ref = _with_depths(_tree_doc(names, ["P"] * 20, []), depths)
    rounded = [d + 3e-10 * (-1) ** i for i, d in enumerate(depths)]
    res = trees.compare_figures(ref, _with_depths(_tree_doc(names, ["P"] * 20, []), rounded))
    assert res["depth"]["n_differ"] == 0 and res["depth"]["movers"] == []


def _virus(place: str, isolate: str, year: str = "2025") -> str:
    return "/".join(
        ("X", place, isolate, year)
    )  # invented, built so no literal looks like a strain


def _pt(
    name: str, xy: tuple[float, float], passage: str | None = "cell",
    date: str | None = "2025-03-01", serum_id: str | None = None,
) -> dict[str, Any]:  # fmt: skip
    point = {"id": name, "name": name, "passage_class": passage, "date": date, "xy": list(xy),
             "shown": True, "in_viewport": True, "clade": "P", "colour": "#000000",
             "greyed": False, "vaccine": False}  # fmt: skip
    if serum_id:
        point["serum_id"] = serum_id
    return point


def _doc(
    antigens: list[dict[str, Any]], sera: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    return {"title": "synthetic", "map": {"antigens": antigens, "sera": sera or []}}


def test_identity_matches_one_virus_spelled_two_ways() -> None:
    # the same isolate, year, passage and date under two spellings of a place, and a padded
    # isolate number; a serum by its serum id whatever the lab appended after the year
    ref = _doc(
        [_pt(_virus("OLDSPELLING", "15"), (0, 0)), _pt(_virus("PLACE", "007"), (1, 0)),
         _pt(_virus("THIRD", "3"), (0, 1))],
        [_pt(_virus("PLACE", "02", "2024-LABSUFFIX"), (2, 2), None, None, "S-1")],
    )  # fmt: skip
    new = _doc(
        [_pt(_virus("NEWSPELLING", "15"), (0, 0)), _pt(_virus("PLACE", "7"), (1, 0)),
         _pt(_virus("THIRD", "3"), (0, 1))],
        [_pt(_virus("PLACE", "2", "2024"), (2, 2), None, None, "S-1")],
    )  # fmt: skip
    loose = maps.compare(ref, new, "loose")
    assert loose["antigens"]["jaccard"] == pytest.approx(1 / 5) and loose["sera"]["jaccard"] == 0
    res = maps.compare(ref, new, "identity")
    assert res["antigens"]["jaccard"] == 1.0 and res["sera"]["jaccard"] == 1.0
    assert res["antigens"]["identity_fallback"] == {
        "no_identity": 0, "shared_identity": 0, "unpaired_identity": 0,
        "none_class_paired": 0}  # fmt: skip


def test_identity_keeps_two_preparations_of_one_isolate_apart() -> None:
    # a reassortant and its wild type: same isolate and year, different date and passage
    ref = _doc([_pt(_virus("PLACE", "1"), (0, 0), "egg", "2025-02-01")])
    new = _doc([_pt(_virus("PLACE", "1"), (0, 0), "reassortant", "2024-10-23")])
    res = maps.compare(ref, new, "identity")
    assert res["antigens"]["common"] == 0
    assert len(res["antigens"]["only_ref_keys"]) == len(res["antigens"]["only_new_keys"]) == 1


def test_identity_never_loses_a_pair_the_name_finds() -> None:
    # one virus, one name, recorded with another isolation date on each side: identity cannot
    # pair it, the name pass does
    ref = _doc([_pt(_virus("PLACE", "8"), (0, 0), date="2025-01-10")])
    new = _doc([_pt(_virus("PLACE", "8"), (0, 0), date="2025-01-12")])
    res = maps.compare(ref, new, "identity")
    assert res["antigens"]["common"] == 1
    assert res["antigens"]["identity_fallback"]["unpaired_identity"] == 2


def test_identity_shared_on_one_side_falls_back_to_the_name_on_both() -> None:
    # two different places' isolate 5 of one date on the new side: their identity is shared,
    # so all three points are matched by name, and the reference's one pairs with its namesake
    ref = _doc([_pt(_virus("ALPHA", "5"), (0, 0)), _pt(_virus("OTHER", "9"), (3, 3))])
    new = _doc([_pt(_virus("ALPHA", "5"), (0, 0)), _pt(_virus("BETA", "5"), (1, 1)),
                _pt(_virus("OTHER", "9"), (3, 3))])  # fmt: skip
    res = maps.compare(ref, new, "identity")
    a = res["antigens"]
    assert a["identity_fallback"]["shared_identity"] == 3 and a["common"] == 2
    assert a["only_new_keys"] == [maps.point_key(new["map"]["antigens"][1], "name")]


def test_identity_without_a_date_matches_by_name() -> None:
    ref = _doc([_pt(_virus("PLACE", "4"), (0, 0), date=None)])
    new = _doc([_pt(_virus("PLACE", "4"), (0, 0), date=None)])
    res = maps.compare(ref, new, "identity")
    assert res["antigens"]["common"] == 1
    assert res["antigens"]["identity_fallback"]["no_identity"] == 2


def test_identity_excused_points_are_still_named(tmp_path: Path) -> None:
    from af.report.compare.run import Excused, excuse_points

    ref = _doc([_pt(_virus("PLACE", "4"), (0, 0)), _pt(_virus("PLACE", "5"), (1, 0))])
    new = _doc([_pt(_virus("PLACE", "5"), (1, 0))])
    entry = Excused(slots=["map/x/all"], points=tmp_path / "k.txt", reason="a named hide",
                    approved_by="a reviewer", decided=dt.date(2026, 9, 25))  # fmt: skip
    keys = {maps.normalise_key(maps.point_key(ref["map"]["antigens"][0], "name"), "loose")}
    notes = excuse_points("map/x/all", ref, new, [(entry, keys)], "identity")
    assert notes[0]["one_sided"] == 1 and len(ref["map"]["antigens"]) == 1


def test_colour_loss_counts_ref_coloured_antigens_af_leaves_uncoloured() -> None:
    from af.report.compare.run import MapLimits, map_checks

    names = [_virus("PLACE", str(i)) for i in range(10)]
    ref = _doc([_pt(n, (float(i), float(i % 3))) for i, n in enumerate(names)])
    new = _doc([_pt(n, (float(i), float(i % 3))) for i, n in enumerate(names)])
    ref["map"]["antigens"][9]["clade"] = None  # af colours one the reference left grey
    new["map"]["antigens"][0]["clade"] = None  # af leaves one uncoloured: lost
    for doc in (ref, new):  # outside the time window on both sides: greyed, not a colour loss
        doc["map"]["antigens"][5]["greyed"] = True
    res = maps.compare(ref, new, "identity")
    colour = res["antigens"]["colour"]
    assert colour == {"ref_coloured": 8, "lost": 1, "gained": 1, "lost_frac": 1 / 8}
    assert res["antigens"]["colour_only_ref_keys"] == [
        maps.point_key(ref["map"]["antigens"][0], "name")
    ]
    checks = {c["check"]: c for c in map_checks(res, MapLimits())}
    assert checks["colour loss"]["value"] == 1 / 8 and checks["colour loss"]["ok"] is None
    gated = {c["check"]: c for c in map_checks(res, MapLimits(colour_loss_max=0.01))}
    assert gated["colour loss"]["ok"] is False


def test_geo_largest_changes_are_deterministic_and_only_changes() -> None:
    from collections import Counter

    from af.report.compare.geo import _diff

    a = Counter({"PLACEB": 2, "PLACEA": 2, "PLACEC": 1, "PLACED": 5})
    b = Counter({"PLACEB": 3, "PLACEA": 3, "PLACEC": 1, "PLACED": 5})
    assert _diff(a, b)["largest"] == ["PLACEA: 2 -> 3", "PLACEB: 2 -> 3"]  # ties by name
    assert _diff(a, a)["largest"] == []  # nothing differs, nothing listed


def test_reference_coordinates_turn_y_up_and_the_frame_keeps_its_top_left() -> None:
    from af.report.compare.reference_ae import to_y_up

    xy, viewport = to_y_up([[1.0, 2.0], None, [3.0, -4.0]], [-5.0, -6.0, 10.0, 12.0])
    assert xy == [[1.0, -2.0], None, [3.0, 4.0]]
    # y-down frame spans y -6..6 with its drawn top at -6; y-up its top is the largest y, 6
    assert viewport == [-5.0, 6.0, 10.0, 12.0]


def test_maps_with_different_y_axes_are_refused() -> None:
    pts = [(float(i), float(i % 3)) for i in range(5)]
    up, unstated = _map(pts, ["X"] * 5), _map(pts, ["X"] * 5)
    up["map"]["y_axis"] = "up"
    with pytest.raises(ValueError, match="y axes differ"):
        maps.compare(unstated, up)
    both = _map(pts, ["X"] * 5)
    both["map"]["y_axis"] = "up"
    assert maps.compare(both, up)["antigens"]["jaccard"] == 1.0


def _sera(ids: list[str | None]) -> list[dict[str, Any]]:
    return [
        {"id": f"sr{i}", "name": f"TEST/{90 + i}/2020", "passage_class": "egg", "xy": [i, 1.0],
         "shown": True, "in_viewport": True, "clade": None, "serum_id": serum_id}
        for i, serum_id in enumerate(ids)
    ]  # fmt: skip


def test_serum_ids_match_without_the_maps_own_lab_token() -> None:
    """af writes '<LAB> <id>' where the reference keeps '<id>'; another lab's token stays."""
    pts = [(float(i), float(i % 3)) for i in range(6)]
    ref, new = _map(pts, ["X"] * 6), _map(pts, ["X"] * 6)
    ref["map"]["sera"] = _sera(["F01/99", "F02/99", "OTHERLAB 7"])
    new["map"]["sera"] = _sera(["LABX F01/99", "LABX F02/99", "LABX OTHERLAB 7"])
    assert maps.compare(ref, new, "identity")["sera"]["jaccard"] == 0.0  # no lab recorded
    new["provenance"] = {"inputs": {"chain": {"dataset": "labx/group-labx/merged"}}}
    sera = maps.compare(ref, new, "identity")["sera"]
    assert sera["jaccard"] == 1.0
    assert sera["serum_id_lab_dropped"] == {"lab": "LABX", "ref": 0, "new": 3}
    # a token naming another lab is not dropped
    new["map"]["sera"] = _sera(["LABX F01/99", "LABX F02/99", "OTHERLAB 7"])
    ref["map"]["sera"] = _sera(["F01/99", "F02/99", "7"])
    sera = maps.compare(ref, new, "identity")["sera"]
    other = new["map"]["sera"][2]["name"]
    assert sera["common"] == 2 and sera["only_new_keys"] == [f"{other}|OTHERLAB 7"]


def test_ids_that_already_begin_with_the_lab_still_match_and_list_as_drawn() -> None:
    pts = [(float(i), float(i % 3)) for i in range(6)]
    ref, new = _map(pts, ["X"] * 6), _map(pts, ["X"] * 6)
    ref["map"]["sera"] = _sera(["LABX 2001-001", "LABX 2001-002"])
    new["map"]["sera"] = _sera(["LABX 2001-001", "LABX 2001-003"])
    new["provenance"] = {"inputs": {"chain": {"dataset": "labx/group-labx/merged"}}}
    sera = maps.compare(ref, new, "identity")["sera"]
    assert sera["common"] == 1 and sera["serum_id_lab_dropped"]["ref"] == 2
    drawn = new["map"]["sera"][1]["name"]
    assert sera["only_new_keys"] == [f"{drawn}|LABX 2001-003"]  # the id as drawn


def test_serum_ids_match_ignoring_case_bleed_day_and_unknown_but_not_qualifiers() -> None:
    """Sarah's rulings (6 Oct): suffix and case ignored, UNKNOWN is no id, qualifiers kept."""
    pts = [(float(i), float(i % 3)) for i in range(6)]
    ref, new = _map(pts, ["X"] * 6), _map(pts, ["X"] * 6)
    ref["map"]["sera"] = _sera(["F01", "A9052-13D", "UNKNOWN-EGG", "Ser77", "F02"])
    new["map"]["sera"] = _sera(["LABX F01-14D", "LABX A9052", None, "LABX SER77", "LABX NIB F02"])
    new["provenance"] = {"inputs": {"chain": {"dataset": "labx/group-labx/merged"}}}
    sera = maps.compare(ref, new, "identity")["sera"]
    assert sera["common"] == 4  # all but the qualified id, which stays one-sided on both sides
    assert sera["only_ref"] == 1 and sera["only_new"] == 1
    assert sera["only_new_keys"] == [f"{new['map']['sera'][4]['name']}|LABX NIB F02"]  # as drawn
    assert sera["serum_id_normalised"] == {
        "ref": {"case": 1, "bleed_day_suffix": 1, "unknown_as_none": 1},
        "new": {"case": 0, "bleed_day_suffix": 1, "unknown_as_none": 0},
    }
    assert maps.serum_rules_text(sera) == (
        "ignoring letter case (0 af, 1 reference), a bleed-day suffix (1 af, 1 reference), "
        "an UNKNOWN id (0 af, 1 reference)"
    )


def _dated(points: list[tuple[float, float]], classes: list[str | None]) -> dict[str, Any]:
    doc = _map(points, ["X"] * len(points))
    for i, (antigen, cls) in enumerate(zip(doc["map"]["antigens"], classes, strict=True)):
        antigen["date"], antigen["passage_class"] = f"2025-01-{10 + i:02d}", cls
    return doc


def test_a_missing_passage_class_pairs_with_the_one_same_name_same_date_point() -> None:
    """A specimen id in the passage column leaves one side classless: same virus, still paired."""
    pts = [(float(i), float(i % 3)) for i in range(6)]
    ref = _dated(pts, [None, "cell", "cell", "cell", "cell", "egg"])
    new = _dated(pts, ["cell", "cell", "cell", "cell", "cell", "cell"])
    res = maps.compare(ref, new, "identity")["antigens"]
    assert res["identity_fallback"]["none_class_paired"] == 1
    assert res["only_ref"] == 1 and res["only_new"] == 1  # egg vs cell: a real difference, kept


def test_a_map_with_no_bulk_reports_no_rotation_but_the_window_angle() -> None:
    from af.report.compare.run import MapLimits, map_checks

    ref_pts = _cloud(40, 3)
    new_pts = list(ref_pts)
    for i in range(30):  # most points land far from where they were: there is no bulk
        new_pts[i] = (ref_pts[i][0] + 6.0 * ((i % 5) - 2), ref_pts[i][1] - 5.0 * ((i % 3) - 1))
    ref, new = _map(ref_pts, ["X"] * 40), _map(new_pts, ["X"] * 40)
    for doc in (ref, new):  # only the last 10 are inside the window, and they are turned 30 deg
        for i, antigen in enumerate(doc["map"]["antigens"]):
            antigen["greyed"] = i < 30
    turned = _rotate([tuple(a["xy"]) for a in new["map"]["antigens"][30:]], 30)
    for antigen, xy in zip(new["map"]["antigens"][30:], turned, strict=True):
        antigen["xy"] = list(xy)
    p = maps.compare(ref, new, "identity")["procrustes"]
    assert p["orientation"]["bulk"] is False and math.isnan(p["rotation_deg"])
    assert p["orientation"]["window_antigens"]["points"] == 10
    assert abs(abs(p["orientation"]["window_antigens"]["rotation_deg"]) - 30) < 1e-6
    rotation = next(c for c in map_checks({"antigens": {"jaccard": 1, "clade": {
        "adjusted_rand": 1}}, "sera": {"jaccard": 1}, "procrustes": p}, MapLimits(
        rotation_deg_max=1.0)) if c["check"] == "rotation deg")  # fmt: skip
    assert rotation["no_bulk"] and rotation["ok"] is None
    assert maps.orientation_text(p).startswith("no bulk orientation: only ")


def test_one_sided_sera_print_their_ids_as_maps_do_and_keys_keep_the_stored_id() -> None:
    """Q123 (Sarah, 8 Oct): the listing prints ids bare for a "bare" lab; keys stay stored."""
    from af.report.compare.run import _one_sided, shown_serum
    from af.tables.labs import Lab

    serum = "-".join(["SERUM", "ONE"])
    stored = f"LABX {serum}"
    key = f"NAME|{stored}"
    sera = {"only_new_keys": [key], "only_ref_keys": ["OTHER|cell"],
            "serum_id_lab_dropped": {"lab": "LABX", "ref": 0, "new": 1}}  # fmt: skip
    bare = {"LABX": Lab("LABX", "a lab", "none yet", "bare")}
    listed = "\n".join(_one_sided("map/x/all", {}, sera, bare))
    assert f"sera only in new (1): NAME|{serum}" in listed
    assert "sera only in ref (1): OTHER|cell" in listed  # no id: printed unchanged
    assert sera["only_new_keys"] == [key]  # the stored key, for matching and excusals
    with_lab = Lab("LABX", "a lab", "none yet", "with-lab")
    assert shown_serum(key, with_lab) == key
    assert shown_serum(key, None) == key
    with pytest.raises(ValueError, match="not in the labs table"):
        _one_sided("map/x/all", {}, sera, {})


def _stress_cell(res: dict[str, Any], limit: float | None = None) -> dict[str, Any]:
    """The "stress rel diff" check of one comparison, at ``limit``."""
    checks = map_checks(res, MapLimits(stress_rel_diff_max=limit))
    return next(c for c in checks if c["check"] == "stress rel diff")


def test_stress_is_compared_on_the_drawn_projection_and_gated_on_the_relative_difference() -> None:
    a = _cloud(30, 11)
    clades = ["X"] * 30
    res = maps.compare(_map(a, clades, stress=1000.0, projection=0),
                       _map(a, clades, stress=1010.0, projection=0))  # fmt: skip
    st = res["stress"]
    assert st["tested"] and st["ref"] == 1000.0 and st["new"] == 1010.0
    assert st["diff"] == 10.0 and abs(st["rel_diff"] - 0.01) < 1e-12
    assert _stress_cell(res, 0.02)["ok"] is True
    assert _stress_cell(res, 0.005)["ok"] is False
    # af solving the same table BETTER is a difference too: a shipped map's hand moves raise its
    # stress, so af below it means the moves were not reproduced. The gate is on the modulus.
    better = maps.compare(_map(a, clades, stress=1000.0, projection=0),
                          _map(a, clades, stress=900.0, projection=0))  # fmt: skip
    assert _stress_cell(better, 0.05)["ok"] is False
    assert abs(better["stress"]["rel_diff"] + 0.1) < 1e-12
    assert "-10.000%" in maps.stress_text(better["stress"])


def test_a_projection_with_no_recorded_stress_is_unknown_not_a_failure() -> None:
    """ae stores no stress on some projections, including some drawn ones (h3-hint-cdc records
    none at all; h1-cnic none on the drawn one). Unknown must never read as zero or as a fail."""
    a = _cloud(30, 12)
    clades = ["X"] * 30
    res = maps.compare(_map(a, clades, stress=None, projection=0),
                       _map(a, clades, stress=1010.0, projection=0))  # fmt: skip
    st = res["stress"]
    assert not st["tested"] and st["ref"] is None and st["new"] == 1010.0
    assert "ref records no stress" in st["why"]
    assert math.isnan(st["rel_diff"]) and math.isnan(st["diff"])
    cell = _stress_cell(res, 0.001)
    assert cell["ok"] is None and "no stress" in cell["not_tested"]
    assert "reference not recorded" in maps.stress_text(st)
    # Neither side recording one says nothing a reader needs beyond the table's own "n/t".
    assert maps.stress_text(maps.compare(_map(a, clades), _map(a, clades))["stress"]) == ""


def test_stress_is_not_compared_between_maps_that_do_not_fit_the_same_titres() -> None:
    """A stress is a sum over the titres a map fits: fewer points, less stress, and the quotient
    would flatter af. The Sep bvic-crick correction costs 31 drawn antigens, so this is live."""
    a = _cloud(30, 13)
    res = maps.compare(_map(a, ["X"] * 30, stress=1000.0, projection=0),
                       _map(a[:28], ["X"] * 28, stress=900.0, projection=0))  # fmt: skip
    st = res["stress"]
    assert not st["tested"] and st["points_differ"]
    assert "antigens 2 only in ref, 0 only in af" in st["why"]
    assert _stress_cell(res, 0.001)["ok"] is None
    assert st["rel_diff"] == pytest.approx(-0.1)  # still reported


def test_a_reference_extracted_from_another_projection_is_not_compared() -> None:
    """--projection on the reference extractor is a calibration switch: a map extracted from
    projection 3 is not the drawn map, and must not pass as one."""
    a = _cloud(30, 14)
    clades = ["X"] * 30
    res = maps.compare(_map(a, clades, stress=1000.0, projection=3),
                       _map(a, clades, stress=1000.0, projection=0))  # fmt: skip
    assert not res["stress"]["tested"]
    assert "ref drew projection 3" in res["stress"]["why"]
    assert _stress_cell(res, 0.001)["ok"] is None


def test_an_identical_layout_still_compares_stress() -> None:
    """Displacement is not tested when af's layout IS the reference's, but a stress difference
    then means the two sides fitted different titres or different column bases, which is
    exactly what that case must not hide."""
    a = _cloud(30, 15)
    clades = ["X"] * 30
    res = maps.compare(_map(a, clades, stress=1000.0, projection=0),
                       _map(a, clades, stress=1200.0, projection=0))  # fmt: skip
    assert res["procrustes"]["identical_layout"]
    p95 = next(c for c in map_checks(res, MapLimits(p95_displacement_max=0.1))
               if c["check"] == "p95 displacement")  # fmt: skip
    assert p95["ok"] is None and p95["not_tested"] == "identical layout on both sides"
    assert _stress_cell(res, 0.05)["ok"] is False


def _serum(name: str, serum_id: str, xy: tuple[float, float], base: float | None) -> dict[str, Any]:
    d: dict[str, Any] = {
        "id": f"{name} {serum_id}", "name": name, "passage_class": None, "serum_id": serum_id,
        "xy": list(xy), "shown": True, "in_viewport": True, "clade": None,
        "colour": "transparent", "greyed": False,
    }  # fmt: skip
    if base is not None:
        d["column_base"] = base
    return d


def _map_with_sera(
    points: list[tuple[float, float]],
    sera: list[dict[str, Any]],
    *,
    source: str = "table",
    lab: str | None = None,
) -> dict[str, Any]:
    doc = _map(points, ["X"] * len(points))
    doc["map"]["sera"] = sera
    doc["provenance"] = {"column_bases": {"source": source, "minimum_column_basis": "none"}}
    if lab:  # how the comparison learns the map's lab, to drop it from the serum ids
        doc["provenance"]["inputs"] = {"chain": {"dataset": f"{lab}/group/merged"}}
    return doc


def _base_cell(res: dict[str, Any], limit: float | None = 0.0) -> dict[str, Any]:
    checks = map_checks(res, MapLimits(serum_base_differences_max=limit))
    return next(c for c in checks if c["check"] == "serum base differences")


def test_a_matched_serum_whose_column_base_differs_is_gated_and_listed() -> None:
    """00-v23's ruling, 27 Nov 2026: gate per serum. A base difference means the two sides did
    not solve the same problem for that serum, and shows up otherwise only as displacement."""
    a = _cloud(20, 21)
    sera = [(f"SERUM/{i}", f"S{i}", (float(i), 0.0)) for i in range(4)]
    ref = _map_with_sera(a, [_serum(n, i, p, 7.0) for n, i, p in sera])
    # one serum's base two log2 higher on af's side: the "+2 base fakes a result" trap
    new = _map_with_sera(a, [_serum(n, i, p, 9.0 if n.endswith("2") else 7.0) for n, i, p in sera])
    cb = maps.compare(ref, new)["column_bases"]
    assert cb["sera"] == 4 and cb["compared"] == 4 and cb["agree"] == 3 and cb["differ"] == 1
    assert cb["unknown"] == 0 and cb["max_abs_diff"] == 2.0
    assert cb["differing"] == [{"serum": "SERUM/2|S2", "ref": 7.0, "new": 9.0, "diff": 2.0}]
    res = maps.compare(ref, new)
    assert _base_cell(res)["ok"] is False
    assert _base_cell(res, None)["ok"] is None  # no limit: reported, not gated
    assert "column bases differ on 1 of 4 matched sera: SERUM/2|S2 7 -> 9" in maps.column_base_text(
        res["column_bases"]
    )
    # An approved [[expected]] row covers it, and goes stale by itself when it stops being true.
    checks = map_checks(res, MapLimits(serum_base_differences_max=0.0))
    apply_expected("map/x/all", checks, [Expected(
        "map/x/all", "serum base differences", "the lab lowered one base by hand", "Sarah",
        dt.date(2026, 11, 27))])  # fmt: skip
    assert next(c for c in checks if c["check"] == "serum base differences")["ok"] == "expected"
    assert slot_status(checks) == "ok (expected differences)"


def test_bases_are_compared_after_matching_not_before_it() -> None:
    """(a) of the ruling: af prefixes serum ids with the lab where the round does not, so the
    matcher resolves `LABX S1` to `S1`. That is a matching difference, not a base difference."""
    a = _cloud(20, 22)
    ref = _map_with_sera(a, [_serum("SERUM/1", "S1", (0.0, 0.0), 7.0),
                             _serum("SERUM/2", "S2", (1.0, 0.0), 7.0)])  # fmt: skip
    new = _map_with_sera(
        a,
        [_serum("SERUM/1", "LABX S1", (0.0, 0.0), 7.0),
         _serum("SERUM/2", "LABX S2", (1.0, 0.0), 8.0)],
        lab="labx",
    )  # fmt: skip
    res = maps.compare(ref, new)
    assert res["sera"]["common"] == 2 and res["sera"]["only_ref"] == 0
    cb = res["column_bases"]
    assert cb["compared"] == 2 and cb["differ"] == 1 and cb["agree"] == 1
    # Listed under the reference's own spelling of the id, the side af is being compared to.
    assert cb["differing"][0]["serum"] == "SERUM/2|S2"


def test_a_serum_on_one_side_only_is_not_a_base_difference_and_is_still_counted() -> None:
    """(c): unmatched sera are counted and listed as one-sided points; they have no base to
    compare, so they must not swell or shrink the base counts."""
    a = _cloud(20, 23)
    ref = _map_with_sera(a, [_serum("SERUM/1", "S1", (0.0, 0.0), 7.0),
                             _serum("SERUM/9", "S9", (2.0, 0.0), 7.0)])  # fmt: skip
    new = _map_with_sera(a, [_serum("SERUM/1", "S1", (0.0, 0.0), 7.0)])
    res = maps.compare(ref, new)
    assert res["sera"]["only_ref"] == 1 and res["sera"]["only_ref_keys"] == ["SERUM/9|S9"]
    cb = res["column_bases"]
    assert cb["sera"] == 1 and cb["compared"] == 1 and cb["differ"] == 0 and cb["unknown"] == 0


def test_a_matched_serum_with_no_recorded_base_is_unknown_not_agreement() -> None:
    a = _cloud(20, 24)
    ref = _map_with_sera(a, [_serum("SERUM/1", "S1", (0.0, 0.0), 7.0),
                             _serum("SERUM/2", "S2", (1.0, 0.0), None)])  # fmt: skip
    new = _map_with_sera(a, [_serum("SERUM/1", "S1", (0.0, 0.0), 7.0),
                             _serum("SERUM/2", "S2", (1.0, 0.0), 7.0)])  # fmt: skip
    res = maps.compare(ref, new)
    cb = res["column_bases"]
    assert cb["sera"] == 2 and cb["compared"] == 1 and cb["agree"] == 1 and cb["unknown"] == 1
    assert cb["differ"] == 0 and _base_cell(res)["ok"] is True  # no DIFFERENCE was found
    assert "1 matched sera record no base on one or both sides" in maps.column_base_text(cb)


def test_displacement_is_reported_twice_with_the_differing_sera_left_out() -> None:
    """(d): over all matched points, and over the points whose sera agree on base, so a base
    difference can neither pass as agreement nor discredit the sera that do agree."""
    a = _cloud(20, 25)
    agreeing = [_serum(f"SERUM/{i}", f"S{i}", (float(i), 0.0), 7.0) for i in range(3)]
    ref = _map_with_sera(a, [*agreeing, _serum("SERUM/9", "S9", (0.0, 0.0), 7.0)])
    # the base-differing serum is also the one drawn a long way off
    new = _map_with_sera(a, [*agreeing, _serum("SERUM/9", "S9", (0.0, 9.0), 9.0)])
    res = maps.compare(ref, new)
    full, agree = res["procrustes"], res["procrustes_bases_agree"]
    assert agree["excluded_sera"] == 1 and not agree["same_as_full_fit"]
    assert agree["points"] == full["points"] - 1
    assert agree["max"] < full["max"]  # the moved serum is the one left out
    reported = {c["check"]: c for c in map_checks(res, MapLimits())}
    assert reported["p95 displ, bases agree (not gated)"]["value"] == agree["p95"]
    # Nothing differing: the second fit IS the full fit, and says so rather than going missing.
    same = maps.compare(ref, _map_with_sera(a, [*agreeing, _serum("SERUM/9", "S9", (0.0, 0.0),
                                                                 7.0)]))  # fmt: skip
    assert same["procrustes_bases_agree"]["same_as_full_fit"]
    assert same["procrustes_bases_agree"]["points"] == same["procrustes"]["points"]
    assert maps.column_base_text(same["column_bases"]) == ""


def test_an_identical_layout_still_gates_the_column_bases() -> None:
    """The case the gate exists for: af's layout IS the reference's, so every displacement check
    reads n/t, and a base difference would otherwise pass as perfect agreement."""
    a = _cloud(20, 26)
    sera = [_serum("SERUM/1", "S1", (0.0, 0.0), 7.0)]
    ref = _map_with_sera(a, sera, source="table")
    new = _map_with_sera(a, [_serum("SERUM/1", "S1", (0.0, 0.0), 9.0)], source="projection forced")
    res = maps.compare(ref, new)
    checks = {c["check"]: c for c in map_checks(res, MapLimits(
        p95_displacement_max=0.1, serum_base_differences_max=0.0))}  # fmt: skip
    assert res["procrustes"]["identical_layout"]
    assert checks["p95 displacement"]["ok"] is None
    assert checks["p95 displ, bases agree (not gated)"]["ok"] is None
    assert checks["serum base differences"]["ok"] is False
    assert slot_status(list(checks.values())) == "FAIL"
    text = maps.column_base_text(res["column_bases"])
    assert "bases from: new projection forced / ref table" in text


def test_the_largest_single_move_is_reported_with_the_point_it_belongs_to() -> None:
    """Q389 (a), Sarah, 27 Nov 2026: reported for every round, never gated, and with the point's
    identity, because a number alone cannot be chased."""
    a = _cloud(40, 31)
    moved = [*a]
    moved[7] = (a[7][0] + 4.0, a[7][1])
    ref_doc, new_doc = _map(a, ["X"] * 40), _map(moved, ["X"] * 40)
    # the moved point's own invented name, read from the document, never spelled out here
    expected = f"{ref_doc['map']['antigens'][7]['name']}|cell"
    res = maps.compare(ref_doc, new_doc)
    worst = res["procrustes"]["max_point"]
    assert worst["key"] == expected and worst["kind"] == "antigen"
    # a shade under 4: the fit's translation absorbs 4/40 of a move made by one point of 40
    assert worst["distance"] == res["procrustes"]["max"] > 3.7
    check = next(c for c in map_checks(res, MapLimits()) if
                 c["check"] == "max displacement")  # fmt: skip
    assert check["value"] == res["procrustes"]["max"]
    assert check["limit"] is None and check["ok"] is None  # no limit invented
    text = maps.max_point_text(res["procrustes"])
    assert text.startswith("largest single move ") and f"antigen {expected}" in text
    assert "not gated" in text


def test_one_point_far_out_passes_every_gated_check_which_is_why_the_max_is_reported() -> None:
    """The Feb h3-hint case in miniature: a single antigen 4 u out, with limits in force. Every
    gated check passes; only the max and its note show it."""
    a = _cloud(300, 32)
    moved = [*a]
    moved[11] = (a[11][0] + 4.0, a[11][1])
    ref_doc = _map(a, ["X"] * 300)
    res = maps.compare(ref_doc, _map(moved, ["X"] * 300))
    limits = MapLimits(
        antigens_jaccard_min=0.99, clade_ari_min=0.9, p95_displacement_max=0.5,
        frac_moved_gt_1_max=0.02, centroid_diff_max=1.0, rotation_deg_max=5.0,
    )  # fmt: skip
    checks = {c["check"]: c for c in map_checks(res, limits)}
    assert slot_status(list(checks.values())) == "ok"  # nothing gated notices
    assert checks["frac moved > 1"]["value"] <= 1 / 300 < 0.02
    assert checks["p95 displacement"]["value"] < 0.5
    assert checks["max displacement"]["value"] > 3.8
    # Nor would a mean: 4 u spread over 300 points is 0.013 u on a mean (the arithmetic for the
    # real case, one point among ~2,200, is in _worst_point's docstring). The max, with the
    # point's name, is the only thing here that shows it.
    assert ref_doc["map"]["antigens"][11]["name"] in maps.max_point_text(res["procrustes"])


def test_a_gated_max_catches_the_point_every_other_limit_lets_through() -> None:
    """The same case with ``max_displacement_max`` set (Q398 a, Sarah, 30 Nov 2026): the one
    point that passed every other gated check above now fails, and the slot fails with it."""
    a = _cloud(300, 32)
    moved = [*a]
    moved[11] = (a[11][0] + 4.0, a[11][1])
    res = maps.compare(_map(a, ["X"] * 300), _map(moved, ["X"] * 300))
    gated = MapLimits(
        antigens_jaccard_min=0.99, clade_ari_min=0.9, p95_displacement_max=0.5,
        frac_moved_gt_1_max=0.02, centroid_diff_max=1.0, rotation_deg_max=5.0,
        max_displacement_max=1e-3,
    )  # fmt: skip
    checks = {c["check"]: c for c in map_checks(res, gated)}
    assert checks["max displacement"]["ok"] is False
    assert checks["max displacement"]["limit"] == 1e-3
    assert slot_status(list(checks.values())) == "FAIL"
    # and it is the ONLY check that fails: the others are what let the point through
    assert [c["check"] for c in checks.values() if c["ok"] is False] == ["max displacement"]
    # the note now says the limit instead of claiming nothing was gated
    text = maps.max_point_text(res["procrustes"], checks["max displacement"])
    assert "limit 0.001 u" in text and "not gated" not in text


def test_an_identical_layout_still_reports_and_gates_the_max(tmp_path: Path) -> None:
    """00-v26's ruling (30 Nov 2026): an identical layout must report the maximum and PASS, not
    read UNMEASURED, because a check that can never read ok is a clean pass over nothing. Note the
    value is NOT 0 -- "identical" means every point is inside IDENTICAL_MAX, and the number
    reported is the real measured max. The other displacement checks are still UNMEASURED there."""
    a = _cloud(60, 36)
    inside = [*a]
    inside[3] = (a[3][0] + 5e-4, a[3][1])  # one point moved, but under the floor
    res_in = maps.compare(_map(a, ["X"] * 60), _map(inside, ["X"] * 60))
    assert res_in["procrustes"]["identical_layout"]
    measured = res_in["procrustes"]["max"]
    assert 0 < measured < maps.IDENTICAL_MAX  # inside the floor, and not zero
    checks = {c["check"]: c for c in map_checks(res_in, MapLimits(max_displacement_max=1e-3))}
    mx = checks["max displacement"]
    assert mx["ok"] is True and mx["value"] == measured and "not_tested" not in mx
    # the siblings keep the exemption: they are the ones that compare a map with itself
    assert checks["p95 displacement"]["ok"] is None
    assert checks["p95 displacement"]["not_tested"] == "identical layout on both sides"
    # nothing to chase while it passes, but a round gating BELOW the floor fails and names it
    assert maps.max_point_text(res_in["procrustes"], mx) == ""
    tight = {c["check"]: c for c in map_checks(res_in, MapLimits(max_displacement_max=1e-9))}
    assert tight["max displacement"]["ok"] is False
    assert "largest single move" in maps.max_point_text(
        res_in["procrustes"], tight["max displacement"]
    )

    outside = [*a]
    outside[3] = (a[3][0] + 0.05, a[3][1])  # over the floor, under every other limit
    res_out = maps.compare(_map(a, ["X"] * 60), _map(outside, ["X"] * 60))
    assert not res_out["procrustes"]["identical_layout"]
    gated = next(c for c in map_checks(res_out, MapLimits(max_displacement_max=1e-3))
                 if c["check"] == "max displacement")  # fmt: skip
    assert gated["ok"] is False  # 0.05 u: well inside p95 0.5 and frac > 1 u, and still caught

    # A round that adopts no value keeps reporting the max ungated, so other rounds are unaffected.
    assert MapLimits().max_displacement_max is None
    ungated = next(c for c in map_checks(res_out, MapLimits())
                   if c["check"] == "max displacement")  # fmt: skip
    assert ungated["limit"] is None and ungated["ok"] is None  # nothing invented
    assert ungated["value"] == res_out["procrustes"]["max"]  # and still measured and reported


def test_a_round_can_adopt_a_max_displacement_in_its_limits_file(tmp_path: Path) -> None:
    """A round sets the value in its own limits file, which is the only place it may come from.
    The second half is why the field had to be added at all: config keys are checked, so a
    limits file naming a limit the dataclass lacks does not load."""
    head = ('[adoption]\nstatus = "provisional"\nadopted_by = "a reviewer"\n'
            'adopted = 2026-11-30\nreview = "when af rebuilds the maps"\n\n[map]\n')  # fmt: skip
    path = tmp_path / "limits.toml"
    path.write_text(head + "max_displacement_max = 1e-3\n")
    assert load_limits(path).map.max_displacement_max == 1e-3
    path.write_text(head + "antigens_jaccard_min = 1.0\n")  # a round that adopts no value
    assert load_limits(path).map.max_displacement_max is None
    path.write_text(head + "max_displacement = 1e-3\n")  # the field's name, misspelt
    with pytest.raises(ConfigError, match="unknown key"):
        load_limits(path)


def test_an_identical_layout_reports_no_worst_point_to_chase() -> None:
    a = _cloud(20, 33)
    res = maps.compare(_map(a, ["X"] * 20), _map(a, ["X"] * 20))
    assert res["procrustes"]["identical_layout"]
    assert maps.max_point_text(res["procrustes"]) == ""
    check = next(c for c in map_checks(res, MapLimits()) if
                 c["check"] == "max displacement")  # fmt: skip
    # the two sides hold the SAME points here, so the max really is 0 and there is nothing to
    # chase; it is reported rather than exempted, and ungated because this round sets no limit
    assert check["value"] == 0.0 and check["limit"] is None and check["ok"] is None
    assert "not_tested" not in check


def test_the_worst_point_can_be_a_serum_and_says_so() -> None:
    a = _cloud(20, 34)
    sera_ref = [_serum("SERUM/1", "S1", (0.0, 0.0), 7.0)]
    sera_new = [_serum("SERUM/1", "S1", (0.0, 6.0), 7.0)]
    res = maps.compare(_map_with_sera(a, sera_ref), _map_with_sera(a, sera_new))
    worst = res["procrustes"]["max_point"]
    assert worst["kind"] == "serum" and worst["key"] == "SERUM/1|S1"
    assert "serum SERUM/1|S1" in maps.max_point_text(res["procrustes"])


def test_a_reference_with_no_column_bases_is_unmeasured_not_a_pass() -> None:
    """00-v25, 30 Nov 2026, and design rule 1: `differ` is 0 both when every base agrees and
    when no base was compared at all, so gating on the count alone turns a reference extracted
    before the field existed into a clean map. Every snapshot in
    notes/reports/reference/ was such a reference when this was written."""
    a = _cloud(20, 41)
    # the reference side records no base for any serum, as an older extraction does
    old = _map_with_sera(a, [_serum("SERUM/1", "S1", (0.0, 0.0), None),
                             _serum("SERUM/2", "S2", (1.0, 0.0), None)])  # fmt: skip
    new = _map_with_sera(a, [_serum("SERUM/1", "S1", (0.0, 0.0), 7.0),
                             _serum("SERUM/2", "S2", (1.0, 0.0), 9.0)])  # fmt: skip
    res = maps.compare(old, new)
    cb = res["column_bases"]
    assert cb["sera"] == 2 and cb["compared"] == 0 and cb["unknown"] == 2 and cb["differ"] == 0
    check = _base_cell(res, 0.0)  # the strictest limit there is
    assert check["ok"] is None, "an unmeasured base must never read as a pass"
    assert "no column base was compared" in check["not_tested"]
    assert "2 matched sera, 2 with no base" in check["not_tested"]
    # and it does not make the slot fail either: it is unmeasured, not wrong
    assert slot_status(map_checks(res, MapLimits(serum_base_differences_max=0.0))) == "ok"


def test_no_sera_in_common_leaves_the_base_check_unmeasured() -> None:
    """The same rule when the two sides share no serum at all: nothing was compared."""
    a = _cloud(20, 42)
    ref = _map_with_sera(a, [_serum("SERUM/1", "S1", (0.0, 0.0), 7.0)])
    new = _map_with_sera(a, [_serum("SERUM/9", "S9", (0.0, 0.0), 7.0)])
    res = maps.compare(ref, new)
    assert res["column_bases"]["sera"] == 0 and res["column_bases"]["compared"] == 0
    assert _base_cell(res, 0.0)["ok"] is None


def test_one_known_base_is_enough_to_measure_the_check() -> None:
    """Not over-strict: a single comparable serum is a measurement, with the rest counted."""
    a = _cloud(20, 43)
    ref = _map_with_sera(a, [_serum("SERUM/1", "S1", (0.0, 0.0), 7.0),
                             _serum("SERUM/2", "S2", (1.0, 0.0), None)])  # fmt: skip
    new = _map_with_sera(a, [_serum("SERUM/1", "S1", (0.0, 0.0), 9.0),
                             _serum("SERUM/2", "S2", (1.0, 0.0), 7.0)])  # fmt: skip
    res = maps.compare(ref, new)
    cb = res["column_bases"]
    assert cb["compared"] == 1 and cb["differ"] == 1 and cb["unknown"] == 1
    assert _base_cell(res, 0.0)["ok"] is False  # measured, and it fails


def test_median_displacement_is_reported_ungated_and_separates_the_two_failures() -> None:
    """Q391 (Sarah, 30 Nov 2026): the median is the statistic for many points drifting slightly,
    the opposite failure to the max. A mean was refused: RMSD is already a column and dominates
    it. This pins that the median reads the drift the max misses, and vice versa."""
    a = _cloud(200, 51)
    # (a) broad drift: every point moved a little, INDEPENDENTLY. A uniform shift would be pure
    # translation, which the Procrustes fit removes entirely, so no statistic could see it.
    rng = random.Random(51)
    drift = [(x + rng.gauss(0, 0.3), y + rng.gauss(0, 0.3)) for x, y in a]
    res_drift = maps.compare(_map(a, ["X"] * 200), _map(drift, ["X"] * 200))
    # (b) one point far out, the rest identical
    spike = [*a]
    spike[3] = (a[3][0] + 4.0, a[3][1])
    res_spike = maps.compare(_map(a, ["X"] * 200), _map(spike, ["X"] * 200))

    def cells(res: dict[str, Any]) -> dict[str, Any]:
        return {c["check"]: c for c in map_checks(res, MapLimits())}

    drift_cells, spike_cells = cells(res_drift), cells(res_spike)
    median, mx = "median displacement (not gated)", "max displacement"
    # ungated, and no limit invented
    for name in (median, mx):
        assert drift_cells[name]["limit"] is None and drift_cells[name]["ok"] is None
    assert drift_cells[median]["value"] == res_drift["procrustes"]["median"]
    # The median sees the broad drift: half the points moved at least this far.
    assert drift_cells[median]["value"] > 0.25
    # On the single spike the median stays small -- but NOT zero: the fit absorbs one far point by
    # shifting the whole map a little, leaving every other point a small residual. That is the
    # shape of the real Feb case (one point 4.034 u, the rest about 0.017 u).
    assert spike_cells[median]["value"] < 0.05
    # and the max is the other way round: it sees the spike the median misses
    assert spike_cells[mx]["value"] > 3.8
    assert spike_cells[mx]["value"] > 100 * spike_cells[median]["value"]
    assert drift_cells[mx]["value"] < spike_cells[mx]["value"]
    # RMSD, already a column, responds to both -- which is why a mean would add nothing
    assert spike_cells["RMSD (not gated)"]["value"] > spike_cells[median]["value"]


def test_median_displacement_is_not_tested_on_an_identical_layout() -> None:
    a = _cloud(20, 52)
    res = maps.compare(_map(a, ["X"] * 20), _map(a, ["X"] * 20))
    cell = next(c for c in map_checks(res, MapLimits())
                if c["check"] == "median displacement (not gated)")  # fmt: skip
    assert cell["ok"] is None and cell["not_tested"] == "identical layout on both sides"


def test_every_map_check_has_a_unit_and_tier() -> None:
    """01's coverage rule, asserted here too so this seat's branch cannot add an unregistered
    check: a new check name without a unit and tier in CHECK_META is a table that sets two
    quantities side by side as one."""
    from af.report.compare.aggregate import CHECK_META
    from af.report.compare.run import MAP_CHECKS

    missing = [name for name in MAP_CHECKS if name not in CHECK_META]
    assert not missing, f"give these a unit and tier in aggregate.CHECK_META: {missing}"
    assert CHECK_META["median displacement (not gated)"] == CHECK_META["p95 displacement"]


def test_outline_widths_are_compared_and_a_missing_outline_fails() -> None:
    """Q456: the interim reports outline the new antigens (ae -new-1, width 6). af once drew none
    and passed every check, because no I7 recorded an outline. A map with its outlines dropped
    must FAIL; vaccines (their own mark) and points outside the frame are not compared; an I7
    with no width reads unmeasured, never a pass."""
    from af.report.compare.run import MapLimits, map_checks

    names = [_virus("PLACE", str(i)) for i in range(10)]
    ref = _doc([_pt(n, (float(i), float(i % 3))) for i, n in enumerate(names)])
    new = _doc([_pt(n, (float(i), float(i % 3))) for i, n in enumerate(names)])
    for doc in (ref, new):
        for p in doc["map"]["antigens"]:
            p["outline_width"] = 1.0
    for i in (1, 2, 3):
        ref["map"]["antigens"][i]["outline_width"] = 6.0  # the reference outlines three
    ref["map"]["antigens"][4]["outline_width"] = 3.0
    new["map"]["antigens"][4]["outline_width"] = 3.0  # one af outlines alike
    ref["map"]["antigens"][7]["vaccine"] = True  # a vaccine keeps its own mark's outline
    ref["map"]["antigens"][7]["outline_width"] = 2.0
    res = maps.compare(ref, new, "identity")
    outline = res["antigens"]["outline"]
    assert (outline["compared"], outline["differ"]) == (9, 3)
    assert (outline["ref_outlined"], outline["new_outlined"]) == (4, 1)
    assert outline["widths"] == ["6 -> 1: 3"]
    assert len(res["antigens"]["outline_differ_keys"]) == 3
    assert res["antigens"]["outline_differ_keys"][0].endswith("(6 -> 1)")
    gated = {c["check"]: c for c in map_checks(res, MapLimits(outline_differences_max=0))}
    assert gated["outline widths differ"]["ok"] is False  # the perturbation fails
    for i in (1, 2, 3):
        new["map"]["antigens"][i]["outline_width"] = 6.0
    res = maps.compare(ref, new, "identity")
    gated = {c["check"]: c for c in map_checks(res, MapLimits(outline_differences_max=0))}
    assert gated["outline widths differ"]["ok"] is True
    for p in ref["map"]["antigens"]:  # a reference extracted before the field existed
        del p["outline_width"]
    res = maps.compare(ref, new, "identity")
    assert res["antigens"]["outline"] is None
    gated = {c["check"]: c for c in map_checks(res, MapLimits(outline_differences_max=0))}
    assert gated["outline widths differ"]["ok"] is None
    assert "no outline width" in gated["outline widths differ"]["not_tested"]


def test_the_map_table_has_a_heading_for_every_check_and_each_cell_under_its_own(
    tmp_path: Path,
) -> None:
    """7 Dec 2026: "outline widths differ" was made but not in MAP_CHECKS, so COMPARISON.md's map
    table had one heading fewer than cells and every value from the outline check on sat one
    column left, under the heading before it (the JSON was right). The checks are made in
    MAP_CHECKS' order, every heading has its cell, and a row that would shift is refused."""
    from af.report.compare.aggregate import CHECK_META
    from af.report.compare.run import MAP_CHECKS, markdown

    names = [_virus("PLACE", str(i)) for i in range(10)]
    ref = _doc([_pt(n, (float(i), float(i % 3))) for i, n in enumerate(names)])
    new = _doc([_pt(n, (float(i), float(i % 3))) for i, n in enumerate(names)])
    for doc in (ref, new):
        for p in doc["map"]["antigens"]:
            p["outline_width"] = 1.0
    for i in (1, 2, 3):
        ref["map"]["antigens"][i]["outline_width"] = 6.0  # 3 outline widths differ
    res = maps.compare(ref, new, "identity")
    checks = map_checks(res, MapLimits())
    assert tuple(c["check"] for c in checks) == MAP_CHECKS
    assert "outline widths differ" in CHECK_META  # the cross-round view knows it too
    row = {"slot": "map/x/all", "status": slot_status(checks), "checks": checks, "detail": res}
    limits = parse_config(
        {"adoption": {"status": "final", "adopted_by": "a reviewer",
                      "adopted": dt.date(2026, 9, 25)}},
        Limits, base_dir=tmp_path,
    )  # fmt: skip
    text = markdown({"report": "r", "built": "b"}, [row], "l.toml", "name", limits.adoption)
    lines = text.splitlines()
    header = next(line for line in lines if line.startswith("| Slot |"))
    body = next(line for line in lines if line.startswith("| map/x/all |"))
    headings = [h.strip() for h in header.strip("|").split("|")]
    cells = [c.strip() for c in body.strip("|").split("|")]
    assert len(cells) == len(headings)
    by_heading = dict(zip(headings, cells, strict=True))
    assert by_heading["outline widths differ"] == "3.000"
    stress = next(c for c in checks if c["check"] == "stress rel diff")
    assert by_heading["stress rel diff"] != "3.000"
    assert by_heading["stress rel diff"] in ("n/t", "UNMEASURED", f"{stress.get('value', 0):.3f}")

    row["checks"] = [c for c in checks if c["check"] != "outline widths differ"]
    with pytest.raises(ValueError, match="wrong headings"):
        markdown({"report": "r", "built": "b"}, [row], "l.toml", "name", limits.adoption)
