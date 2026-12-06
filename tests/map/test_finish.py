"""Style + frame + labels + PDF + I7 on a synthetic map (needs matplotlib)."""

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from af.map.labels import label_text, place_labels
from af.map.style import ColourRow, ColourScheme, PointIn, PointKind, Window, style_points
from af.map.viewport import Box

pytest.importorskip("matplotlib")

from af.map.finish import finish_map, shared_frame  # noqa: E402

SCHEME = ColourScheme(
    "test-scheme",
    (
        ColourRow("group A", "#1f77b4", frozenset({"A"})),
        ColourRow("group A sub", "#ff7f0e", frozenset({"A", "a1"})),
        ColourRow("group B", "#2ca02c", frozenset({"B"})),
    ),
)
SINCE = dt.date(2025, 9, 1)


def synthetic_points(seed: int = 2) -> list[PointIn]:
    rng = np.random.default_rng(seed)
    pts = []
    for i in range(120):
        group = ["A"] if i % 3 else ["A", "a1"]
        if i >= 80:
            group = ["B"]
        xy = rng.normal(size=2) * 2 + ([4.0, 0.0] if i >= 80 else [0.0, 0.0])
        date = dt.date(2024, 1, 1) + dt.timedelta(days=int(i * 6))
        pts.append(
            PointIn(
                id=f"ag{i}",
                name=f"ag{i}",
                kind="antigen",
                xy=(float(xy[0]), float(xy[1])),
                labels=frozenset(group),
                date=date,
                passage_class="egg" if i % 7 == 0 else "cell",
                sequenced=True,
            )
        )
    pts.append(PointIn("ag-noxy", "ag-noxy", "antigen", None, frozenset({"A"})))
    # sequenced, but carries only a label the scheme has no row for: must be counted
    pts.append(
        PointIn(
            "ag-new", "ag-new", "antigen", (0.5, 0.5), frozenset({"C"}),
            date=dt.date(2026, 1, 1), sequenced=True,
        )
    )  # fmt: skip
    # a reference antigen with no colour, in the window: drawn open, as kateri drew it
    pts.append(
        PointIn("ag-ref", "ag-ref", "antigen", (0.6, 0.6), date=dt.date(2026, 1, 1), reference=True)
    )
    pts.append(PointIn("ag-noseq", "ag-noseq", "antigen", (0.4, 0.4)))
    pts.append(
        PointIn("ag-hidden", "ag-hidden", "antigen", (0.0, 0.0), frozenset({"A"}), hide="rule-1")
    )
    for j in range(6):
        pts.append(PointIn(f"sr{j}", f"sr{j}", "serum", (float(j) - 2, 1.0), serum_id=f"S{j}"))
    return pts


def test_style_paints_last_matching_row_and_greys_old() -> None:
    scene = style_points(synthetic_points(), SCHEME, Window("12m", SINCE), title="t")
    by_id = {p.id: p for p in scene.points}
    assert by_id["ag0"].legend == "group A sub"  # last matching row wins
    assert by_id["ag1"].legend == "group A"
    assert by_id["ag0"].greyed  # 2024-01-01 is before the window
    assert not by_id["ag119"].greyed
    assert by_id["ag-noxy"].hidden_reason == "no_coordinates"
    assert by_id["ag-hidden"].hidden_reason == "override:rule-1"
    assert [t for t, _, _ in scene.legend] == ["group B", "group A sub", "group A"]  # last first
    assert sum(n for _, _, n in scene.legend) == 120  # painted: shown antigens, each counted once
    assert scene.sequenced_unpainted == 1
    matched = style_points(
        synthetic_points(), SCHEME, Window("12m", SINCE), title="t", legend_counts="matched"
    )
    assert {t: n for t, _, n in matched.legend}["group A"] == 80  # includes the painted-over sub


def test_a_marked_vaccine_keeps_its_colour_and_other_preparations_follow_the_window() -> None:
    pts = synthetic_points()
    scene = style_points(pts, SCHEME, Window("12m", SINCE), title="t", vaccines={"ag0": "Te/24"})
    by_id = {p.id: p for p in scene.points}
    # ag0 is dated before the window: as the picked vaccine it keeps its clade colour (Q220)
    assert not by_id["ag0"].greyed and by_id["ag0"].colour == "#ff7f0e"
    assert by_id["ag3"].greyed  # an unmarked antigen of the same date follows the window
    plain = style_points(pts, SCHEME, Window("12m", SINCE), title="t")
    assert {p.id for p in plain.points if p.greyed} - {p.id for p in scene.points if p.greyed} == {
        "ag0"
    }
    every = style_points(pts, SCHEME, Window("all", None), title="t", vaccines={"ag0": "Te/24"})
    assert {p.id: p.colour for p in every.points}["ag0"] == by_id["ag0"].colour  # as in "all"


def strain(prefix: str, place: str) -> str:
    """Invented strain names, generated rather than written out (see tools/WHO-DATA-GATE.md)."""
    return "/".join((prefix, place, "5", "2021"))


def test_label_text_rule() -> None:
    assert label_text(strain("A(H3N2)", "SOMEPLACE"), "cell", "", {}) == "So/21-cell"
    assert label_text(strain("B", "TWO WORDS"), "egg", "", {}) == "TW/21-egg"
    assert label_text(strain("A(H1N1)", "SOMEPLACE"), "egg", "", {"SOMEPLACE": "SP"}) == "SP/21-egg"
    assert label_text(strain("A(H3N2)", "SOMEPLACE"), "reassortant", "XR-1", {}) == "So/21-XR-1"
    # the round's build passes a reassortant vaccine's passage word as egg (style 08-27)
    assert label_text(strain("A(H3N2)", "SOMEPLACE"), "egg", "XR-1", {}) == "So/21-egg"


def test_labels_avoid_furniture_and_each_other() -> None:
    anchors = np.array([[0.5, 0.5], [0.51, 0.5], [0.1, 0.64]])  # last one just above the legend
    legend = Box("legend", 0.0, 0.7, 0.3, 1.0)
    placed = place_labels(anchors, ["AAA/21-cell"] * 3, np.zeros((0, 2)), [legend])
    assert all(p.overlaps == 0 for p in placed)


def test_labels_keep_a_gap_between_them() -> None:
    # Two marks one above the other: without a gap the second label may sit edge to edge on the
    # first (touching counts as clear); with one, every pair of label boxes is at least that far
    # apart in x or in y.
    anchors = np.array([[0.5, 0.5], [0.5, 0.53]])
    gap = 2.0 / 800
    placed = place_labels(anchors, ["AAA/21-cell", "BBB/22-egg"], np.zeros((0, 2)), [], gap=gap)
    (a, b) = (p.box for p in placed)
    apart = max(b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3])
    assert apart >= gap - 1e-12
    assert all(p.overlaps == 0 for p in placed)


def test_finish_map_writes_pdf_and_matching_i7(tmp_path: Path) -> None:
    out = tmp_path / "map" / "figure.pdf"
    result = finish_map(
        synthetic_points(),
        chart="synthetic",
        scheme=SCHEME,
        window=Window("12m", SINCE),
        title="Synthetic by group",
        frame_size=14.0,
        must_show_since=SINCE,
        vaccine_labels={"ag100": "Te/25-cell"},
        out_pdf=out,
        created=dt.datetime(2026, 9, 25, 12, 0, tzinfo=dt.UTC),
        provenance={"inputs": {"chain": {"name": "synthetic", "sha256": "0" * 64}}},
        flags=["189R move refused: 4.499 u > cap 4.0 u"],
    )
    assert result.recent_hidden == 0
    doc = json.loads(result.i7.read_text())
    assert doc["figure"]["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert doc["kind"] == "map" and doc["i7_version"] == 1
    assert doc["map"]["y_axis"] == "up"  # point xy are y-up displayed coordinates (Q105)
    assert len(doc["map"]["antigens"]) == 125 and len(doc["map"]["sera"]) == 6  # complete list
    assert doc["map"]["colour_coverage"] == {
        "shown_antigens": 123,
        "sequenced": 121,
        "painted": 120,
        "sequenced_unpainted": 1,
        "unsequenced": 2,
        "vaccines_recoloured_from_cell": 0,
        "vaccines_without_cell_preparation": [],  # ag100 IS the cell preparation
    }
    hidden = [a for a in doc["map"]["antigens"] if not a["shown"]]
    assert {a["hidden_reason"] for a in hidden} == {"no_coordinates", "override:rule-1"}
    assert all(a["colour"] for a in doc["map"]["antigens"])  # never null
    assert {s["colour"] for s in doc["map"]["sera"]} == {"transparent"}
    by_id = {a["id"]: a for a in doc["map"]["antigens"]}
    assert not by_id["ag-new"]["greyed"]  # unpainted, in the window: base grey
    assert by_id["ag-new"]["colour"] == "#cccccc"  # the lighter grey: no colour at all
    assert by_id["ag-ref"]["colour"] == "transparent"  # an unpainted reference: an open ring
    assert by_id["ag0"]["greyed"] and by_id["ag0"]["colour"] == "#bebebe"  # the window's grey
    assert doc["map"]["flags"] == ["189R move refused: 4.499 u > cap 4.0 u"]
    vac = [a for a in doc["map"]["antigens"] if a["vaccine"]]
    # a marked vaccine dated before the window keeps its own colour and its label (Q220)
    assert vac[0]["label"] == "Te/25-cell" and not vac[0]["greyed"]
    assert vac[0]["colour"] == "#2ca02c"


def test_i7_refuses_naive_timestamp(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="time zone"):
        finish_map(
            synthetic_points(),
            chart="synthetic",
            scheme=SCHEME,
            window=Window("all", None),
            title="t",
            frame_size=14.0,
            must_show_since=SINCE,
            vaccine_labels={},
            out_pdf=tmp_path / "f.pdf",
            created=dt.datetime(2026, 9, 25, 12, 0),
            provenance={"inputs": {"chain": {"sha256": "0" * 64}}},
        )


def test_vaccines_to_label_most_specific_list_wins() -> None:
    from af.map.labels import LabelRule, vaccines_to_label
    from af.map.vaccines import VaccineMark, VaccineRow

    names = ["/".join((p, "1", "2020")) for p in ("ALPHA", "BETA", "GAMMA")]
    marks = [
        VaccineMark(VaccineRow(n, None, "2020"), "cell", i, 1, "rule") for i, n in enumerate(names)
    ]
    assert vaccines_to_label(marks, subtype_list=None, lab_list=None) == marks
    sub = [LabelRule(names[0], "any"), LabelRule(names[1], "cell")]
    assert [m.antigen for m in vaccines_to_label(marks, subtype_list=sub, lab_list=None)] == [0, 1]
    lab = [LabelRule(names[2], "any")]
    assert [m.antigen for m in vaccines_to_label(marks, subtype_list=sub, lab_list=lab)] == [2]
    with pytest.raises(ValueError, match="matches no marked vaccine"):
        vaccines_to_label(marks, subtype_list=[LabelRule(names[0], "egg")], lab_list=None)


def test_provenance_needs_hashes(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="sha256"):
        finish_map(
            synthetic_points(),
            chart="synthetic",
            scheme=SCHEME,
            window=Window("all", None),
            title="t",
            frame_size=14.0,
            must_show_since=SINCE,
            vaccine_labels={},
            out_pdf=tmp_path / "f.pdf",
            created=dt.datetime(2026, 9, 25, 12, 0, tzinfo=dt.UTC),
            provenance={"inputs": {"chain": {"name": "no hash"}}},
        )


def test_vaccine_takes_its_cell_preparations_colour() -> None:
    """Sarah, 25 Sep 2026: a vaccine is coloured by its cell preparation; the egg one follows it
    even when egg-adaptation puts it in another clade."""
    vac = strain("A(H3N2)", "VACVILLE")
    lone = strain("A(H3N2)", "EGGONLY")
    pts = [
        PointIn("cell", vac, "antigen", (0.0, 0.0), frozenset({"A"}), passage_class="cell"),
        PointIn("egg", vac, "antigen", (1.0, 0.0), frozenset({"B"}), passage_class="egg"),
        PointIn("reass", vac, "antigen", (2.0, 0.0), frozenset({"B"}), passage_class="reassortant"),
        PointIn("solo", lone, "antigen", (3.0, 0.0), frozenset({"B"}), passage_class="egg"),
        PointIn("other", strain("A(H3N2)", "BYSTANDER"), "antigen", (4.0, 0.0), frozenset({"B"})),
    ]
    labels = {"cell": "Va/20-cell", "egg": "Va/20-egg", "reass": "Va/20-X", "solo": "Eg/20-egg"}
    scene = style_points(pts, SCHEME, Window("all", None), title="t", vaccines=labels)
    by = {p.id: p for p in scene.points}
    assert by["cell"].colour == SCHEME.rows[0].colour  # group A
    assert by["egg"].colour == by["cell"].colour  # follows its cell preparation
    assert by["reass"].colour == by["cell"].colour
    assert by["solo"].colour == SCHEME.rows[2].colour  # no cell counterpart: keeps group B
    assert by["other"].colour == SCHEME.rows[2].colour  # not a vaccine: untouched
    assert scene.vaccines_recoloured == 2
    assert scene.vaccines_without_cell == ["solo"]
    # the legend counts each shown antigen under the colour it is DRAWN in
    counts = {t: n for t, _, n in scene.legend}
    assert counts["group A"] == 3 and counts["group B"] == 2


def test_a_figure_in_another_style_records_it_in_its_i7(tmp_path: Path) -> None:
    """Every opt-in that changes the drawing is in the I7; a report map writes none of them."""
    import dataclasses

    from af.map.render import DEFAULT_LOOK, PointStyle

    def finish(out: Path, **style: Any) -> dict[str, Any]:
        result = finish_map(
            synthetic_points(),
            chart="synthetic",
            scheme=SCHEME,
            window=Window("12m", SINCE),
            title="Synthetic by group",
            frame_size=14.0,
            must_show_since=SINCE,
            vaccine_labels={},
            out_pdf=out,
            created=dt.datetime(2026, 9, 25, 12, 0, tzinfo=dt.UTC),
            provenance={"inputs": {"chain": {"name": "synthetic", "sha256": "0" * 64}}},
            **style,
        )
        return json.loads(result.i7.read_text())

    report = finish(tmp_path / "report" / "figure.pdf")
    assert "look" not in report["map"]
    assert not any("style" in p for p in report["map"]["antigens"] + report["map"]["sera"])
    styled = finish(
        tmp_path / "styled" / "figure.pdf",
        look=dataclasses.replace(DEFAULT_LOOK, alpha=0.8, grid_colour="#e5e5e5"),
        styles={"ag0": PointStyle(alpha=0.2), "sr0": PointStyle(outline="#ff0000")},
    )
    assert styled["map"]["look"] == {"alpha": 0.8, "grid_colour": "#e5e5e5"}
    by_id = {p["id"]: p for p in styled["map"]["antigens"] + styled["map"]["sera"]}
    assert by_id["ag0"]["style"] == {"alpha": 0.2}
    assert by_id["sr0"]["style"] == {"outline": "#ff0000"}
    assert "style" not in by_id["ag1"]
    # every antigen records the outline width drawn, 1 unless its style sets one (Q456)
    assert {p["outline_width"] for p in report["map"]["antigens"]} == {1.0}
    assert all("outline_width" not in p for p in report["map"]["sera"])
    outlined = finish(
        tmp_path / "outlined" / "figure.pdf",
        styles={"ag0": PointStyle(outline="black", outline_width=6.0, raise_rank=0)},
    )
    widths = {p["id"]: p["outline_width"] for p in outlined["map"]["antigens"]}
    assert widths["ag0"] == 6.0 and widths["ag1"] == 1.0


def test_a_maps_windows_share_one_frame(tmp_path: Path) -> None:
    windows = [(Window("all", None), "Synthetic"), (Window("12m", SINCE), "Synthetic (since)")]
    common = dict(scheme=SCHEME, frame_size=14.0, must_show_since=SINCE, vaccine_labels={})
    frame = shared_frame(synthetic_points(), windows=windows, **common)  # type: ignore[arg-type]
    viewports = []
    for window, title in windows:
        result = finish_map(
            synthetic_points(),
            chart="synthetic",
            window=window,
            title=title,
            out_pdf=tmp_path / window.name / "figure.pdf",
            created=dt.datetime(2026, 9, 25, 12, 0, tzinfo=dt.UTC),
            provenance={"inputs": {"chain": {"name": "synthetic", "sha256": "0" * 64}}},
            frame=frame,
            **common,  # type: ignore[arg-type]
        )
        assert result.frame.frame == frame and result.recent_hidden == 0
        viewports.append(json.loads(result.i7.read_text())["map"]["viewport"])
    assert viewports[0] == viewports[1] == [frame.x, frame.y, 14.0, 14.0]


def test_the_newest_windows_page_frames_first_whatever_the_order_given() -> None:
    """Recent antigens in the middle, old ones on the left, sera on the right; an 8-unit frame
    holds the recent ones and one side. On the all page the old antigens are in the window and
    outrank the sera; on the 12m and 6m pages they are greyed and the sera outrank them. The
    newest window's page decides, so the sera are in, however the round lists its windows."""

    def at(i: str, kind: PointKind, x: float, date: dt.date | None) -> PointIn:
        return PointIn(i, i, kind, (x, 3.0), frozenset({"A"}) if kind == "antigen" else frozenset(),
                       date=date, sequenced=kind == "antigen")  # fmt: skip

    new, old = dt.date(2026, 5, 1), dt.date(2020, 1, 1)
    points = [at("ag0", "antigen", 4.0, new), at("ag1", "antigen", 6.0, new)]
    points += [at(f"ag{i}", "antigen", -1.0 - 0.3 * i, old) for i in (2, 3, 4)]
    points += [at("sr0", "serum", 11.0, None), at("sr1", "serum", 11.3, None)]
    common = dict(scheme=SCHEME, frame_size=8.0, must_show_since=SINCE, vaccine_labels={})
    six = (Window("6m", dt.date(2026, 3, 1)), "6m")
    twelve = (Window("12m", SINCE), "12m")
    every = (Window("all", None), "all")
    frames = {
        shared_frame(points, windows=order, **common)  # type: ignore[arg-type]
        for order in ([every, twelve, six], [six, twelve, every], [twelve, every, six])
    }
    assert len(frames) == 1
    frame = frames.pop()
    assert frame.x > -1.0 and frame.x + frame.size > 11.3  # the sera in, the old antigens out
