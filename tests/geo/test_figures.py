"""Report geo figures: one figure.{pdf,i7.json} per month, and the clade key as data."""

import dataclasses
import json
import re
import shutil
from pathlib import Path

import pytest

from af.geo.figures import clade_key, write_geo_figures
from af.geo.render import GeoRenderError, Look
from af.map.style import ColourRow, ColourScheme
from af.report.i7 import load_figure, validate

from .test_render import _coastline as coastline_file  # the renderer tests' invented shapefile


def _doc() -> dict:
    return {
        "subtype": "A(H3N2)",
        "periods": [
            {
                "period": "2021-01",
                "title": "January 2021",
                "locations": [
                    {
                        "name": "ALPHA",
                        "points": [
                            {"color": "#aa0000", "count": 2, "clade": "Clade R"},
                            {"color": "transparent", "count": 1},
                        ],
                    }
                ],
            },
            {"period": "2021-02", "title": "February 2021", "locations": []},
        ],
        "undated": 0,
        "no_location": [],
    }


def test_every_month_is_its_own_report_figure(tmp_path: Path) -> None:
    coastline = coastline_file(tmp_path)
    written = write_geo_figures(
        _doc(), "h3", lambda name: (10.0, 20.0), coastline, tmp_path / "figures",
        {"serology": "v-test"},
    )  # fmt: skip
    assert written.drawn == {"2021-01": 3, "2021-02": 0}
    for month in ("2021-01", "2021-02"):
        folder = tmp_path / "figures" / "geo" / "h3" / month / "af"
        i7 = json.loads((folder / "figure.i7.json").read_text())
        validate(i7)
        assert i7["kind"] == "geo" and i7["geo"]["month"] == month
        assert i7["provenance"]["serology"] == "v-test"
        assert i7["provenance"]["moved_inside_edge"] == {}  # counted every month, even at 0
        assert (folder / "figure.pdf").stat().st_size > 0


def test_the_figure_loads_from_a_relative_figures_root_and_after_the_folder_moves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The I7 names its PDF by name, so :func:`af.report.i7.load_figure` finds it wherever the
    figure folder is. A path built from ``figures`` would resolve only from the directory the
    build ran in (a relative ``--figures``), and a copied folder would point at the original.
    """
    monkeypatch.chdir(tmp_path)
    coastline = coastline_file(tmp_path)
    write_geo_figures(
        _doc(), "h3", lambda name: (10.0, 20.0), coastline, Path("figures"),
        {"serology": "v-test"},
    )  # fmt: skip
    i7 = tmp_path / "figures" / "geo" / "h3" / "2021-01" / "af" / "figure.i7.json"
    assert json.loads(i7.read_text())["figure"]["pdf"] == "figure.pdf"
    monkeypatch.chdir(tmp_path.parent)  # the build's own directory is no longer the current one
    assert load_figure(i7).pdf == (i7.parent / "figure.pdf").resolve()
    moved = tmp_path / "elsewhere"
    shutil.copytree(tmp_path / "figures", moved)
    assert load_figure(moved / "geo/h3/2021-01/af/figure.i7.json").pdf.parent == moved.resolve() / (
        "geo/h3/2021-01/af"
    )


def test_each_figure_says_how_much_of_it_neighbours_cover(tmp_path: Path) -> None:
    """Q280: the dots a neighbouring location's dots are drawn over are in the figure's own
    provenance, as the unplaceable and edge-moved ones are, and at 0 as well as above it."""
    doc = _doc()
    doc["periods"][0]["locations"].append(
        {"name": "BETA", "points": [{"color": "#00aa00", "count": 1, "clade": "Clade S"}]}
    )
    places = {"ALPHA": (10.0, 20.0), "BETA": (10.1, 20.0)}  # a quarter of a dot apart
    written = write_geo_figures(
        doc, "h3", places.get, coastline_file(tmp_path), tmp_path / "figures",
        {"serology": "v-test"},
    )  # fmt: skip
    hidden = written.hiding["2021-01"]
    assert (hidden.dots, hidden.mostly_covered, hidden.invisible_locations) == (4, 1, 0)
    folder = tmp_path / "figures" / "geo" / "h3" / "2021-01" / "af"
    i7 = json.loads((folder / "figure.i7.json").read_text())
    validate(i7)
    assert i7["provenance"]["hidden_by_neighbours"] == hidden.to_json()
    empty = tmp_path / "figures" / "geo" / "h3" / "2021-02" / "af" / "figure.i7.json"
    assert json.loads(empty.read_text())["provenance"]["hidden_by_neighbours"]["dots"] == 0


def test_the_clade_key_lists_every_scheme_entry_with_its_dots() -> None:
    scheme = ColourScheme(
        "h3 test",
        (
            ColourRow("Clade R", "#aa0000", frozenset({"R"})),
            ColourRow("Clade S", "#00aa00", frozenset({"S"})),
        ),
    )
    key = clade_key(_doc(), [scheme])
    assert key["months"] == ["2021-01", "2021-02"]
    assert [(e["legend"], e["window"]) for e in key["entries"]] == [("Clade R", 2), ("Clade S", 0)]
    assert key["entries"][0]["per_month"] == {"2021-01": 2}
    assert key["uncoloured"] == {"per_month": {"2021-01": 1}, "window": 1}
    with pytest.raises(ValueError, match="not in the scheme"):
        clade_key(_doc(), [ColourScheme("h3 empty", ())])


def test_unpainted_dots_get_the_warning_in_the_figure_and_the_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each month's figure carries its unpainted dots and the one warning sentence (geo's unit
    is the virus); the key totals them over the window. A month with none carries nothing."""
    from af.geo.colours import unpainted_warning

    doc = _doc()
    doc["periods"][0]["unpainted"] = [
        {"clade": "Q.1", "tree_clades": {"Q.1.2": 1}, "points": 1, "preparations": 2}
    ]
    doc["periods"][1]["unpainted"] = []
    coastline = coastline_file(tmp_path)
    with pytest.raises(ValueError, match="no scheme"):
        write_geo_figures(doc, "h3", lambda _: (0.0, 0.0), coastline, tmp_path / "f", {})
    write_geo_figures(
        doc, "h3", lambda _: (0.0, 0.0), coastline, tmp_path / "f", {}, scheme="h3 test"
    )  # fmt: skip
    sentence = unpainted_warning(1, "Q.1", {"Q.1.2": 1}, "h3 test", unit=("virus", "viruses"))
    assert sentence.startswith("WARNING: 1 virus is not painted")
    folder = tmp_path / "f" / "geo" / "h3"
    january = json.loads((folder / "2021-01" / "af" / "figure.i7.json").read_text())
    validate(january)
    assert january["provenance"]["decisions"]["unpainted_clades"] == [
        {"clade": "Q.1", "tree_clades": {"Q.1.2": 1}, "points": 1, "preparations": 2,
         "scheme": "h3 test", "warning": sentence}
    ]  # fmt: skip
    february = json.loads((folder / "2021-02" / "af" / "figure.i7.json").read_text())
    assert "decisions" not in february["provenance"]
    assert sentence in capsys.readouterr().out
    scheme = ColourScheme("h3 test", (ColourRow("Clade R", "#aa0000", frozenset({"R"})),))
    assert clade_key(doc, [scheme])["unpainted_clades"] == [
        {"clade": "Q.1", "tree_clades": {"Q.1.2": 1}, "points": 1, "preparations": 2,
         "per_month": {"2021-01": 1}, "scheme": "h3 test", "warning": sentence}
    ]  # fmt: skip
    assert clade_key(_doc(), [scheme])["unpainted_clades"] == []


def _gap_doc(dots: int, gaps: list[dict]) -> dict:
    doc = _doc()
    doc["periods"][0]["locations"] = [
        {"name": "ALPHA", "points": [{"color": "transparent", "count": dots}]}
    ]
    doc["periods"][0]["scheme_gaps"] = gaps
    return doc


def _page_gaps(doc: dict, tmp_path: Path, month: str, **kw) -> dict:
    write_geo_figures(doc, "h3", kw.pop("at", lambda _: (0.0, 0.0)), coastline_file(tmp_path),
                      tmp_path / "f", {}, scheme="h3 test")  # fmt: skip
    i7 = tmp_path / "f" / "geo" / "h3" / month / "af" / "figure.i7.json"
    page = json.loads(i7.read_text())
    validate(page)
    return page["provenance"]["clades_not_in_scheme"]


def test_warned_above_one_percent_of_the_dots_drawn_on_the_month_page(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Q408; 00, 2 Dec 2026: the share is of the dots on that month page, one per virus."""
    doc = _gap_doc(99, [{"clade": "Q.2", "location": "ALPHA", "points": 2}])  # 2.0%
    got = _page_gaps(doc, tmp_path, "2021-01")
    assert got["unit"] == "viruses drawn on this month page"
    assert (got["drawn"], got["gap"], got["warned_clades"]) == (99, 2, 1)
    sentence = (
        "WARNING: 2 viruses are not painted: colour scheme h3 test has no row for their clade, "
        "Q.2 (clades without a row: 2 of the 99 viruses drawn on this month page, 2.0%)."
    )
    assert [c["warning"] for c in got["clades"]] == [sentence]
    assert sentence in capsys.readouterr().out
    february = tmp_path / "f" / "geo" / "h3" / "2021-02" / "af" / "figure.i7.json"
    empty = json.loads(february.read_text())["provenance"]["clades_not_in_scheme"]
    assert (empty["drawn"], empty["gap"], empty["warned_clades"]) == (0, 0, 0)  # 0, not nothing


def test_only_counted_at_one_percent_or_less_of_the_dots_drawn_on_the_month_page(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    got = _page_gaps(
        _gap_doc(100, [{"clade": "Q.2", "location": "ALPHA", "points": 1}]), tmp_path, "2021-01"
    )
    assert (got["gap"], got["warned_clades"]) == (1, 0)
    assert got["clades"] == [{"clade": "Q.2", "points": 1, "warning": None}]
    assert "WARNING" not in capsys.readouterr().out


def test_a_location_the_page_could_not_place_is_in_neither_count(tmp_path: Path) -> None:
    doc = _gap_doc(100, [
        {"clade": "Q.2", "location": "ALPHA", "points": 1},
        {"clade": "Q.2", "location": "BETA", "points": 5},
    ])  # fmt: skip
    doc["periods"][0]["locations"].append(
        {"name": "BETA", "points": [{"color": "transparent", "count": 5}]}
    )
    got = _page_gaps(doc, tmp_path, "2021-01", at=lambda n: None if n == "BETA" else (0.0, 0.0))
    assert (got["drawn"], got["gap"], got["warned_clades"]) == (100, 1, 0)


def test_dots_painted_by_placement_get_their_flag_in_the_figure_and_the_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Q183 b: a month whose dots are painted by tree placement alone carries the flag's
    sentence (geo's unit is the virus) in its figure; the key totals them over the window."""
    from af.geo.colours import placement_warning

    doc = _doc()
    doc["periods"][0]["painted_by_placement"] = [
        {"tree_clades": {"R": 2}, "points": 2, "preparations": 3}
    ]
    doc["periods"][1]["painted_by_placement"] = []
    coastline = coastline_file(tmp_path)
    write_geo_figures(doc, "h3", lambda _: (0.0, 0.0), coastline, tmp_path / "f", {})
    sentence = placement_warning(2, {"R": 2}, unit=("virus", "viruses"))
    folder = tmp_path / "f" / "geo" / "h3"
    january = json.loads((folder / "2021-01" / "af" / "figure.i7.json").read_text())
    validate(january)
    assert january["provenance"]["decisions"]["painted_by_placement"] == [
        {"tree_clades": {"R": 2}, "points": 2, "preparations": 3, "warning": sentence}
    ]
    february = json.loads((folder / "2021-02" / "af" / "figure.i7.json").read_text())
    assert "decisions" not in february["provenance"]
    assert sentence in capsys.readouterr().out
    scheme = ColourScheme("h3 test", (ColourRow("Clade R", "#aa0000", frozenset({"R"})),))
    assert clade_key(doc, [scheme])["painted_by_placement"] == [
        {"tree_clades": {"R": 2}, "points": 2, "preparations": 3,
         "per_month": {"2021-01": 2}, "warning": sentence}
    ]  # fmt: skip
    assert clade_key(_doc(), [scheme])["painted_by_placement"] == []


def test_uncoloured_classes_are_drawn_and_keyed_apart(tmp_path: Path) -> None:
    """Sarah, Q215: "mark unsequenced & clade not defined on different lines". Each uncoloured
    point carries its class with the fill and ring it is drawn in, the PDF draws them so, and the
    key lists the classes in print order with the same swatches (11-reports checks one against
    the other); a supported clade the scheme lacks is listed only when drawn."""
    import matplotlib

    doc = _doc()
    doc["periods"][0]["locations"][0]["points"] = [
        {"color": "#aa0000", "count": 2, "clade": "Clade R"},
        {"color": "transparent", "count": 3, "uncoloured": "not_sequenced"},
        {"color": "transparent", "count": 1, "uncoloured": "clade_not_defined"},
    ]
    doc["periods"][0]["clade_not_defined"] = {"not_observable": 1}  # why, from the records
    look = Look(uncoloured_edge_width=0.5, clade_not_defined_edge="#404040")
    with matplotlib.rc_context({"pdf.compression": 0}):
        write_geo_figures(
            doc, "h3", lambda name: (10.0, 20.0), coastline_file(tmp_path), tmp_path / "figures",
            {}, look=look,
        )  # fmt: skip
    folder = tmp_path / "figures" / "geo" / "h3" / "2021-01" / "af"
    points = json.loads((folder / "figure.i7.json").read_text())["geo"]["locations"][0]["points"]
    assert points[1:] == [  # packing order, AD's (Q620): the ring with no fill outermost
        {"color": "#ffffff", "count": 1, "uncoloured": "clade_not_defined",
         "edge": "#404040", "edge_width": 0.6},
        {"color": "transparent", "count": 3, "uncoloured": "not_sequenced",
         "edge": "#a0a0a0", "edge_width": 0.5},
    ]  # fmt: skip
    pdf = (folder / "figure.pdf").read_bytes()
    assert re.search(rb"\s0\.25098\d* G\s", pdf)  # the #404040 ring (a grey: one value)
    assert re.search(rb"\s0\.62745\d* G\s", pdf)  # the #a0a0a0 ring
    scheme = ColourScheme("h3 test", (ColourRow("Clade R", "#aa0000", frozenset({"R"})),))
    key = clade_key(doc, [scheme], look)
    assert key["uncoloured_classes"] == [
        {"class": "not_sequenced", "fill": "transparent", "edge": "#a0a0a0", "edge_width": 0.5,
         "per_month": {"2021-01": 3}, "window": 3},
        {"class": "clade_not_defined", "fill": "#ffffff", "edge": "#404040", "edge_width": 0.6,
         "per_month": {"2021-01": 1}, "window": 1, "states": {"not_observable": 1}},
    ]  # fmt: skip
    assert key["uncoloured"]["window"] == 4  # the total, as before
    doc["periods"][0]["locations"][0]["points"].append(
        {"color": "transparent", "count": 2, "uncoloured": "clade_not_in_scheme"}
    )
    classes = clade_key(doc, [scheme], look)["uncoloured_classes"]
    assert [(c["class"], c["window"]) for c in classes] == [
        ("not_sequenced", 3), ("clade_not_defined", 1), ("clade_not_in_scheme", 2)
    ]  # fmt: skip
    assert classes[2]["fill"] == "#ffffff"  # drawn as a clade not defined, keyed apart


def test_unplaced_dots_are_reported_and_an_empty_month_is_still_a_figure(tmp_path: Path) -> None:
    """Moved from the renderer's own per-subtype drawing, which is gone: the pages are drawn
    once, here. A location without coordinates is not drawn and is counted, never dropped."""
    doc = _doc()
    doc["periods"][0]["locations"].append(
        {"name": "NOWHERE", "points": [{"color": "transparent", "count": 4}]}
    )
    places = {"ALPHA": (5.0, 5.0)}
    written = write_geo_figures(
        doc, "h3", places.get, coastline_file(tmp_path), tmp_path / "figures", {"serology": "v"}
    )
    assert written.drawn == {"2021-01": 3, "2021-02": 0}  # an empty month is still a map
    assert written.no_coordinates == {"NOWHERE": 4}
    pdfs = [f for f in written.files if f.suffix == ".pdf"]
    assert len(pdfs) == 2 and all(f.read_bytes().startswith(b"%PDF") for f in pdfs)


def test_a_missing_coastline_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(GeoRenderError, match="not found"):
        write_geo_figures(
            _doc(), "h3", lambda name: (1.0, 2.0), tmp_path / "missing.shp",
            tmp_path / "figures", {"serology": "v"},
        )  # fmt: skip


def _drawn_doc(points: list[dict]) -> dict:
    doc = _doc()
    doc["periods"][0]["locations"] = [{"name": "ALPHA", "points": points}]
    return doc


TWO_FILLS = ColourScheme(
    "shipped",
    (
        ColourRow("Clade R", "#aa0000", frozenset({"Clade R"})),
        ColourRow("Clade R", "#bb0000", frozenset({"Clade R"})),
    ),
)


def test_the_key_shows_the_colours_drawn() -> None:
    """Sarah, 9 Dec 2026: "key should show the colors drawn". A label drawn in one fill keys
    that fill; drawn in two, it keys both; undrawn, its first row's."""
    drawn_second = clade_key(
        _drawn_doc([{"color": "#bb0000", "count": 2, "clade": "Clade R"}]), [TWO_FILLS]
    )
    assert [(e["legend"], e["colour"], e["window"]) for e in drawn_second["entries"]] == [
        ("Clade R", "#bb0000", 2)
    ]
    both = clade_key(
        _drawn_doc(
            [
                {"color": "#aa0000", "count": 1, "clade": "Clade R"},
                {"color": "#bb0000", "count": 3, "clade": "Clade R"},
            ]
        ),
        [TWO_FILLS],
    )
    assert [(e["colour"], e["window"]) for e in both["entries"]] == [
        ("#aa0000", 1),
        ("#bb0000", 3),
    ]
    undrawn = clade_key(_drawn_doc([]), [TWO_FILLS])
    assert [(e["colour"], e["window"]) for e in undrawn["entries"]] == [("#aa0000", 0)]


def test_a_colour_the_key_cannot_show_is_refused() -> None:
    """A dot in a fill no row of its label has, or a catch-all dot with no key row, would be
    a colour the key does not show."""
    with pytest.raises(ValueError, match="fill no row of their label has"):
        clade_key(_drawn_doc([{"color": "#cc0000", "count": 1, "clade": "Clade R"}]), [TWO_FILLS])
    with pytest.raises(ValueError, match="catch-all row, which has no key row"):
        clade_key(_drawn_doc([{"color": "#ffff80", "count": 1, "catch_all": True}]), [TWO_FILLS])


def test_an_unkeyed_catch_all_is_counted_per_month_and_nowhere_else() -> None:
    """Q618: a look that leaves the catch-all unkeyed lists its dots by fill with a count for
    every month's figure (0 included); they join no key row and no uncoloured count."""
    look = dataclasses.replace(Look(), catch_all_unkeyed=True)
    doc = _drawn_doc([{"color": "#ffff80", "count": 2, "catch_all": True},
                      {"color": "#aa0000", "count": 1, "clade": "Clade R"}])  # fmt: skip
    key = clade_key(doc, [TWO_FILLS], look)
    assert key["catch_all_unkeyed"] == [
        {"colour": "#ffff80", "per_month": {"2021-01": 2, "2021-02": 0}, "window": 2}
    ]
    assert [(e["colour"], e["window"]) for e in key["entries"]] == [("#aa0000", 1)]
    assert key["uncoloured"]["window"] == 0
    assert "catch_all_unkeyed" not in clade_key(_drawn_doc([]), [TWO_FILLS])
    with pytest.raises(ValueError, match="catch_all_unkeyed is set and no dot is drawn"):
        clade_key(_drawn_doc([]), [TWO_FILLS], look)
