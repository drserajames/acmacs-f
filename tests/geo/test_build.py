"""af.geo.build's figures are report figures: af.report.build takes them as they are written."""

from __future__ import annotations

import datetime as dt
import json
import types
from pathlib import Path
from typing import Any

import pytest

from af.clades.snapshot import CladeTablesSource
from af.geo import build as geo_build
from af.geo.dots import GeoDots
from af.geo.places import NamedPlaces
from af.geo.records import DotRule
from af.map.colouring import StoreColours
from af.map.style import ColourRow, ColourScheme
from af.report import build as report_build
from af.report.config import load
from af.report.provenance import ProvenanceError
from af.serology.outputs import OutputsReport
from af.store import Provenance, Store, StoreRef, read_manifest
from af.util.artefacts import sha256_path
from af.util.config import ConfigError
from af.util.fonts import load_fonts

from ..report.rounds import pinned_round
from ..util.test_fonts import bundled, fonts_toml  # matplotlib's own fonts stand in for af's
from .test_render import _coastline as coastline_file  # the renderer tests' invented shapefile

T0 = dt.datetime(2026, 9, 1, 12, tzinfo=dt.UTC)
CONFIG = """
[report]
id = "geo-report"
kind = "monthly"
title = "Test"
centre = "Lab X"
period = { first = "2021-01", last = "2021-02" }
data_cutoff = 2021-02-28

[figures]
allow_placeholders = false

[[sections]]
kind = "geo"
title = "Geo"
slots = ["geo/h3"]
grid = [1, 2]
"""

# never resolved here: StoreColours is a stand-in in these tests
TABLES = CladeTablesSource(snapshot=Path("clade-tables-unused"))


def _publish(
    store: Store, kind: str, dataset: str, inputs: tuple[StoreRef, ...] = (), text: str = "v1"
) -> StoreRef:
    with store.build(kind, dataset) as version:
        (version.path / "data.txt").write_text(f"{kind} {dataset} {text}")
        return version.publish(Provenance("test", inputs, {}, T0, T0))


def _doc() -> dict[str, Any]:
    point = {"color": "#aa0000", "count": 1, "clade": "Clade R"}
    return {
        "subtype": "A(H3N2)",
        "periods": [
            {"period": "2021-01", "title": "January 2021",
             "locations": [{"name": "ALPHA", "points": [point]}], "unpainted": []},
            {"period": "2021-02", "title": "February 2021", "locations": [], "unpainted": []},
        ],
        "undated": 0,
        "no_location": [],
    }  # fmt: skip


H3_LOOK = """
[geo.h3]
packing = "ae-rings"
coloured_edge = "none"
coloured_edge_width = 0
uncoloured_edge_width = 0.5
clade_not_defined_fill = "#ffffff"
clade_not_defined_edge = "#606060"
clade_not_defined_edge_width = 0.6
"""


def _style(tmp_path: Path, tables: str = H3_LOOK, fonts: str | None = None) -> Path:
    """The round's figure-style file: its fonts and the geo looks (an empty [geo] for no
    slots)."""
    path = tmp_path / "figures.toml"
    path.write_text((fonts_toml() if fonts is None else fonts) + (tables or "[geo]\n"))
    return path


def _geo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cutoff: dt.date | None = None,
    allow_empty: tuple[str, ...] = (),
    doc: dict[str, Any] | None = None,
    seen: dict[str, Any] | None = None,
    sequence_pin: Path | None = None,
    rules_read: list[tuple[Any, ...]] | None = None,
    signatures: Path | None = None,
    tables: str = H3_LOOK,
) -> tuple[Store, list[StoreRef], Path]:
    """Run build_geo over a test store, its reads stood in for: serology, h3 sequences and the
    h3 clades labelled from them, as StoreColours' join would have read them."""
    store = Store.create(tmp_path / "store")
    serology = _publish(store, "serology", "all")
    sequences = _publish(store, "sequences", "h3")
    clades = _publish(store, "clades", "h3", (sequences,))
    colours = object.__new__(StoreColours)  # the join's reads only: no clones or user tables
    colours.serology = serology
    colours.store_read = {}
    colours.links = types.SimpleNamespace(  # type: ignore[assignment]  # the refs only
        refs={"sequences": {"h3": sequences.to_json()}, "clades": [clades.to_json()]}
    )
    scheme = ColourScheme("h3 test", (ColourRow("Clade R", "#aa0000", frozenset({"R"})),))
    report = OutputsReport(
        serology=serology, geo_docs={"A(H3N2)": doc or _doc()}, coordinates=lambda _: (10.0, 20.0),
        colour_schemes={"h3": scheme},
        colour_provenance={"h3": {"datasets": ["h3"], "source": "store", "scheme": "h3 test",
                                  "user_tables": {"tables.py": "ab" * 32}, "coloured": {},
                                  "clade_tables": "acmacs-data@" + "c" * 40}},
    )  # fmt: skip
    monkeypatch.setattr(geo_build, "StoreColours", lambda *args, **kwargs: colours)
    monkeypatch.setattr(
        geo_build,
        "matching_rules",
        lambda *args: rules_read.append(args) if rules_read is not None else None,
    )

    def make(*args: Any, **kwargs: Any) -> OutputsReport:
        if seen is not None:
            seen.update(kwargs)
        return report

    monkeypatch.setattr(geo_build, "make_geo_and_stat", make)
    monkeypatch.setattr(geo_build, "load_fonts", lambda path: load_fonts(path, bundled))
    figures = tmp_path / "figures"
    geo_build.build_geo(
        store, tmp_path, tmp_path, TABLES, coastline_file(tmp_path),
        geo_build.Month(2021, 1), geo_build.Month(2021, 2), figures, tmp_path / "work",
        {"h3": "h3 test"}, {"A(H3N2)": "h3"}, _style(tmp_path, tables), created=T0, cutoff=cutoff,
        allow_empty=allow_empty, sequence_pin=sequence_pin, signatures=signatures,
    )  # fmt: skip
    return store, [serology, sequences, clades], figures


def test_the_rounds_dot_rule_reaches_the_dot_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q647: a round's ``[geo] dot_rule`` decides what a dot is; absent, one per virus."""
    seen: dict[str, Any] = {}
    _geo(tmp_path / "default", monkeypatch, seen=seen)
    assert seen["dot_rule"] is DotRule.VIRUS
    per_preparation = '[geo]\ndot_rule = "preparation"\n' + H3_LOOK
    _geo(tmp_path / "shipped", monkeypatch, seen=seen, tables=per_preparation)
    assert seen["dot_rule"] is DotRule.PREPARATION


def test_the_rounds_places_file_reaches_the_dot_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q655: a round's ``[geo] places`` is read before the store and handed to the count; absent,
    none (af's own location tables)."""
    seen: dict[str, Any] = {}
    _geo(tmp_path / "default", monkeypatch, seen=seen)
    assert seen["places"] is None
    own = tmp_path / "own"
    own.mkdir()
    (own / "geo-places.tsv").write_text("name\tlocation\tlatitude\tlongitude\nvirus-x\tX\t1\t2\n")
    _geo(own, monkeypatch, seen=seen, tables='[geo]\nplaces = "geo-places.tsv"\n' + H3_LOOK)
    assert isinstance(seen["places"], NamedPlaces)
    assert seen["places"].location == {"virus-x": "X"}


def test_the_rounds_dots_file_reaches_the_dot_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A round's ``[geo] dots`` is read before the store and handed to the count; absent, none."""
    seen: dict[str, Any] = {}
    _geo(tmp_path / "default", monkeypatch, seen=seen)
    assert seen["dots"] is None
    own = tmp_path / "own"
    own.mkdir()
    point = {"count": 2, "uncoloured": "not_sequenced"}
    doc = {"subtypes": {"A(H3N2)": {"periods": [{"period": "2021-01", "locations": [
        {"name": "X", "points": [point]}]}]}}, "coordinates": {"X": [2, 1]}}  # fmt: skip
    (own / "geo-dots.json").write_text(json.dumps(doc))
    _geo(own, monkeypatch, seen=seen, tables='[geo]\ndots = "geo-dots.json"\n' + H3_LOOK)
    assert isinstance(seen["dots"], GeoDots)
    assert sum(seen["dots"].dots.values()) == 2


def test_geo_figures_carry_created_and_the_store_versions_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """11-reports, 11 Oct: every report figure needs provenance.created (time-zoned) and
    provenance.store_refs (StoreRef JSON); without them the report refused every geo month."""
    _, refs, figures = _geo(tmp_path, monkeypatch)
    for month in ("2021-01", "2021-02"):
        i7 = json.loads((figures / "geo" / "h3" / month / "af" / "figure.i7.json").read_text())
        assert i7["provenance"]["created"] == T0.isoformat()
        # drawn with its slot's look from the figure-style file, both recorded (rule 5)
        assert i7["provenance"]["look"]["coloured_edge"] == "none"
        assert i7["provenance"]["look"]["uncoloured_edge_width"] == 0.5
        assert i7["provenance"]["figure_config"]["sha256"] == sha256_path(tmp_path / "figures.toml")
        assert i7["provenance"]["store_refs"] == [r.to_json() for r in refs]
        # the slot's own facts, for its how-made note (af.report.howmade.geo_note)
        assert i7["provenance"]["table_subtype"] == "A(H3N2)"
        assert i7["provenance"]["colour_source"] == {
            "h3": {
                "source": "store",
                "scheme": "h3 test",
                "user_tables": {"tables.py": "ab" * 32},
                "clade_tables": "acmacs-data@" + "c" * 40,
            }
        }
        assert i7["provenance"]["undated"] == 0 and i7["provenance"]["no_location"] == 0
        fonts = i7["provenance"]["fonts"]  # the font files it was drawn in, hashed (rule 5)
        assert fonts == load_fonts(tmp_path / "figures.toml", bundled).inputs()
        assert Path(fonts["font_sans"]["path"]).name == "STIXGeneral.ttf"
    with pytest.raises(ValueError, match="time zone"):
        geo_build.build_geo(
            Store.open(tmp_path / "store"), tmp_path, tmp_path, TABLES, tmp_path,
            geo_build.Month(2021, 1), geo_build.Month(2021, 1), figures, tmp_path / "work",
            {}, {}, _style(tmp_path, ""), created=dt.datetime(2026, 9, 1),  # noqa: DTZ001
        )  # fmt: skip


def test_a_cut_off_inside_the_last_month_is_in_its_title(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q243: the window's last month was fetched on the 10th, the month before is whole; a
    cut-off before the last month is refused before the store is read."""
    _, _, figures = _geo(tmp_path, monkeypatch, cutoff=dt.date(2021, 2, 10))
    titles = {}
    for month in ("2021-01", "2021-02"):
        i7 = json.loads((figures / "geo" / "h3" / month / "af" / "figure.i7.json").read_text())
        titles[month] = i7["title"]
        assert i7["provenance"]["cutoff"] == "2021-02-10"
    assert titles == {"2021-01": "h3 January 2021", "2021-02": "h3 February 2021 (to 10 February)"}
    with pytest.raises(ValueError, match="cut-off 2021-01-20 is before the window's last month"):
        geo_build.build_geo(
            Store.open(tmp_path / "store"), tmp_path, tmp_path, TABLES, tmp_path,
            geo_build.Month(2021, 1), geo_build.Month(2021, 2), tmp_path / "unwritten",
            tmp_path / "work", {}, {}, _style(tmp_path), created=T0, cutoff=dt.date(2021, 1, 20),
        )  # fmt: skip
    assert not (tmp_path / "unwritten").exists()


def test_a_slot_allowed_empty_is_drawn_blank_and_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A monthly report's month can have no viruses of a subtype: a slot the round allows empty
    is still drawn (blank maps) and its record says so; an unknown slot name is refused."""
    empty = _doc()
    empty["periods"][0]["locations"] = []
    seen: dict[str, Any] = {}
    _, _, figures = _geo(tmp_path, monkeypatch, allow_empty=("h3",), doc=empty, seen=seen)
    assert seen["empty_subtypes"] == ["A(H3N2)"]  # the outputs make its document anyway
    record = json.loads((figures / "geo" / "af-build.json").read_text())
    assert record["slots"]["h3"]["empty"] is True
    assert record["slots"]["h3"]["drawn"] == {"2021-01": 0, "2021-02": 0}
    i7 = json.loads((figures / "geo" / "h3" / "2021-01" / "af" / "figure.i7.json").read_text())
    assert i7["provenance"]["allowed_empty"] is True
    with pytest.raises(ValueError, match=r"allow_empty names slots that are not drawn: \['bvic'\]"):
        geo_build.build_geo(
            Store.open(tmp_path / "store"), tmp_path, tmp_path, TABLES, tmp_path,
            geo_build.Month(2021, 1), geo_build.Month(2021, 1), tmp_path / "unwritten",
            tmp_path / "work", {}, {"A(H3N2)": "h3"}, _style(tmp_path), created=T0,
            allow_empty=("bvic",),
        )  # fmt: skip


def test_geo_figures_are_drawn_in_the_rounds_fonts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Style step 3 for geo: the month title is set in the round's [fonts] sans, not
    matplotlib's DejaVu fallback, and a figure-style file without [fonts] is refused before
    the store is read."""
    _, _, figures = _geo(tmp_path, monkeypatch)
    pdf = (figures / "geo" / "h3" / "2021-01" / "af" / "figure.pdf").read_bytes()
    assert b"STIXGeneral" in pdf and b"DejaVu" not in pdf
    store = Store.open(tmp_path / "store")
    with pytest.raises(ConfigError, match="fonts: required table missing"):
        geo_build.build_geo(
            store, tmp_path, tmp_path, TABLES, tmp_path,
            geo_build.Month(2021, 1), geo_build.Month(2021, 1), tmp_path / "unwritten",
            tmp_path / "work", {}, {}, _style(tmp_path, "", fonts=""), created=T0,
        )  # fmt: skip
    assert not (tmp_path / "unwritten").exists()


def test_the_report_checks_a_geo_slot_against_the_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The report resolves each geo month and runs its provenance checks on the refs, against
    the round's pins (Q709): every dataset the months cite must be pinned (the negative control
    00-v55 asked for: unpinned serology fails), and at the pin."""
    store, refs, figures = _geo(tmp_path, monkeypatch)
    cfg_path = tmp_path / "r.toml"
    cfg_path.write_text(CONFIG)
    cfg = load(cfg_path)
    manifest = tmp_path / "manifest.json"
    figs = report_build.resolve_all(cfg, figures)
    assert sorted(figs) == ["geo/h3/2021-01", "geo/h3/2021-02"]
    pins = {f"{r.kind}/{r.dataset}": r.version for r in refs}

    def check(pins: dict[str, str]) -> Any:
        return report_build.check_provenance(cfg, figs, store.root, manifest, deep=False,
                                             round_pins=pins)  # fmt: skip

    use = check(pins)
    assert sorted(use.refs, key=lambda r: r.kind) == sorted(refs, key=lambda r: r.kind)
    assert use.used_by["sequences", "h3"] == ["geo/h3/2021-01", "geo/h3/2021-02"]
    without = {k: v for k, v in pins.items() if k != "serology/all"}
    with pytest.raises(ProvenanceError, match="not pinned by the round: serology/all, which "
                       "geo/h3/2021-01, geo/h3/2021-02 cite"):  # fmt: skip
        check(without)
    newer = _publish(store, "serology", "all", text="v2")  # the round moves its pin on
    with pytest.raises(ProvenanceError, match="off the round's pin: geo/h3/2021-01, "
                       "geo/h3/2021-02 rest on serology/all"):  # fmt: skip
        check({**pins, "serology/all": newer.version})


@pytest.mark.tool(report_build.LATEX)
def test_a_report_builds_from_geo_figures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, refs, figures = _geo(tmp_path, monkeypatch)
    cfg_path = tmp_path / "r.toml"
    cfg_path.write_text(CONFIG)
    manifest = tmp_path / "manifest.json"
    pdf = report_build.build(
        cfg_path, figures, tmp_path / "out", store_root=store.root, manifest_path=manifest,
        round_path=pinned_round(tmp_path, cfg_path, figures, store.root),
    )  # fmt: skip
    assert pdf.is_file()
    assert sorted(read_manifest(manifest), key=lambda r: r.kind) == sorted(
        refs, key=lambda r: r.kind
    )


def test_a_rounds_sequence_pin_reaches_the_matcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """geo and stat colour a past round only by the sequences it held, as its maps do: the pin
    manifest goes to the one matcher loader (af.seq.matching_rules)."""
    read: list[tuple[Any, ...]] = []
    pin = tmp_path / "pin.toml"
    _geo(tmp_path, monkeypatch, sequence_pin=pin, rules_read=read)
    assert read == [(tmp_path, pin)]


def test_the_cli_refuses_live_clade_tables_without_a_directory(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A usage error, not a traceback (10's review)."""
    argv = ["--store", "s", "--af-data", "a", "--clones", "c", "--clade-tables-live", "x"]
    argv += ["--coastline", "c.shp", "--first", "2021-01", "--last", "2021-02"]
    argv += ["--figures", "f", "--work", "w", "--figure-config", "f.toml"]
    with pytest.raises(SystemExit) as exit_:
        geo_build.main(argv)
    assert exit_.value.code == 2
    assert "live needs into" in capsys.readouterr().err


SIGNATURE_FILE = {
    "source": "a test round",
    "tables": {
        "h3": {
            "N": "amino-acid",
            "default": {"color": "transparent", "outline": "#A0A0A0", "outline_width": "0.5"},
            "apply": [{"aa": "1K", "fill": "#aa0000", "label": "Clade R", "outline": ""}],
        }
    },
}


def _signature_geo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seen: dict[str, Any] | None = None,
    doc: dict[str, Any] | None = None, look: str = H3_LOOK, catch_all_label: str | None = None,
) -> tuple[Path, Path, dict[str, Any]]:  # fmt: skip
    """build_geo colouring from a round's own signature table: no clade store is read, so no
    StoreColours is built and no clades version is cited."""
    store = Store.create(tmp_path / "store")
    serology = _publish(store, "serology", "all")
    sequences = _publish(store, "sequences", "h3")
    table = tmp_path / "signatures.json"
    table.write_text(json.dumps(SIGNATURE_FILE))
    scheme = ColourScheme("shipped", (ColourRow("Clade R", "#aa0000", frozenset({"Clade R"})),))
    report = OutputsReport(
        serology=serology, geo_docs={"A(H3N2)": doc or _doc()},
        coordinates=lambda _: (10.0, 20.0), colour_schemes={"h3": scheme},
        colour_provenance={"h3": {"datasets": ["h3"], "source": "signature_table",
                                  "scheme": "h3", "user_tables": None, "clade_tables": None,
                                  "coloured": {}}},
    )  # fmt: skip
    report.links = types.SimpleNamespace(  # type: ignore[assignment]  # the refs only
        refs={"sequences": {"h3": sequences.to_json()}, "clades": []},
        clades_behind={}, clades_same_content={}, withheld={},
    )  # fmt: skip

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a signature-coloured run must not build StoreColours")

    monkeypatch.setattr(geo_build, "StoreColours", refuse)
    monkeypatch.setattr(geo_build, "matching_rules", lambda *args: None)

    def make(*args: Any, **kwargs: Any) -> OutputsReport:
        if seen is not None:
            seen.update(kwargs)
        return report

    monkeypatch.setattr(geo_build, "make_geo_and_stat", make)
    monkeypatch.setattr(geo_build, "load_fonts", lambda path: load_fonts(path, bundled))
    figures = tmp_path / "figures"
    record = geo_build.build_geo(
        store, tmp_path, None, None, coastline_file(tmp_path),
        geo_build.Month(2021, 1), geo_build.Month(2021, 2), figures, tmp_path / "work",
        {}, {"A(H3N2)": "h3"}, _style(tmp_path, look), created=T0,
        signatures=table, signature_rows={"h3": "h3"}, catch_all_label=catch_all_label,
    )  # fmt: skip
    return table, figures, record


UNKEYED_LOOK = H3_LOOK.replace("[geo.h3]\n", "[geo.h3]\ncatch_all_unkeyed = true\n")


def _catch_all_doc() -> dict[str, Any]:
    doc = _doc()
    doc["periods"][1]["locations"] = [
        {"name": "BETA", "points": [{"color": "#ffff80", "count": 3, "catch_all": True}]}
    ]
    return doc


def test_a_catch_all_left_unkeyed_is_counted_per_figure_in_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q618 (Sarah, 10 Dec 2026): "use the label as shipped ... this is V so should match", and
    the shipped V key has no row for the catch-all: its dots are drawn, given no row, and
    counted on every month's figure so the report can let exactly those through."""
    _, figures, _ = _signature_geo(tmp_path, monkeypatch, doc=_catch_all_doc(), look=UNKEYED_LOOK)
    key = json.loads((figures / "geo" / "clade-key.json").read_text())["h3"]
    assert key["catch_all_unkeyed"] == [
        {"colour": "#ffff80", "per_month": {"2021-01": 0, "2021-02": 3}, "window": 3}
    ]
    assert [e["legend"] for e in key["entries"]] == ["Clade R"]  # no row for it
    i7 = json.loads((figures / "geo" / "h3" / "2021-02" / "af" / "figure.i7.json").read_text())
    assert i7["provenance"]["look"]["catch_all_unkeyed"] is True
    assert [p for loc in i7["geo"]["locations"] for p in loc["points"] if p.get("catch_all")]


def test_a_catch_all_unkeyed_needs_a_signature_table_and_no_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match=r"catch_all_unkeyed on \['h3'\] .*--signature-table"):
        geo_build.build_geo(
            Store.create(tmp_path / "store"), tmp_path, tmp_path, TABLES, coastline_file(tmp_path),
            geo_build.Month(2021, 1), geo_build.Month(2021, 2), tmp_path / "f", tmp_path / "w",
            {"h3": "h3 test"}, {"A(H3N2)": "h3"}, _style(tmp_path, UNKEYED_LOOK), created=T0,
        )  # fmt: skip
    labelled, nothing = tmp_path / "labelled", tmp_path / "nothing"
    labelled.mkdir()
    nothing.mkdir()
    with pytest.raises(ValueError, match="either keyed under the label or unkeyed"):
        _signature_geo(labelled, monkeypatch, doc=_catch_all_doc(), look=UNKEYED_LOOK,
                       catch_all_label="sequenced")  # fmt: skip
    with pytest.raises(ValueError, match="catch_all_unkeyed is set and no dot is drawn"):
        _signature_geo(nothing, monkeypatch, look=UNKEYED_LOOK)


def test_a_signature_coloured_run_records_the_table_and_reads_no_clades(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}
    table, figures, record = _signature_geo(tmp_path, monkeypatch, seen)
    named = record["provenance"]["signature_table"]
    assert named == {"path": str(table), "sha256": sha256_path(table), "rows": {"h3": "h3"}}
    assert record["provenance"]["colours_store_read"] is None
    # the versions the page cites: serology and the sequences it read, and no clades version
    i7 = json.loads((figures / "geo" / "h3" / "2021-01" / "af" / "figure.i7.json").read_text())
    cited = [ref["dataset"] for ref in i7["provenance"]["store_refs"]]
    assert cited == ["all", "h3"]
    assert i7["provenance"]["signature_table"]["sha256"] == sha256_path(table)
    # the table went to the outputs step as the colour source, with no clade scheme
    assert seen["signature_rows"] == {"h3": "h3"}
    assert "store_colours" not in seen and "schemes" not in seen


def test_a_signature_table_and_clade_schemes_together_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two colour sources in one run would leave a page's colours unexplained."""
    with pytest.raises(ValueError, match="one or the other"):
        _geo(tmp_path, monkeypatch, signatures=tmp_path / "signatures.json")
