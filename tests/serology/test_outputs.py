"""Geo and stat from the stores, end to end, with every place and virus invented."""

import dataclasses
import datetime
import json
from pathlib import Path
from typing import Any

import duckdb
import pytest

from af.clades.colours import ColourEntry, ColourScheme
from af.geo.dots import GeoDots
from af.geo.places import NamedPlaces
from af.geo.records import Month
from af.seq.matching_rules import matching_rules
from af.serology.outputs import SubtypeColouring, make_geo_and_stat
from af.serology.update import update
from af.store import Provenance, Store
from af.tables.identity import Manifest
from af.tables.store import publish
from tests.clades.synthetic import build_clone, load_synthetic
from tests.seq.test_locations import COUNTRIES, PLACE_COLUMNS, PLACES, REGIONS
from tests.seq.test_matching_rules import passage_matcher, write_af_data

NOW = datetime.datetime(2026, 9, 25, tzinfo=datetime.UTC)
H3 = "A(H3N2)"


def _provenance(step: str) -> Provenance:
    return Provenance(step=step, inputs=(), parameters={}, started=NOW, finished=NOW)


def _name(prefix: str, number: int) -> str:
    return "/".join([prefix, "EXAMPLETOWN", str(number), "2021"])


# what the clade fallback reads (af.clades.fallback.STORE_COLUMNS) is there, so a clade
# table's content check (af.clades.coverage) can fingerprint the version
_SEQ_COLUMNS = "epi_isl, accession, seq_hash, aa_aligned, nextclade_subclade, nextclade_qc_status"


def _sequences(
    store: Store,
    tmp_path: Path,
    extra: tuple[tuple[int, int], ...] = (),
    partial: frozenset[int] = frozenset(),
) -> None:
    """Each sequences dataset gets its own two isolates in EXAMPLETOWN (EXAMPLELAND); only
    h3's are the ones the test's antigens match (an isolate is in one dataset only).
    ``extra`` adds h3 isolates as (EPI number, name number): two under one name are a tie.
    With ``partial``, the sequences carry the aa_partial column, true for those EPI numbers;
    without it they have no such column, as versions built before it existed."""
    for offset, dataset in enumerate(("h3", "h1", "bvic", "byam")):
        numbers = [(1 + 10 * offset,) * 2, (2 + 10 * offset,) * 2]
        if dataset == "h3":
            numbers += list(extra)
        isolates = tmp_path / f"isolates-{dataset}.parquet"
        sequences = tmp_path / f"sequences-{dataset}.parquet"
        rows = ", ".join(
            f"('EPI_ISL_{n}', 'ACC{n}', '{_name('A', m)}', 'SIAT1', 'Exampleland', "
            f"'Example Continent', 'EXAMPLETOWN', '2021-01-01', []::VARCHAR[])"
            for n, m in numbers
        )
        duckdb.execute(
            f"COPY (SELECT * FROM (VALUES {rows}) AS v(epi_isl, accession, name, passage, "
            f"country, region, place, collection_date, problems)) "
            f"TO '{isolates.as_posix()}' (FORMAT parquet)"
        )
        if partial:
            seqs = ", ".join(f"('EPI_ISL_{n}', 'ACC{n}', 'hash{n}', '{'K' * 40}', 'P.1', 'good', "
                             f"{n in partial})" for n, _ in numbers)  # fmt: skip
            columns = _SEQ_COLUMNS + ", aa_partial"
        else:
            seqs = ", ".join(
                f"('EPI_ISL_{n}', 'ACC{n}', 'hash{n}', '{'K' * 40}', 'P.1', 'good')"
                for n, _ in numbers
            )
            columns = _SEQ_COLUMNS
        duckdb.execute(
            f"COPY (SELECT * FROM (VALUES {seqs}) AS v({columns})) "
            f"TO '{sequences.as_posix()}' (FORMAT parquet)"
        )
        with store.build("sequences", dataset) as builder:
            builder.copy(isolates, "isolates/pull=test/part-0.parquet")
            builder.copy(sequences, "sequences/pull=test/part-0.parquet")
            builder.publish(_provenance("sequences-test"))


def _clades(store: Store, tmp_path: Path, extra: tuple[tuple[int, str], ...] = ()) -> None:
    source = tmp_path / "assignments.parquet"
    rows = ", ".join(
        f"('EPI_ISL_{n}', 'ACC{n}', '{c}', 'fallback')" for n, c in ((1, "P.1"), *extra)
    )
    duckdb.execute(
        f"""COPY (SELECT * FROM (VALUES {rows})
            AS v(epi_isl, accession, clade, method)) TO '{source.as_posix()}' (FORMAT parquet)"""
    )
    with store.build("clades", "h3") as builder:
        builder.copy(source, "assignments.parquet")
        builder.publish(_provenance("clades-test"))


def _roots(tmp_path: Path, syn: Any) -> tuple[Store, Path]:
    """A store with one table: EXAMPLETOWN/1 (the lab gave its EPI_ISL), NEVERTOWN/2."""
    store = Store.create(tmp_path / "store")
    serum = {"name": syn.virus("Elsewhere", 9), "serum_id": "S-1"}
    here = {"name": syn.virus("EXAMPLETOWN", 1), "passage": "MDCK1", "date": "2021-01-05",
            "epi_isl": "EPI_ISL_1", "sequence_pairing": "exact"}  # fmt: skip
    lost = {"name": syn.virus("NEVERTOWN", 2), "passage": "MDCK1", "date": "2021-01-06"}
    tables = [syn.table("h3-hi-labx-20210304", [here, lost], [serum], [[["80"]], [["40"]]])]
    publish(store, tables, Manifest.from_tables(tables, inputs=[]), _provenance("tables-test"))
    update(store, syn.rules)
    _sequences(store, tmp_path)
    location_dir = tmp_path / "locations"
    location_dir.mkdir()
    (location_dir / "countries.tsv").write_text(COUNTRIES)
    (location_dir / "regions.tsv").write_text(REGIONS)
    rows = [f"{loc}\t{c}\t\t{lat}\t{lon}\tcity\thand\tinvented\t\t\tt\t2026-01-01"
            for loc, c, lat, lon in PLACES]  # fmt: skip
    (location_dir / "places.tsv").write_text("\n".join([PLACE_COLUMNS, *rows]) + "\n")
    return store, location_dir


def test_geo_and_stat_from_the_stores(tmp_path: Path, syn: Any) -> None:
    store, tables = _roots(tmp_path, syn)
    out = tmp_path / "out"
    report = make_geo_and_stat(
        store, tables, Month(2021, 1), Month(2021, 1), out, identity_rules=syn.rules
    )
    names = sorted(p.relative_to(out).as_posix() for p in report.files)
    # records and stat only: the pages are drawn once, by af.geo.build with the slot's look
    assert names == ["geo/h3-records.json", "stat/index.html", "stat/stat.json"]
    assert not list(out.rglob("*.pdf"))
    # two dots in January, both in the document: EXAMPLETOWN, and NEVERTOWN, which has no
    # coordinates (it is reported where the page is drawn, never dropped silently)
    january = report.geo_docs[H3]["periods"][0]
    dots = {loc["name"]: sum(p["count"] for p in loc["points"]) for loc in january["locations"]}
    assert january["period"] == "2021-01" and dots == {"EXAMPLETOWN": 1, "NEVERTOWN": 1}
    assert report.coordinates is not None and report.coordinates("NEVERTOWN") is None
    assert report.coordinates("EXAMPLETOWN") is not None
    # stat groups by GISAID's region; the unknown location is counted, not guessed
    cells = json.loads((out / "stat" / "stat.json").read_text())["cells"]
    regions = {c["continent"]: c["count"] for c in cells
               if c["measure"] == "antigens" and c["subtype"] == "all" and c["lab"] == "all"
               and c["period"] == "all"}  # fmt: skip
    assert regions == {"all": 2, "Example Continent": 1, "UNKNOWN": 1}
    # the location tables a map was drawn from are recorded by content hash
    assert sorted(report.location_tables) == ["countries.tsv", "places.tsv", "regions.tsv"]
    assert all(len(h) == 64 for h in report.location_tables.values())
    assert report.stat_unknown_region == {"NEVERTOWN": 1}
    assert report.serology == store.current("serology", "all")
    assert report.links is None and report.colours == {}  # no colouring asked for


def test_a_subtype_asked_for_is_drawn_blank_when_the_window_has_none(
    tmp_path: Path, syn: Any
) -> None:
    """A monthly report's page for a subtype with no viruses that month: blank maps, every
    month listed; a subtype not asked for still appears only with dots."""
    store, tables = _roots(tmp_path, syn)
    out = tmp_path / "out"
    report = make_geo_and_stat(
        store, tables, Month(2021, 1), Month(2021, 1), out,
        identity_rules=syn.rules, empty_subtypes=["B"],
    )  # fmt: skip
    assert sorted(report.geo_docs) == sorted([H3, "B"])
    doc = report.geo_docs["B"]
    assert [p["period"] for p in doc["periods"]] == ["2021-01"]
    assert doc["periods"][0]["locations"] == [] and doc["undated"] == 0


def test_a_rounds_places_file_places_geo_and_leaves_stat_alone(tmp_path: Path, syn: Any) -> None:
    """Q655: with a places file, each virus is where the file puts it, a virus it does not name
    has no location (never af's own guess), and stat still groups by af's location tables."""
    store, tables = _roots(tmp_path, syn)
    places_tsv = tmp_path / "places-own.tsv"
    header = "name\tlocation\tlatitude\tlongitude\n"
    places_tsv.write_text(f"{header}{syn.virus('EXAMPLETOWN', 1)}\tOTHERPORT\t-10.5\t30.25\n")
    places = NamedPlaces.read(places_tsv)
    out = tmp_path / "out"
    report = make_geo_and_stat(
        store, tables, Month(2021, 1), Month(2021, 1), out, identity_rules=syn.rules,
        places=places,
    )  # fmt: skip
    january = report.geo_docs[H3]["periods"][0]
    dots = {loc["name"]: sum(p["count"] for p in loc["points"]) for loc in january["locations"]}
    assert dots == {"OTHERPORT": 1}
    assert report.geo_not_counted["no_location"] == 1
    assert report.coordinates is not None and report.coordinates("OTHERPORT") == (30.25, -10.5)
    assert report.coordinates("EXAMPLETOWN") is None  # af's tables are not consulted for geo
    assert report.places["names"] == 1 and report.places["names_asked_not_in_file"] == 1
    assert report.places["sha256"] == places.sha256
    cells = json.loads((out / "stat" / "stat.json").read_text())["cells"]
    regions = {c["continent"]: c["count"] for c in cells
               if c["measure"] == "antigens" and c["subtype"] == "all" and c["lab"] == "all"
               and c["period"] == "all"}  # fmt: skip
    assert regions == {"all": 2, "Example Continent": 1, "UNKNOWN": 1}
    nobody = tmp_path / "places-nobody.tsv"
    nobody.write_text("name\tlocation\tlatitude\tlongitude\nvirus-nobody\tX\t1\t2\n")
    with pytest.raises(ValueError, match="names none of the 2 viruses asked"):
        make_geo_and_stat(
            store, tables, Month(2021, 1), Month(2021, 1), tmp_path / "out2",
            identity_rules=syn.rules, places=NamedPlaces.read(nobody),
        )  # fmt: skip


def test_a_rounds_dots_file_is_every_geo_dot_and_leaves_stat_alone(
    tmp_path: Path, syn: Any
) -> None:
    """With a dots file the geo pages draw its dots only, where it places them, in its colours;
    the store's viruses decide no dot, and stat still counts the store."""
    store, tables = _roots(tmp_path, syn)
    points = [{"count": 3, "color": "#123456", "clade": "row-a"},
              {"count": 2, "uncoloured": "not_sequenced"}]  # fmt: skip
    period = {"period": "2021-01", "locations": [{"name": "OTHERPORT", "points": points}]}
    doc = {"subtypes": {H3: {"periods": [period]}}, "coordinates": {"OTHERPORT": [30.25, -10.5]}}
    path = tmp_path / "dots.json"
    path.write_text(json.dumps(doc))
    dots = GeoDots.read(path)
    out = tmp_path / "out"
    report = make_geo_and_stat(
        store, tables, Month(2021, 1), Month(2021, 1), out, identity_rules=syn.rules, dots=dots,
    )  # fmt: skip
    january = report.geo_docs[H3]["periods"][0]
    assert [loc["name"] for loc in january["locations"]] == ["OTHERPORT"]
    drawn = {
        (p.get("clade"), p.get("uncoloured"), p["count"]) for p in january["locations"][0]["points"]
    }
    assert drawn == {("row-a", None, 3), (None, "not_sequenced", 2)}
    assert report.coordinates is not None and report.coordinates("OTHERPORT") == (30.25, -10.5)
    assert report.coordinates("EXAMPLETOWN") is None  # af's tables are not consulted for geo
    assert report.dots["sha256"] == dots.sha256 and report.dots["dots"] == {H3: 5}
    cells = json.loads((out / "stat" / "stat.json").read_text())["cells"]
    regions = {c["continent"]: c["count"] for c in cells
               if c["measure"] == "antigens" and c["subtype"] == "all" and c["lab"] == "all"
               and c["period"] == "all"}  # fmt: skip
    assert regions == {"all": 2, "Example Continent": 1, "UNKNOWN": 1}
    with pytest.raises(ValueError, match="months outside the window drawn"):
        make_geo_and_stat(
            store, tables, Month(2021, 2), Month(2021, 2), tmp_path / "out2",
            identity_rules=syn.rules, dots=dots,
        )  # fmt: skip
    places = tmp_path / "places.tsv"
    places.write_text("name\tlocation\tlatitude\tlongitude\nvirus-x\tX\t1\t2\n")
    with pytest.raises(ValueError, match="not both"):
        make_geo_and_stat(
            store, tables, Month(2021, 1), Month(2021, 1), tmp_path / "out3",
            identity_rules=syn.rules, dots=dots, places=NamedPlaces.read(places),
        )  # fmt: skip


def test_geo_colours_from_clade_store_and_scheme(tmp_path: Path, syn: Any) -> None:
    store, tables = _roots(tmp_path, syn)
    _clades(store, tmp_path)
    rules = matching_rules(
        write_af_data(tmp_path / "af-data", submitters="", number="", equivalents="")
    )
    scheme = ColourScheme(
        subtype=H3,
        name="test",
        entries=(
            ColourEntry(order=1, key="P", legend="Clade P", colour="#aa0000", is_group=False),
            ColourEntry(order=2, key="P.1", legend="Clade P.1", colour="#0000aa", is_group=False),
        ),
    )
    clade_set = load_synthetic(build_clone(tmp_path / "clone").parent)
    out = tmp_path / "out"
    report = make_geo_and_stat(
        store, tables, Month(2021, 1), Month(2021, 1), out,
        colouring={"h3": SubtypeColouring(scheme, clade_set)}, matching=rules,
        identity_rules=syn.rules,
    )  # fmt: skip
    assert report.links is not None and report.links.by_status["matched"] == 1
    # the matcher's tables are in the report by content hash, as the colour tables are
    assert report.matching_inputs == rules.provenance() and len(report.matching_inputs) == 6
    assert report.matching_rules == rules.counts()
    assert report.colours["h3"].coloured == {"Clade P.1": 1}
    assert report.colours["h3"].uncoloured == {"no sequence": 1}
    assert report.coloured_from_partial == {}  # a version built before aa_partial existed
    doc = json.loads((out / "geo" / "h3-records.json").read_text())
    points = doc["periods"][0]["locations"][0]["points"]
    assert points == [{"color": "#0000aa", "count": 1, "clade": "Clade P.1"}]


def test_clade_tables_behind_the_sequence_store_are_reported(tmp_path: Path, syn: Any) -> None:
    from af.seq.matching import read_passage_rules
    from af.seq.matching_rules import MatchingRules
    from af.serology import query
    from af.serology.joins import link_from_store

    store, _ = _roots(tmp_path, syn)
    labelled = store.current("sequences", "h3")
    source = tmp_path / "assignments.parquet"
    duckdb.execute(
        f"""COPY (SELECT * FROM (VALUES ('EPI_ISL_1', 'ACC1', 'P.1', 'fallback'))
            AS v(epi_isl, accession, clade, method)) TO '{source.as_posix()}' (FORMAT parquet)"""
    )
    with store.build("clades", "h3") as builder:
        builder.copy(source, "assignments.parquet")
        builder.publish(
            Provenance(step="clades-test", inputs=(labelled,), parameters={}, started=NOW,
                       finished=NOW)
        )  # fmt: skip
    passages = tmp_path / "passage_classes.tsv"
    passages.write_text("pattern\tclass\treason\nSIAT\tcell\ttest\n")
    rules = MatchingRules(
        tuple(read_passage_rules(passages)), frozenset({"LABX"}), {}, {}, (), (),
        passage_matcher(tmp_path),
    )  # fmt: skip
    con = query.connect(store.resolve(store.current("serology", "all")))
    counts = link_from_store(con, store, rules, with_clades=True)
    assert counts.clades_behind == {}  # labels the current sequences version
    assert counts.withheld == {}

    # a record a selection rule withholds is no candidate: its antigen goes unmatched, counted
    held = link_from_store(
        con, store, dataclasses.replace(rules, withheld={"EPI_ISL_1": "h3.copies"}),
        with_clades=True,
    )  # fmt: skip
    assert held.withheld == {"h3.copies": 1}
    assert held.by_status.get("matched", 0) == counts.by_status["matched"] - 1

    # a republish that changes nothing the clade calls read: versions differ, content does not
    newer = tmp_path / "newer.parquet"
    duckdb.execute(f"COPY (SELECT 1 AS x) TO '{newer.as_posix()}' (FORMAT parquet)")
    with store.build("sequences", "h3") as builder:
        builder.link(
            store.resolve(labelled) / "isolates/pull=test/part-0.parquet",
            "isolates/pull=test/part-0.parquet",
        )
        builder.link(
            store.resolve(labelled) / "sequences/pull=test/part-0.parquet",
            "sequences/pull=test/part-0.parquet",
        )
        builder.copy(newer, "isolates/pull=more/extra.txt")
        builder.publish(_provenance("sequences-test"))  # fmt: skip
    con = query.connect(store.resolve(store.current("serology", "all")))
    counts = link_from_store(con, store, rules, with_clades=True)
    same = store.current("sequences", "h3").version
    assert same != labelled.version
    assert counts.clades_behind == {}
    assert counts.clades_same_content == {"h3": (labelled.version, same)}

    # a sequence's Nextclade call changes: a relabel would change the table, so it is behind
    moved = tmp_path / "moved.parquet"
    duckdb.execute(
        f"COPY (SELECT epi_isl, accession, seq_hash, aa_aligned, 'Q.1' AS nextclade_subclade, "
        f"nextclade_qc_status FROM read_parquet('"
        f"{(store.resolve(labelled) / 'sequences/pull=test/part-0.parquet').as_posix()}')) "
        f"TO '{moved.as_posix()}' (FORMAT parquet)"
    )
    with store.build("sequences", "h3") as builder:
        builder.link(
            store.resolve(labelled) / "isolates/pull=test/part-0.parquet",
            "isolates/pull=test/part-0.parquet",
        )
        builder.copy(moved, "sequences/pull=test/part-0.parquet")
        builder.publish(_provenance("sequences-test-moved"))  # fmt: skip
    con = query.connect(store.resolve(store.current("serology", "all")))
    counts = link_from_store(con, store, rules, with_clades=True)
    current = store.current("sequences", "h3").version
    assert counts.clades_behind == {"h3": (labelled.version, current)}
    assert counts.clades_same_content == {}

    # a table whose provenance names no sequences version cannot be shown current
    unlabelled = tmp_path / "unlabelled.parquet"
    duckdb.execute(
        f"""COPY (SELECT * FROM (VALUES ('EPI_ISL_1', 'ACC1', 'Q.1', 'fallback'))
            AS v(epi_isl, accession, clade, method))
            TO '{unlabelled.as_posix()}' (FORMAT parquet)"""
    )
    with store.build("clades", "h3") as builder:
        builder.copy(unlabelled, "assignments.parquet")
        builder.publish(_provenance("clades-test-unlabelled"))
    counts = link_from_store(con, store, rules, with_clades=True)
    assert counts.clades_behind == {"h3": (None, current)}


def test_a_serum_is_matched_as_an_antigen_row_is(tmp_path: Path, syn: Any) -> None:
    """match_row and indexes_from_store are the join's own matcher (07-chains, Q166/Q176): an
    antigen row gets what the join gave it, and a serum row is put to the matcher the same way."""
    from af.seq.matching import read_passage_rules
    from af.seq.matching_rules import MatchingRules
    from af.serology import query
    from af.serology.joins import (
        indexes_from_store,
        link_from_store,
        match_row,
        passage_class_column,
    )

    store = Store.create(tmp_path / "store")
    serum = {"name": syn.virus("EXAMPLETOWN", 2), "serum_id": "S-1", "passage": "SIAT1",
             "passage_class": "cell"}  # fmt: skip
    nothing = {"name": syn.virus("NEVERTOWN", 3), "serum_id": "S-2"}
    here = {"name": syn.virus("EXAMPLETOWN", 1), "passage": "MDCK1", "passage_class": "cell",
            "date": "2021-01-05"}  # fmt: skip
    tables = [syn.table("h3-hi-labx-20210304", [here], [serum, nothing], [[["80"], ["40"]]])]
    publish(store, tables, Manifest.from_tables(tables, inputs=[]), _provenance("tables-test"))
    update(store, syn.rules)
    _sequences(store, tmp_path)
    passages = tmp_path / "passage_classes.tsv"
    passages.write_text("pattern\tclass\treason\nSIAT\tcell\ttest\n")
    rules = MatchingRules(
        tuple(read_passage_rules(passages)), frozenset({"LABX"}), {}, {}, (), (),
        passage_matcher(tmp_path),
    )  # fmt: skip
    con = query.connect(store.resolve(store.current("serology", "all")))
    counts = link_from_store(con, store, rules, with_clades=False)
    indexes, read = indexes_from_store(store, rules)
    assert {d: ref.to_json() for d, ref in read.items()} == counts.refs["sequences"]

    def rows(sql: str) -> list[dict[str, Any]]:
        cursor = con.execute(sql)
        names = [d[0] for d in cursor.description]
        return [dict(zip(names, v, strict=True)) for v in cursor.fetchall()]

    (antigen,) = rows("SELECT a.*, t.subtype, t.lab AS table_lab FROM antigens a JOIN tables t "
                      "USING (table_id)")  # fmt: skip
    (joined,) = rows("SELECT epi_isl, accession FROM antigen_sequences")
    found = match_row(antigen, indexes, passage_class_column)
    assert found is not None and found.chosen is not None
    chosen = found.chosen
    assert {"epi_isl": chosen.epi_isl, "accession": chosen.accession} == joined
    assert joined == {"epi_isl": "EPI_ISL_1", "accession": "ACC1"}

    sera = rows("SELECT s.*, t.subtype, t.lab AS table_lab FROM sera s JOIN tables t "
                "USING (table_id) ORDER BY s.position")  # fmt: skip
    matched, unmatched = (match_row(r, indexes, passage_class_column) for r in sera)
    assert matched is not None and matched.chosen is not None
    assert (matched.method, matched.chosen.epi_isl) == ("name", "EPI_ISL_2")
    assert unmatched is not None and unmatched.chosen is None  # no sequence: none, never a guess


def test_rule_tables_reach_the_matcher(tmp_path: Path, syn: Any) -> None:
    """make_geo_and_stat must pass its rule tables on, not accept and drop them: a location
    equivalent whose GISAID spelling no stored sequence has is refused by the join, so it can
    only be refused from here if the rules got there."""
    import pytest

    store, tables = _roots(tmp_path, syn)
    _clades(store, tmp_path)
    rules = matching_rules(
        write_af_data(
            tmp_path / "af-data", submitters="", number="",
            equivalents="LABX\tNEVERTOWN\tGHOSTTOWN\t\thand\ttest\ttest\t2026-01-01\t\n",
        )
    )  # fmt: skip
    scheme = ColourScheme(subtype=H3, name="test", entries=())
    clade_set = load_synthetic(build_clone(tmp_path / "clone").parent)
    with pytest.raises(ValueError, match="no stored sequence has"):
        make_geo_and_stat(
            store, tables, Month(2021, 1), Month(2021, 1), tmp_path / "out",
            colouring={"h3": SubtypeColouring(scheme, clade_set)}, matching=rules,
            identity_rules=syn.rules,
        )  # fmt: skip


def test_colouring_without_matching_rules_is_refused(tmp_path: Path, syn: Any) -> None:
    import pytest

    store, tables = _roots(tmp_path, syn)
    scheme = ColourScheme(subtype=H3, name="test", entries=())
    clade_set = load_synthetic(build_clone(tmp_path / "clone").parent)
    with pytest.raises(ValueError, match="colouring needs matching rules"):
        make_geo_and_stat(
            store, tables, Month(2021, 1), Month(2021, 1), tmp_path / "out",
            colouring={"h3": SubtypeColouring(scheme, clade_set)}, identity_rules=syn.rules,
        )  # fmt: skip


def test_geo_and_stat_refuse_a_serology_store_behind_the_tables(tmp_path: Path, syn: Any) -> None:
    """A lab's tables published after serology/all was built would silently be missing from
    every figure; the build refuses and names them instead."""
    import pytest

    from af.store import StoreError

    store, tables = _roots(tmp_path, syn)
    serum = {"name": syn.virus("Elsewhere", 9), "serum_id": "S-2"}
    late = {"name": syn.virus("EXAMPLETOWN", 3), "passage": "MDCK1", "date": "2021-01-07"}
    later = [syn.table("h3-hi-laby-20210305", [late], [serum], [[["80"]]], lab="LABY",
                       group="h3-hi-laby")]  # fmt: skip
    publish(store, later, Manifest.from_tables(later, inputs=[]), _provenance("tables-test"))
    with pytest.raises(StoreError, match=r"run af.serology.update.*laby/h3-hi-laby: new since"):
        make_geo_and_stat(
            store, tables, Month(2021, 1), Month(2021, 1), tmp_path / "out",
            identity_rules=syn.rules,
        )  # fmt: skip


def test_a_refused_tie_is_coloured_from_its_candidates_own_sequences(
    tmp_path: Path, syn: Any
) -> None:
    """End to end (Q81): EXAMPLETOWN/7 has two different stored sequences, both P.1. The match
    stays refused, but the dot is coloured, from the candidates' aligned sequences."""
    store = Store.create(tmp_path / "store")
    serum = {"name": syn.virus("Elsewhere", 9), "serum_id": "S-1"}
    tied = {"name": syn.virus("EXAMPLETOWN", 7), "passage": "MDCK1", "date": "2021-01-05"}
    tables = [syn.table("h3-hi-labx-20210304", [tied], [serum], [[["80"]]])]
    publish(store, tables, Manifest.from_tables(tables, inputs=[]), _provenance("tables-test"))
    update(store, syn.rules)
    _sequences(store, tmp_path, extra=((7, 7), (8, 7)))
    _clades(store, tmp_path, extra=((7, "P.1"), (8, "P.1")))
    _, locations = _roots(tmp_path / "unused", syn)
    scheme = ColourScheme(
        subtype=H3, name="test",
        entries=(ColourEntry(order=1, key="P.1", legend="Clade P.1", colour="#0000aa",
                             is_group=False),),
    )  # fmt: skip
    clade_set = load_synthetic(build_clone(tmp_path / "clone").parent)
    rules = matching_rules(
        write_af_data(tmp_path / "af-data", submitters="", number="", equivalents="")
    )
    report = make_geo_and_stat(
        store, locations, Month(2021, 1), Month(2021, 1), tmp_path / "out",
        colouring={"h3": SubtypeColouring(scheme, clade_set)}, matching=rules,
        identity_rules=syn.rules,
    )  # fmt: skip
    assert report.links is not None and report.links.by_flag["match.ambiguous"] == 1
    assert report.colours["h3"].coloured == {"Clade P.1": 1}
    assert report.colours["h3"].ties == {"match.tie-agrees": 1}


def test_a_doubtful_match_ae_uses_is_coloured_and_counted(tmp_path: Path, syn: Any) -> None:
    """End to end (Q81 D): an egg antigen whose only stored sequence is a cell isolate is
    coloured from that sequence's own alignment, and counted under its doubt."""
    store = Store.create(tmp_path / "store")
    serum = {"name": syn.virus("Elsewhere", 9), "serum_id": "S-1"}
    egg = {"name": syn.virus("EXAMPLETOWN", 2), "passage": "E3", "passage_class": "egg",
           "date": "2021-01-05"}  # fmt: skip
    tables = [syn.table("h3-hi-labx-20210304", [egg], [serum], [[["80"]]])]
    publish(store, tables, Manifest.from_tables(tables, inputs=[]), _provenance("tables-test"))
    update(store, syn.rules)
    _sequences(store, tmp_path)  # EXAMPLETOWN/2 is stored as a SIAT1 (cell) isolate only
    _clades(store, tmp_path, extra=((2, "P.1"),))
    _, locations = _roots(tmp_path / "unused", syn)
    scheme = ColourScheme(
        subtype=H3, name="test",
        entries=(ColourEntry(order=1, key="P.1", legend="Clade P.1", colour="#0000aa",
                             is_group=False),),
    )  # fmt: skip
    clade_set = load_synthetic(build_clone(tmp_path / "clone").parent)
    rules = matching_rules(
        write_af_data(tmp_path / "af-data", submitters="", number="", equivalents="")
    )
    report = make_geo_and_stat(
        store, locations, Month(2021, 1), Month(2021, 1), tmp_path / "out",
        colouring={"h3": SubtypeColouring(scheme, clade_set)}, matching=rules,
        identity_rules=syn.rules,
    )  # fmt: skip
    assert report.links is not None and report.links.by_status["doubtful"] == 1
    assert report.colours["h3"].coloured == {"Clade P.1": 1}
    assert report.colours["h3"].doubtful == {"match.egg-antigen-non-egg-sequence": 1}


def test_pinned_sequences_and_clades_reproduce_a_join_after_current_moves(
    tmp_path: Path, syn: Any
) -> None:
    """Design rule 5: a join read from CURRENT cannot be repeated once CURRENT moves; one read
    from pinned refs can, and LinkCounts.refs says which versions were read."""
    import pytest

    from af.serology import query
    from af.serology.joins import link_from_store
    from af.serology.outputs import aligned_sequences
    from af.serology.store import StoreError
    from af.store import StoreRef

    store, _ = _roots(tmp_path, syn)
    _clades(store, tmp_path)
    rules = matching_rules(
        write_af_data(tmp_path / "af-data", submitters="", number="", equivalents="")
    )
    con = query.connect(store.resolve(store.current("serology", "all")))
    first = link_from_store(con, store, rules, with_clades=True)
    pinned_h3 = store.current("sequences", "h3")
    assert first.by_status["matched"] == 1  # EXAMPLETOWN/1 by its EPI_ISL
    assert first.refs["sequences"]["h3"] == pinned_h3.to_json()
    assert [r["dataset"] for r in first.refs["clades"]] == ["h3"]

    # CURRENT moves: a new h3 version without the antigen's isolate
    isolates, sequences = tmp_path / "iso-2.parquet", tmp_path / "seq-2.parquet"
    duckdb.execute(
        f"COPY (SELECT 'EPI_ISL_2' AS epi_isl, 'ACC2' AS accession, '{_name('A', 2)}' AS name, "
        "'SIAT1' AS passage, 'Exampleland' AS country, 'Example Continent' AS region, "
        "'EXAMPLETOWN' AS place, '2021-01-01' AS collection_date, []::VARCHAR[] AS problems) "
        f"TO '{isolates.as_posix()}' (FORMAT parquet)"
    )
    duckdb.execute(
        f"COPY (SELECT 'EPI_ISL_2' AS epi_isl, 'ACC2' AS accession, 'hash2' AS seq_hash, "
        f"'{'K' * 40}' AS aa_aligned) TO '{sequences.as_posix()}' (FORMAT parquet)"
    )
    with store.build("sequences", "h3") as builder:
        builder.copy(isolates, "isolates/pull=test2/part-0.parquet")
        builder.copy(sequences, "sequences/pull=test2/part-0.parquet")
        builder.publish(_provenance("sequences-test-2"))
    assert store.current("sequences", "h3") != pinned_h3

    con = query.connect(store.resolve(store.current("serology", "all")))
    moved = link_from_store(con, store, rules, with_clades=True)
    assert moved.by_status["matched"] == 0  # the isolate is gone from CURRENT

    pins = {d: StoreRef.from_json(r) for d, r in first.refs["sequences"].items()}
    clade_pins = [StoreRef.from_json(r) for r in first.refs["clades"]]
    con = query.connect(store.resolve(store.current("serology", "all")))
    again = link_from_store(con, store, rules, with_clades=True, sequences=pins, clades=clade_pins)
    assert again.by_status == first.by_status and again.refs == first.refs
    # judged against the sequences read: the pinned version, as the first run, not CURRENT
    assert again.clades_behind == first.clades_behind
    assert moved.clades_behind["h3"][1] == store.current("sequences", "h3").version
    assert again.clades_behind["h3"][1] == pinned_h3.version
    assert ("EPI_ISL_1", "ACC1") in aligned_sequences(store, con, again)  # from the pinned version

    with pytest.raises(
        ValueError, match=r"no pinned sequences version for 'bvic' \(pinned: \['h3'\]\)"
    ):
        link_from_store(con, store, rules, with_clades=True, sequences={"h3": pinned_h3})
    with pytest.raises(StoreError, match="sequences-only join"):
        link_from_store(con, store, rules, with_clades=False, sequences=pins, clades=clade_pins)


def test_each_dot_is_coloured_by_its_subtype_row(tmp_path: Path, syn: Any) -> None:
    """Colouring is keyed by the subtype table's rows: a B/Yam dot is uncoloured because B/Yam
    has no clade labels (said so), a B/Vic dot with no scheme given is counted as such, and a B
    dot of unknown lineage with no sequence to tell is counted apart."""
    store, tables = _roots(tmp_path, syn)
    _clades(store, tmp_path)
    serum = {"name": syn.virus("Elsewhere", 8, prefix="B"), "serum_id": "S-B"}
    b = [{"name": syn.virus("EXAMPLETOWN", n, prefix="B"), "passage": "MDCK1",
          "date": "2021-01-07", "lineage": lineage}
         for n, lineage in ((5, "YAMAGATA"), (6, "VICTORIA"), (7, ""))]  # fmt: skip
    later = [syn.table("b-hi-labx-20210305", b, [serum], [[["40"]] for _ in b], subtype="B",
                       group="b-hi-labx")]  # fmt: skip
    publish(store, later, Manifest.from_tables(later, inputs=[]), _provenance("tables-test"))
    update(store, syn.rules)
    scheme = ColourScheme(subtype=H3, name="test", entries=())
    clade_set = load_synthetic(build_clone(tmp_path / "clone").parent)
    rules = matching_rules(
        write_af_data(tmp_path / "af-data", submitters="", number="", equivalents="")
    )
    report = make_geo_and_stat(
        store, tables, Month(2021, 1), Month(2021, 1), tmp_path / "out",
        colouring={"h3": SubtypeColouring(scheme, clade_set)}, matching=rules,
        identity_rules=syn.rules,
    )  # fmt: skip
    assert report.colours["byam"].uncoloured == {"no clade labels for B/Yam": 1}
    assert report.colours["bvic"].uncoloured == {"no colour scheme given": 1}
    assert report.unknown_lineage == {"B": 1}
    assert report.uncoloured_subtypes == ["bvic", "byam"]


def test_dots_coloured_from_a_partial_protein_are_counted(tmp_path: Path, syn: Any) -> None:
    """A sequence whose HA2 failed to translate keeps its HA1 protein (aa_partial); it colours
    as any other, and the report says how many dots depend on one."""
    store, tables = _roots(tmp_path, syn)
    _sequences(store, tmp_path, partial=frozenset({1}))  # EXAMPLETOWN/1's sequence is partial
    _clades(store, tmp_path)
    rules = matching_rules(
        write_af_data(tmp_path / "af-data", submitters="", number="", equivalents="")
    )
    scheme = ColourScheme(
        subtype=H3, name="test",
        entries=(ColourEntry(order=1, key="P.1", legend="Clade P.1", colour="#0000aa",
                             is_group=False),),
    )  # fmt: skip
    clade_set = load_synthetic(build_clone(tmp_path / "clone").parent)
    report = make_geo_and_stat(
        store, tables, Month(2021, 1), Month(2021, 1), tmp_path / "out",
        colouring={"h3": SubtypeColouring(scheme, clade_set)}, matching=rules,
        identity_rules=syn.rules,
    )  # fmt: skip
    assert report.colours["h3"].coloured == {"Clade P.1": 1}
    assert report.coloured_from_partial == {"h3": 1}


def test_a_tie_coloured_through_a_partial_candidate_counts_as_partial() -> None:
    """With no sequence chosen, the dot's colour rests on its candidates; if one of them is a
    partial protein, the dot depends on it too."""
    from af.serology.joins import PreparationSequence, TiedSequence
    from af.serology.outputs import _uses_partial

    partial = frozenset({("EPI_ISL_2", "ACC2")})
    one, two = TiedSequence("EPI_ISL_1", "ACC1", "P.1"), TiedSequence("EPI_ISL_2", "ACC2", "P.1")
    tie = PreparationSequence(None, None, None, "", conflict=False, tied=(one, two))
    assert _uses_partial(tie, partial)
    assert not _uses_partial(PreparationSequence(None, None, None, "", False, tied=(one,)), partial)
    assert _uses_partial(PreparationSequence("EPI_ISL_2", "ACC2", "P.1", "", False), partial)
    assert not _uses_partial(None, partial)


def test_map_store_refs_are_what_the_join_read_not_current_later(tmp_path: Path, syn: Any) -> None:
    """StoreColours.store_refs names the versions its join READ, sequences included. It used to
    re-read clades CURRENT when asked (and left sequences out), so a figure could name a clade
    table it was never coloured from once CURRENT moved."""
    from af.map.colouring import StoreColours
    from af.serology import query
    from af.serology.joins import link_from_store

    store, _ = _roots(tmp_path, syn)
    _clades(store, tmp_path)
    rules = matching_rules(
        write_af_data(tmp_path / "af-data", submitters="", number="", equivalents="")
    )
    colours = object.__new__(StoreColours)  # the join only: no nomenclature clones needed
    colours._store = store
    colours.serology = store.current("serology", "all")
    con = query.connect(store.resolve(colours.serology))
    colours.links = link_from_store(con, store, rules, with_clades=True)
    read_clades = store.current("clades", "h3")
    read_sequences = {d: store.current("sequences", d) for d in ("bvic", "byam", "h1", "h3")}

    _clades(store, tmp_path, extra=((2, "P.2"),))  # CURRENT moves after the join
    assert store.current("clades", "h3") != read_clades

    refs = colours.store_refs()
    assert refs[0] == colours.serology.to_json()
    assert [r for r in refs if r["kind"] == "clades"] == [read_clades.to_json()]
    assert [r for r in refs if r["kind"] == "sequences"] == [
        read_sequences[d].to_json() for d in sorted(read_sequences)
    ]


def test_map_colours_read_the_pinned_versions(tmp_path: Path, syn: Any, monkeypatch: Any) -> None:
    """StoreColours(versions=...) reads the pinned versions, not CURRENT. A pinned clades table
    labelled from another sequences version is refused only when it is behind that version in
    content (coordinator ruling, 5 Oct 2026: 04-clades' three wordings); with the same content
    it is read, and the version pair is recorded."""
    import types

    import pytest

    from af.chart.model import Antigen, Chart, Titres
    from af.map.colouring import MapColouringError, StoreColours

    store, _ = _roots(tmp_path, syn)
    labelled = store.current("sequences", "h3")
    source = tmp_path / "assignments.parquet"
    duckdb.execute(
        f"""COPY (SELECT * FROM (VALUES ('EPI_ISL_1', 'ACC1', 'P.1', 'fallback'))
            AS v(epi_isl, accession, clade, method)) TO '{source.as_posix()}' (FORMAT parquet)"""
    )
    second = tmp_path / "assignments-2.parquet"
    duckdb.execute(
        f"""COPY (SELECT * FROM (VALUES ('EPI_ISL_1', 'ACC1', 'P.1', 'fallback'),
            ('EPI_ISL_2', 'ACC2', 'P.2', 'fallback')) AS v(epi_isl, accession, clade, method))
            TO '{second.as_posix()}' (FORMAT parquet)"""
    )
    for path in (source, second):  # two versions, both labelled from `labelled`
        with store.build("clades", "h3") as builder:
            builder.copy(path, "assignments.parquet")
            builder.publish(Provenance(step="clades-test", inputs=(labelled,), parameters={},
                                       started=NOW, finished=NOW))  # fmt: skip
    pinned_clades = store.history("clades", "h3")[0]["version"]
    with store.build("sequences", "h3") as builder:  # moves on, same content for the calls
        for part in ("isolates", "sequences"):
            builder.link(store.resolve(labelled) / f"{part}/pull=test/part-0.parquet",
                         f"{part}/pull=test/part-0.parquet")  # fmt: skip
        extra = tmp_path / "more.parquet"
        duckdb.execute(f"COPY (SELECT 1 AS x) TO '{extra.as_posix()}' (FORMAT parquet)")
        builder.copy(extra, "isolates/pull=more/extra.txt")
        builder.publish(_provenance("sequences-test"))
    assert store.current("sequences", "h3") != labelled
    assert store.current("clades", "h3").version != pinned_clades

    # the user's colour tables are not what this test is about
    monkeypatch.setattr("af.serology.outputs.read_clade_tables", lambda *args, **kwargs: None)
    tables = types.SimpleNamespace(resolve=lambda: None)
    cfg: Any = types.SimpleNamespace(
        nomenclature=tmp_path, clade_tables=tables, keep_dead_rows=False, paint_clade="evidence"
    )
    rules = matching_rules(
        write_af_data(tmp_path / "af-data", submitters="", number="", equivalents="")
    )

    same = store.current("sequences", "h3").version
    colours = StoreColours(store, cfg, rules, versions={"clades/h3": pinned_clades})
    assert colours.links.clades_behind == {}
    assert colours.links.clades_same_content == {"h3": (labelled.version, same)}

    # a sequence's Nextclade call changes: the pinned table is now behind, and refused
    moved = tmp_path / "moved.parquet"
    duckdb.execute(
        f"COPY (SELECT epi_isl, accession, seq_hash, aa_aligned, 'Q.1' AS nextclade_subclade, "
        f"nextclade_qc_status FROM read_parquet('"
        f"{(store.resolve(labelled) / 'sequences/pull=test/part-0.parquet').as_posix()}')) "
        f"TO '{moved.as_posix()}' (FORMAT parquet)"
    )
    with store.build("sequences", "h3") as builder:
        builder.link(store.resolve(labelled) / "isolates/pull=test/part-0.parquet",
                     "isolates/pull=test/part-0.parquet")  # fmt: skip
        builder.copy(moved, "sequences/pull=test/part-0.parquet")
        builder.publish(_provenance("sequences-test-moved"))
    # Refused per chart (7 Oct 2026): an H3 chart colours from the behind clades/h3, a B/Vic
    # chart does not read it and is not held up by it.
    behind = StoreColours(store, cfg, rules, versions={"clades/h3": pinned_clades})
    h3_chart = Chart({"V": H3}, [Antigen(_name("A", 1), passage="SIAT1")], [], Titres([[]]))
    with pytest.raises(MapColouringError, match="not produced together"):
        behind.for_chart(h3_chart, "test")
    b_chart = Chart({"V": "B"}, [Antigen("/".join(("B", "EXAMPLETOWN", "3", "2021")),
                                         extra={"L": "V"})], [], Titres([[]]))  # fmt: skip
    assert behind.chart_datasets(b_chart, "bvic") == {"bvic"}
    behind.pins.check_clades_labelled(behind.links.clades_behind, {"bvic"})  # not refused
    assert [r["dataset"] for r in behind.store_refs({"bvic"})] == ["all", "bvic"]

    sequences = {f"sequences/{d}": store.current("sequences", d).version
                 for d in ("bvic", "byam", "h1")}  # fmt: skip
    serology = store.current("serology", "all")
    colours = StoreColours(store, cfg, rules, versions={
        **sequences, "sequences/h3": labelled.version, "clades/h3": pinned_clades,
        "serology/all": serology.version,
    })  # fmt: skip
    refs = colours.store_refs()
    assert refs[0] == serology.to_json()
    assert [r["version"] for r in refs if r["kind"] == "clades"] == [pinned_clades]
    assert [r for r in refs if r["dataset"] == "h3" and r["kind"] == "sequences"] == [
        labelled.to_json()
    ]
    assert colours.links.clades_behind == {}
    assert colours.links.by_status["matched"] == 1
