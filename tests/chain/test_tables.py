"""Chain input from the tables store (synthetic af tables, invented names)."""

import datetime
import json
import os

import pytest

from af.chain.config import (
    ChainConfig,
    ChainConfigError,
    MapOptions,
    config_to_json,
    load_chain_config,
)
from af.chain.engine import run_chain
from af.chain.tables import _table_chart, cell_titre, table_chart, tables_from_store
from af.chart.ace import chart_json_bytes, write_chart
from af.chart.merge import antigen_key
from af.store.store import Provenance, Store
from af.tables.model import Antigen, Serum, Table, canonical_json

from .sera_markers import select_block
from .stub_optimiser import StubOptimiser

DATASET = "testlab/h9-hi-turkey-testlab"


def make_table(k: int, titre_shift: int = 0, note: str = "") -> Table:
    sera = [
        Serum(f"TEST-SR-{j}", f"TEST-SR-{j}", serum_id=f"LOT{j}", passage="E3") for j in range(4)
    ]
    antigens = [
        Antigen(
            f"TEST-{i}", f"TEST-{i}", passage="MDCK1", passage_date="2021-01-0" + str(1 + i % 5)
        )
        for i in range(6)
    ] + [Antigen(f"TEST-{100 * k + i}", f"TEST-{100 * k + i}", passage="E2") for i in range(3)]
    for a in antigens:
        a.source = {"note": note}
    titres = [
        [[str(10 * 2 ** ((i + j + titre_shift) % 7 + 1))] for j in range(4)]
        for i in range(len(antigens))
    ]
    titres[0][0] = ["40", "80"]  # a repeat reading
    return Table(
        table_id=f"h9-hi-turkey-testlab-2021{k + 1:02d}15",
        group="h9-hi-turkey-testlab",
        lab="TESTLAB",
        subtype="A(H9N2)",
        lineage="",
        assay="HI",
        rbc="turkey",
        date=f"2021-{k + 1:02d}-15",
        date_suffix=1,
        source_key=f"test {k}",
        antigens=antigens,
        sera=sera,
        titres=titres,
    )


def publish(root, tables):
    store = Store.open(root) if (root / "STORE.toml").exists() else Store.create(root)
    with store.build("tables", DATASET) as build:
        index = {}
        for t in tables:
            (build.path / "tables").mkdir(exist_ok=True)
            (build.path / "tables" / f"{t.table_id}.json").write_text(canonical_json(t.to_json()))
            index[t.table_id] = {
                "table_id": t.table_id,
                "lab": t.lab,
                "hash": t.content_hash(),
                "map_hash": t.map_hash(),
                "source_key": t.source_key,
                "group": t.group,
                "date": t.date,
                "date_suffix": t.date_suffix,
            }
        (build.path / "index.json").write_text(
            json.dumps({"format": 1, "tables": index, "retired": {}})
        )
        now = datetime.datetime.now(datetime.UTC)
        build.publish(Provenance(step="test", inputs=(), parameters={}, started=now, finished=now))


def test_cell_titre_merges_repeats():
    assert str(cell_titre([])) == "*"
    assert str(cell_titre(["<10"])) == "<10"
    assert str(cell_titre(["40", "80"])) == "57"


def test_table_chart_uses_ae_passages():
    chart = table_chart(make_table(0))
    assert chart.antigens[0].passage == "MDCK1 (2021-01-01)" and chart.antigens[6].passage == "E2"
    assert str(chart.titres.table[0][0]) == "57" and chart.info["D"] == "20210115"


def test_only_map_changes_restart(tmp_path):
    publish(tmp_path / "store", [make_table(k) for k in range(4)])
    opts = MapOptions(scratch_starts=3, incremental_starts=2, grid_test=False)

    def run():
        _, tables = tables_from_store(tmp_path / "store", DATASET, tmp_path / "inputs")
        cfg = ChainConfig("h9-hi-turkey-testlab", tables, opts, seed=1)
        return [r.reused for r in run_chain(cfg, tmp_path / "chains", optimiser=StubOptimiser())]

    assert run() == [False] * 4
    # lab metadata changes (content hash) but the map does not: nothing re-runs
    publish(
        tmp_path / "store", [make_table(k, note="sequenced" if k == 1 else "") for k in range(4)]
    )
    assert run() == [True] * 4
    # a titre changes in table 2: steps 2 and 3 re-run
    publish(tmp_path / "store", [make_table(k, titre_shift=1 if k == 2 else 0) for k in range(4)])
    assert run() == [True, True, False, False]


def test_chain_file_reads_tables_from_the_run_configs_store(tmp_path):
    publish(tmp_path / "store", [make_table(k) for k in range(3)])
    chain = tmp_path / "chain.toml"
    chain.write_text(
        f'name = "x"\nseed = 1\n[tables]\ndataset = "{DATASET}"\n'
        + '[options]\nminimum_column_basis = "none"\n'
        + select_block(tmp_path)
    )
    cfg = load_chain_config(chain, tmp_path / "inputs", tables_store=tmp_path / "store")
    assert len(cfg.tables) == 3 and cfg.tables_source is not None
    with pytest.raises(ChainConfigError, match="need an inputs directory and a store"):
        load_chain_config(chain, tmp_path / "inputs")


def test_chain_file_repeat_rows_is_read_and_recorded_only_when_chosen(tmp_path):
    publish(tmp_path / "store", [make_table(0), _with_repeats(1)])
    chain = tmp_path / "chain.toml"

    def load(extra: str):
        chain.write_text(
            f'name = "x"\nseed = 1\n[tables]\ndataset = "{DATASET}"\n{extra}'
            + '[options]\nminimum_column_basis = "none"\n'
            + select_block(tmp_path)
        )
        return load_chain_config(chain, tmp_path / "inputs", tables_store=tmp_path / "store")

    plain = load("")
    assert "repeat_rows" not in config_to_json(plain)["selection"]  # records made before it agree
    assert len(plain.tables[1].distinct_marked) == 3
    pooled = load('repeat_rows = "pool"\n')
    assert config_to_json(pooled)["selection"]["repeat_rows"] == "pool"
    assert len(pooled.tables[1].repeats_merged) == 2
    with pytest.raises(ChainConfigError, match="repeat_rows must be one of"):
        load('repeat_rows = "average"\n')


def test_chain_file_naming_a_store_is_refused(tmp_path):
    publish(tmp_path / "store", [make_table(0)])
    chain = tmp_path / "chain.toml"
    chain.write_text(
        f'name = "x"\nseed = 1\n[tables]\nstore = "store"\ndataset = "{DATASET}"\n'
        '[options]\nminimum_column_basis = "none"\n'
    )
    with pytest.raises(ChainConfigError, match="machine setting"):
        load_chain_config(chain, tmp_path / "inputs", tables_store=tmp_path / "store")


def test_store_exclusion_must_match(tmp_path):
    publish(tmp_path / "store", [make_table(0)])
    with pytest.raises(ChainConfigError):
        tables_from_store(tmp_path / "store", DATASET, tmp_path / "inputs", {"no-such-table"})


def test_table_warnings_reach_the_review_without_rerunning(tmp_path):
    from af.chain.review import build_review

    opts = MapOptions(scratch_starts=3, incremental_starts=2, grid_test=False)

    def run():
        _, tables = tables_from_store(tmp_path / "store", DATASET, tmp_path / "inputs")
        cfg = ChainConfig("h9-hi-turkey-testlab", tables, opts, seed=1)
        return [r.reused for r in run_chain(cfg, tmp_path / "chains", optimiser=StubOptimiser())]

    publish(tmp_path / "store", [make_table(k) for k in range(3)])
    run()
    tables = [make_table(k) for k in range(3)]
    tables[1].warnings = ["name 'TEST-101': example problem"]
    publish(tmp_path / "store", tables)
    assert run() == [True, True, True]  # warnings are not map content
    page = build_review(tmp_path / "chains" / "h9-hi-turkey-testlab").read_text()
    assert "1 table warnings" in page and "example problem" in page


def test_publish_versions_share_unchanged_steps(tmp_path):
    from af.chain.publish import PublishError, publish_chain
    from af.chain.review import build_review

    opts = MapOptions(scratch_starts=3, incremental_starts=2, grid_test=False)
    chain = tmp_path / "chains" / "h9-hi-turkey-testlab"
    target = "testlab/h9-hi-turkey-testlab/main"

    def run_and_publish():
        _, tables = tables_from_store(tmp_path / "store", DATASET, tmp_path / "inputs")
        cfg = ChainConfig("h9-hi-turkey-testlab", tables, opts, seed=1)
        run_chain(cfg, tmp_path / "chains", optimiser=StubOptimiser())
        build_review(chain)
        return publish_chain(tmp_path / "store", target, chain)

    publish(tmp_path / "store", [make_table(k) for k in range(3)])
    first = run_and_publish()
    store = Store.open(tmp_path / "store")
    v1 = store.resolve(first, verify=True)
    assert (v1 / "review" / "index.html").exists() and (
        v1 / "steps" / "0002" / "chosen.ace"
    ).exists()
    # The version is a copy, not a hard link to the working area: publishing makes a version
    # read-only, and a shared inode would make the working files read-only too.
    working = chain / "steps" / "0000" / "chosen.ace"
    assert (v1 / "steps" / "0000" / "chosen.ace").stat().st_ino != working.stat().st_ino
    assert os.access(working, os.W_OK)

    publish(tmp_path / "store", [make_table(k, titre_shift=1 if k == 2 else 0) for k in range(3)])
    second = run_and_publish()  # the working area stays writable after a publish
    v2 = store.resolve(second, verify=True)
    assert second.version != first.version
    ino = lambda v, s: (v / "steps" / s / "chosen.ace").stat().st_ino  # noqa: E731
    assert ino(v1, "0001") == ino(v2, "0001") and ino(v1, "0002") != ino(v2, "0002")
    history = store.history("chains", target)
    assert history[-1]["summary"]["restarted_at_step"] == 2

    doc = json.loads((chain / "chain.json").read_text())
    doc["complete"] = False
    (chain / "chain.json").write_text(json.dumps(doc))
    with pytest.raises(PublishError):
        publish_chain(tmp_path / "store", target, chain)


def _with_repeats(k: int) -> Table:
    """Antigen TEST-1 MDCK1 on three rows (other lab ids): the second agrees with the first, the
    third disagrees enough to make the pooled cells `*`. Serum LOT1 twice."""
    t = make_table(k)
    twin = Antigen("TEST-1", "TEST-1", passage="MDCK1", passage_date="2021-01-02")
    twin.lab_ids = ["LABX#2"]
    t.antigens[1].lab_ids = ["LABX#1"]
    t.antigens.append(twin)
    t.titres.append([["80"] for _ in t.sera])
    third = Antigen("TEST-1", "TEST-1", passage="MDCK1", passage_date="2021-01-02")
    third.lab_ids = ["LABX#3"]
    t.antigens.append(third)
    t.titres.append([["2560"] for _ in t.sera])
    t.sera.append(Serum("TEST-SR-1", "TEST-SR-1", serum_id="LOT1", passage="E3"))
    for row in t.titres:
        row.append(["40"])
    return t


def _as_ae_marks(t: Table) -> bytes:
    """The chart AD/ae make of a table, and af made before 8 Dec 2026: every row as written,
    each later sample with an earlier one's identity annotated DISTINCT."""
    return chart_json_bytes(_pre_pooling_chart(t))


def test_by_default_every_repeated_row_is_its_own_distinct_point():
    """Q554 (9 Dec 2026): for TC1 repeats are made as AD and ae make them, each row a point and
    the later ones DISTINCT, byte for byte the chart af built before pooling existed, so every
    chain published on that code keeps its steps."""
    from af.chain.tables import table_chart_report
    from af.chart.merge import find_duplicates

    made = table_chart_report(_with_repeats(0))
    test1 = [a for a in made.chart.antigens if a.name == "TEST-1" and a.passage.startswith("MDCK1")]
    assert [a.annotations for a in test1] == [(), ("DISTINCT",), ("DISTINCT",)]
    assert chart_json_bytes(made.chart) == _as_ae_marks(_with_repeats(0))
    assert made.merged == [] and made.reader_merged == 0
    assert len(made.distinct_marked) == 3  # two antigens and the serum, each listed
    assert sum("LABX#2" in m or "LABX#3" in m for m in made.distinct_marked) == 2
    assert find_duplicates(made.chart) == []  # the merge accepts it


# sha256 of each test table's chart as af 371d1c6 built it: af/chain/tables.py there is the same
# file as in releases ff60ec0, 698dbc2 and a98f8a2, which built every chain published before
# pooling existed. Measured 9 Dec 2026 (07-chains-v17) by running that code on these tables.
PRE_POOLING_CHARTS = {
    "with_repeats": "3493477f3f31e230d78074f5bf65fb0dd2b14e3fd0eeaf6966bdcb9d53e75367",
    "repeat_table": "c24e578d745de0452eba5f037b493c1f89db79a59dd60c5431779d278c10dc98",
    "repeat_table_80": "f531647f297b1ee21f24e19034f3701dbfec2fcc1f87c92cbdff80d10c28bbf9",
}


def test_default_charts_are_the_pre_pooling_charts_byte_for_byte():
    """The parity gate (Q554): a default chart is the one the pre-pooling releases wrote, so a
    chain they published keeps every step. Also measured on all 2,354 tables of the Dec store
    (0 differences); this pins it on tables any checkout has."""
    import hashlib

    from af.chain.tables import table_chart_report

    def sha(t: Table) -> str:
        return hashlib.sha256(chart_json_bytes(table_chart_report(t).chart)).hexdigest()

    assert sha(_with_repeats(0)) == PRE_POOLING_CHARTS["with_repeats"]
    assert sha(make_repeat_table(0)) == PRE_POOLING_CHARTS["repeat_table"]
    assert sha(make_repeat_table(0, "80")) == PRE_POOLING_CHARTS["repeat_table_80"]


def test_the_default_keeps_the_steps_of_a_chain_made_before_pooling(tmp_path):
    """The carry gate (Q554): a chain whose table charts were written before pooling existed
    is reused step for step by the default, and remade from the repeat's table when pooled.
    Measured for real on h3gp-cnic from-feb-r2: 19 steps, 0 remade."""
    opts = MapOptions(scratch_starts=3, incremental_starts=2, grid_test=False)
    publish(tmp_path / "store", [make_table(0), _with_repeats(1), make_table(2)])
    inputs = tmp_path / "inputs"

    def run(repeat_rows: str = "distinct") -> list[bool]:
        _, tables = tables_from_store(tmp_path / "store", DATASET, inputs, set(), repeat_rows)
        cfg = ChainConfig("h9-hi-turkey-testlab", tables, opts, seed=1)
        return [r.reused for r in run_chain(cfg, tmp_path / "chains", optimiser=StubOptimiser())]

    _, tables = tables_from_store(tmp_path / "store", DATASET, inputs)
    for t, made in zip(tables, [make_table(0), _with_repeats(1), make_table(2)], strict=True):
        write_chart(_pre_pooling_chart(made), t.path)  # the files a pre-pooling release left
    before = [t.path.stat().st_mtime_ns for t in tables]
    assert run() == [False, False, False]
    assert [t.path.stat().st_mtime_ns for t in tables] == before  # the default rewrote none
    assert run() == [True, True, True]
    assert run("pool") == [True, False, False]  # pooled: a new chart from the repeat's table on


def _pre_pooling_chart(t: Table):
    """The chart a pre-pooling release made of a table: every row, later repeats DISTINCT."""
    from af.chain.tables import _mark_repeats
    from af.chart.merge import serum_key

    chart = _table_chart(t)
    _mark_repeats(chart.antigens, antigen_key, "AG")
    _mark_repeats(chart.sera, serum_key, "SR")
    return chart


def test_an_unknown_repeat_rows_value_is_refused():
    from af.chain.tables import table_chart_report

    with pytest.raises(ChainConfigError, match="repeat_rows must be one of"):
        table_chart_report(_with_repeats(0), "average")


def test_opt_in_pool_makes_repeats_one_point_and_a_disagreeing_cell_goes_to_star():
    """Q551 (9 Dec 2026), opt-in since Q554: repeated antigen rows of one test are one point,
    as between tables; a cell whose pooled readings have SD > 1 becomes `*`, counted and listed.
    Sera are not pooled (Q450)."""
    from af.chain.tables import table_chart_and_repeats, table_chart_report
    from af.chart.merge import MergeOptions, MergeType, find_duplicates, merge

    made = table_chart_report(_with_repeats(0), "pool")
    chart, marked = table_chart_and_repeats(_with_repeats(0), "pool")
    test1 = [a for a in chart.antigens if a.name == "TEST-1" and a.passage.startswith("MDCK1")]
    assert [a.annotations for a in test1] == [()]  # one point, never DISTINCT
    assert test1[0].lab_ids == ("LABX#1", "LABX#2", "LABX#3")  # it names all three samples
    assert str(chart.titres.table[1][3]) == "*"  # 320, 80 and 2560 pooled: SD > 1
    assert [s.annotations for s in chart.sera if s.serum_id == "LOT1"] == [(), ("DISTINCT",)]
    assert marked == made.distinct_marked and len(marked) == 1 and "LOT1" in marked[0]
    agree, disagree = made.merged
    assert "LABX#1 / LABX#2" in agree and "no cell dropped" in agree
    assert "5 sera in both, log2 spread median +0.0 max 2.0" in agree
    assert "LABX#3" in disagree and "4 cells dropped, SD > 1" in disagree
    assert sum(" → * (" in d and "TEST-1" in d for d in made.drops) >= 4  # listed, never silent
    assert find_duplicates(chart) == []  # the merge accepts it
    merged, _ = merge(table_chart(make_table(1)), chart, MergeOptions(merge_type=MergeType.SIMPLE))
    mdck = [a for a in merged.antigens if a.name == "TEST-1" and a.passage.startswith("MDCK1")]
    assert len(mdck) == 1  # the pooled point merges with table 0's


def _marked(t: Table, rows: list[int], titres: list[list[str]]) -> Table:
    """Antigen TEST-1 MDCK1 again on more rows, marked by the reader as repeat tests of it."""
    t.antigens[1].source = {"row": 2, "repeated_rows": rows}
    for no, row in enumerate(t.antigens, start=1):
        row.source.setdefault("row", 10 + no if no != 2 else 2)
    for r, readings in zip(rows, titres, strict=True):
        twin = Antigen("TEST-1", "TEST-1", passage="MDCK1", passage_date="2021-01-02")
        twin.source = {"row": r, "repeats_row": 2}
        t.antigens.append(twin)
        t.titres.append([[x] for x in readings])
    return t


def test_by_default_a_reader_marked_repeat_is_pooled_as_the_reader_pooled_it():
    """By default a reader-marked repeat (CDC) is pooled back exactly as the reader pooled it
    before it kept the rows, whichever route it came by, so every CDC chart is the one af
    always built (Sarah, Q555 (a): "Leave both CDC maps as built"; 8 Dec CDC parity: 951
    tables, 0 differences). An unmarked same-key row in the same table is still DISTINCT."""
    from af.chain.tables import repeat_drops, table_chart_report

    for reader in ("af.tables.cdc", "af.tables.cdc_xlsx"):
        marked = _marked(make_table(0), [30, 40], [["1280", "20", "<10", "40"], ["40"] * 4])
        marked.provenance = {"reader": reader}
        made = table_chart_report(marked)
        old = make_table(0)
        for j, extra in enumerate([["1280", "40"], ["20", "40"], ["<10", "40"], ["40", "40"]]):
            old.titres[1][j] = sorted(
                old.titres[1][j] + extra, key=lambda r: (int(r.lstrip("<>")), "<" not in r)
            )
        assert chart_json_bytes(made.chart) == chart_json_bytes(_table_chart(old))
        assert made.reader_merged == 2 and made.merged == [] and made.distinct_marked == []
        assert made.drops == repeat_drops(old) and len(made.drops) == 3
        first = marked.antigens[1]
        twin = Antigen(
            first.name, first.raw_name, passage=first.passage, passage_date=first.passage_date
        )
        marked.antigens.append(twin)
        marked.titres.append([["40"] for _ in marked.sera])
        made = table_chart_report(marked)
        assert made.reader_merged == 2 and len(made.distinct_marked) == 1  # unmarked: DISTINCT


def test_opt_in_pool_pools_a_reader_marked_repeat_as_the_reader_pooled_it():
    """A row the reader marks as a repeat test of an earlier row's preparation is pooled back
    whatever the readings, sorted as the reader sorted a pooled cell, so the chart and the cells
    reported dropped are exactly those of the table as it was stored with the cell pooled."""
    from af.chain.tables import repeat_drops, table_chart_report

    marked = _marked(make_table(0), [30, 40], [["1280", "20", "<10", "40"], ["40"] * 4])
    made = table_chart_report(marked, "pool")
    old = make_table(0)
    for j, extra in enumerate([["1280", "40"], ["20", "40"], ["<10", "40"], ["40", "40"]]):
        old.titres[1][j] = sorted(
            old.titres[1][j] + extra, key=lambda r: (int(r.lstrip("<>")), "<" not in r)
        )
    assert old.titres[1][1] == ["20", "40", "80"] and old.titres[1][2] == ["<10", "40", "160"]
    assert chart_json_bytes(made.chart) == chart_json_bytes(_table_chart(old))
    assert made.reader_merged == 2 and made.merged == [] and made.distinct_marked == []
    assert made.drops == repeat_drops(old) and len(made.drops) == 3  # SD of the logs > 1


@pytest.mark.parametrize(
    "spoil, message",
    [
        (lambda t: t.antigens[-1].source.update(repeats_row=99), "not an earlier row"),
        (lambda t: t.antigens[-1].source.update(repeats_row=True), "not an earlier row"),
        (lambda t: t.antigens[-1].source.update(repeats_row=30), "itself a repeat"),
        (lambda t: setattr(t.antigens[-1], "passage", "MDCK2"), "another identity key"),
        (lambda t: t.antigens[1].source.update(repeated_rows=[30]), "lists repeated rows"),
        (lambda t: t.antigens[3].source.update(row=2), "two antigens claim source row 2"),
    ],
)
def test_a_wrong_reader_marker_is_fatal(spoil, message):
    from af.chain.tables import RepeatRowsError, table_chart_report

    t = _marked(make_table(0), [30, 40], [["40"] * 4, ["40"] * 4])
    spoil(t)
    with pytest.raises(RepeatRowsError, match=message):
        table_chart_report(t)


def test_a_table_the_reader_pooled_itself_is_unchanged():
    """Tables stored before the reader kept repeated rows list them on the first row, which
    already holds their readings: nothing to pool, and the chart is the one af always built."""
    from af.chain.tables import RepeatRowsError, table_chart_report

    t = make_table(0)
    t.antigens[1].source = {"row": 2, "repeated_rows": [30, 40]}
    made = table_chart_report(t)
    assert made.reader_merged == 0 and made.merged == [] and made.distinct_marked == []
    assert chart_json_bytes(made.chart) == chart_json_bytes(_table_chart(make_table(0)))
    t.antigens[2].source = {"row": 30}  # one of them IS here, but does not say so: fatal
    with pytest.raises(RepeatRowsError, match="lists repeated rows"):
        table_chart_report(t)


def test_a_row_the_table_marks_distinct_is_not_pooled():
    from af.chain.tables import table_chart_report

    t = make_repeat_table(0, "80")
    t.antigens[-1].annotations = ["DISTINCT"]
    made = table_chart_report(t, "pool")
    assert made.merged == [] and made.distinct_marked == []
    test0 = [a for a in made.chart.antigens if a.name == "TEST-0" and a.passage.startswith("MDCK1")]
    assert [a.annotations for a in test0] == [(), ("DISTINCT",)]


def test_a_table_without_repeats_is_unchanged():
    from af.chain.tables import table_chart_and_repeats

    chart, marked = table_chart_and_repeats(make_table(0))
    assert marked == [] and not any("DISTINCT" in a.annotations for a in chart.antigens)
    assert chart_json_bytes(chart) == chart_json_bytes(_table_chart(make_table(0)))


def test_distinct_marks_reach_the_chain_record(tmp_path):
    publish(tmp_path / "store", [make_table(0), _with_repeats(1)])
    ref, tables = tables_from_store(tmp_path / "store", DATASET, tmp_path / "inputs")
    assert [len(t.distinct_marked) for t in tables] == [0, 3]  # two antigens and the serum
    assert [len(t.repeats_merged) for t in tables] == [0, 0] and not tables[1].repeat_drops
    cfg = ChainConfig(name="x", tables=tables)
    [_, record] = config_to_json(cfg)["tables"]
    assert len(record["distinct_marked"]) == 3 and "repeats_merged" not in record


def test_pooled_repeats_reach_the_chain_record(tmp_path):
    publish(tmp_path / "store", [make_table(0), _with_repeats(1)])
    ref, tables = tables_from_store(tmp_path / "store", DATASET, tmp_path / "inputs", set(), "pool")
    assert [len(t.distinct_marked) for t in tables] == [0, 1]  # the serum (Q450)
    assert [len(t.repeats_merged) for t in tables] == [0, 2]
    assert len(tables[1].repeat_drops) >= 4 and not tables[0].repeat_drops
    cfg = ChainConfig(name="x", tables=tables)
    [_, record] = config_to_json(cfg)["tables"]
    assert len(record["distinct_marked"]) == 1 and len(record["repeats_merged"]) == 2
    assert record["repeat_drops"] == list(tables[1].repeat_drops)


def make_repeat_table(k: int, titre: str = "1280") -> Table:
    """Two antigens with one identity key: two points by default, one when pooled. Pooled, with
    the default titre the cells disagree (SD > 1) and become `*`; with "80" they merge."""
    table = make_table(k)
    first = table.antigens[0]
    table.antigens.append(
        Antigen(
            first.name,
            first.raw_name,
            passage=first.passage,
            passage_date=first.passage_date,
            lab_ids=["TESTLAB#2"],
        )
    )
    table.titres.append([[titre] for _ in range(4)])
    return table


def test_a_marked_table_is_written_once(tmp_path):
    """A second load must leave the input files alone. Array tasks loading one dataset into a
    shared inputs_dir rewrote every marked table on every load and raced over it: one renamed
    its temporary, the rest failed on a file that was gone."""
    publish(tmp_path / "store", [make_repeat_table(0)])
    inputs = tmp_path / "inputs"
    _, first = tables_from_store(tmp_path / "store", DATASET, inputs)
    assert first[0].distinct_marked  # a marked repeat is what used to force the rewrite
    path = first[0].path
    before = (path.stat().st_mtime_ns, path.read_bytes())
    _, again = tables_from_store(tmp_path / "store", DATASET, inputs)
    assert again[0].path == path
    assert (path.stat().st_mtime_ns, path.read_bytes()) == before


def test_a_chart_cached_before_marking_is_replaced(tmp_path):
    """The file name carries the map hash, which cannot say whether repeats were marked, so a
    chart cached by an older af (unmarked, and unable to merge) has to be rewritten."""
    publish(tmp_path / "store", [make_repeat_table(0)])
    inputs = tmp_path / "inputs"
    _, first = tables_from_store(tmp_path / "store", DATASET, inputs)
    marked_bytes = first[0].path.read_bytes()
    write_chart(_table_chart(make_repeat_table(0)), first[0].path)  # as cached before marking
    assert first[0].path.read_bytes() != marked_bytes
    _, again = tables_from_store(tmp_path / "store", DATASET, inputs)
    assert again[0].path.read_bytes() == marked_bytes


def test_an_unreadable_cached_chart_is_replaced(tmp_path):
    publish(tmp_path / "store", [make_repeat_table(0)])
    inputs = tmp_path / "inputs"
    _, first = tables_from_store(tmp_path / "store", DATASET, inputs)
    good = first[0].path.read_bytes()
    first[0].path.write_bytes(good[: len(good) // 2])  # truncated, as a killed writer once left
    _, again = tables_from_store(tmp_path / "store", DATASET, inputs)
    assert again[0].path.read_bytes() == good


def test_a_pooled_chart_and_a_default_one_share_an_inputs_directory(tmp_path):
    """A pooled chart has its own file name, so a pooling chain and a default one loading one
    inputs directory never rewrite each other's file; the default file is the one af wrote
    before pooling existed."""
    publish(tmp_path / "store", [make_repeat_table(0, "80")])
    inputs = tmp_path / "inputs"
    _, plain = tables_from_store(tmp_path / "store", DATASET, inputs)
    _, pooled = tables_from_store(tmp_path / "store", DATASET, inputs, set(), "pool")
    assert plain[0].path != pooled[0].path and pooled[0].path.name.endswith(".pool.ace")
    assert plain[0].distinct_marked and not plain[0].repeats_merged
    assert pooled[0].repeats_merged and not pooled[0].distinct_marked
    assert plain[0].path.read_bytes() != pooled[0].path.read_bytes()
    before = [(p.stat().st_mtime_ns, p.read_bytes()) for p in (plain[0].path, pooled[0].path)]
    tables_from_store(tmp_path / "store", DATASET, inputs)
    tables_from_store(tmp_path / "store", DATASET, inputs, set(), "pool")
    after = [(p.stat().st_mtime_ns, p.read_bytes()) for p in (plain[0].path, pooled[0].path)]
    assert after == before


def test_a_cell_one_row_cannot_merge_alone_does_not_split_the_pair():
    """Several disagreeing readings within the first row make that cell `*` whatever the second
    row says: that is not a disagreement between the rows, so they still pool."""
    from af.chain.tables import table_chart_report

    t = make_repeat_table(0, "80")
    t.titres[0][2] = ["20", "1280"]  # the first row alone: SD of the logs 3 > 1.0
    t.titres[-1][1] = []  # and the second row does not read serum 1 at all
    made = table_chart_report(t, "pool")
    assert len(made.merged) == 1 and made.distinct_marked == []
    assert any("20 80 1280 → * (sd-too-big)" in d for d in made.drops)
