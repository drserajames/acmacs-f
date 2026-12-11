"""af.chain.individual (Q457): each stepped table's own map and its map on the merge's column
bases, rebuilt from a chain's output without touching it. Synthetic tables, stub optimiser."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from af.chain import individual
from af.chain.engine import Mapper, prepare_table, step_dir
from af.chain.publish import publish_chain
from af.chain.review import build_review
from af.chart.ace import read_chart, write_chart
from af.chart.model import Titres
from af.store.store import Store

from .stub_optimiser import StubOptimiser
from .synthetic import make_tables
from .test_engine import GROUP, config, run

DATASET = "lab/h9-hi-test/from-test"


@pytest.fixture
def chain(tmp_path: Path):
    """A finished 4-table chain (steps 0-3) and its config."""
    make_tables(tmp_path / "tables", GROUP, n_tables=4)
    cfg = config(tmp_path / "tables")
    run(cfg, tmp_path / "s")
    return cfg, tmp_path / "s" / GROUP


def mapper() -> Mapper:
    return Mapper(StubOptimiser(), None, None)


def tree_digest(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_every_stepped_table_gets_its_maps(chain, tmp_path):
    cfg, version = chain
    doc = individual.make_version(cfg, version, tmp_path / "out", mapper())
    assert [t["step"] for t in doc["tables"]] == [1, 2, 3]  # stepped tables only (Q465)
    assert [t["table_id"] for t in doc["tables"]] == [t.table_id for t in cfg.tables[1:]]
    assert doc["counts"]["individual"] == {"made": 3}
    assert individual.check_made(tmp_path / "out") == []
    for t in doc["tables"]:
        record = json.loads((tmp_path / "out/tables" / t["table_id"] / "record.json").read_text())
        assert record["chosen_fit"]["points"] >= 3 and record["stress"] == t["stress"]
        chart = read_chart(tmp_path / "out/tables" / t["table_id"] / "individual.ace")
        assert len(chart.projections) >= 1
    for s in doc["steps"]:
        mcb = json.loads((step_dir(tmp_path / "out", s["step"]) / "mcb.json").read_text())
        assert mcb["status"] in ("made", "same") and len(mcb["sera_column_bases"]) == 6
        assert (step_dir(tmp_path / "out", s["step"]) / "mcb.ace").exists() == (
            mcb["status"] == "made"
        )


def test_same_inputs_same_maps(chain, tmp_path):
    cfg, version = chain
    individual.make_version(cfg, version, tmp_path / "a", mapper())
    individual.make_version(cfg, version, tmp_path / "b", mapper())
    assert tree_digest(tmp_path / "a") == tree_digest(tmp_path / "b")


def test_the_chain_is_never_written_to(chain, tmp_path):
    cfg, version = chain
    before = tree_digest(version)
    individual.make_version(cfg, version, tmp_path / "out", mapper())
    assert tree_digest(version) == before


def test_a_table_with_too_few_sera_is_skipped_not_an_error(tmp_path):
    paths = make_tables(tmp_path / "tables", GROUP, n_tables=3)
    c = read_chart(paths[2])
    keep = [0, 1]  # two sera: AD maps no table with fewer than three
    table = [[row[j] for j in keep] for row in c.titres.table]
    write_chart(
        dataclasses.replace(c, sera=[c.sera[j] for j in keep], titres=Titres(table)), paths[2]
    )
    cfg = config(tmp_path / "tables")
    run(cfg, tmp_path / "s")
    doc = individual.make_version(cfg, tmp_path / "s" / GROUP, tmp_path / "out", mapper())
    assert [t["status"] for t in doc["tables"]] == ["made", "skipped"]
    assert doc["steps"][1]["status"] == "skipped"
    assert not (tmp_path / "out/tables" / cfg.tables[2].table_id / "individual.ace").exists()
    assert individual.check_made(tmp_path / "out") == []


def _step(cfg, version, index):
    return individual.replay_step(cfg, version, index, cfg.tables[index])


def test_no_merge_column_bases_map_when_every_serum_keeps_its_own(chain, tmp_path):
    cfg, version = chain
    r = _step(cfg, version, 1)
    own = r.table.column_bases(cfg.options.minimum_column_basis)
    bases = r.merge_bases.copy()
    for j, m in r.sera.items():
        bases[m] = own[j]
    _, mcb = individual.individual_for_step(
        cfg, dataclasses.replace(r, merge_bases=bases), tmp_path / "out", mapper(), _runner()
    )
    assert mcb["status"] == "same" and mcb["differ"] == 0
    assert not (step_dir(tmp_path / "out", 1) / "mcb.ace").exists()


def test_a_merge_basis_lower_than_the_tables_own_is_flagged(chain, tmp_path):
    cfg, version = chain
    r = _step(cfg, version, 1)
    own = r.table.column_bases(cfg.options.minimum_column_basis)
    bases = r.merge_bases.copy()
    for j, m in r.sera.items():
        bases[m] = own[j]
    bases[r.sera[0]] = own[0] - 1.0
    _, mcb = individual.individual_for_step(
        cfg, dataclasses.replace(r, merge_bases=bases), tmp_path / "out", mapper(), _runner()
    )
    assert mcb["status"] == "made" and mcb["differ"] == 1
    assert [s["serum"] for s in mcb["sera_column_bases"] if s.get("merge_lower")] == [0]
    made = read_chart(step_dir(tmp_path / "out", 1) / "mcb.ace")
    assert made.forced_column_bases is not None
    assert np.allclose(made.forced_column_bases[0], own[0] - 1.0)
    assert mcb["individual_fit"]["points"] == r.table.n_points


def test_a_table_changed_since_the_chain_stops(chain):
    cfg, version = chain
    c = read_chart(cfg.tables[2].path)
    c.info["D"] = "20210316"
    write_chart(c, cfg.tables[2].path)
    with pytest.raises(individual.IndividualError, match="not the .* the chain merged"):
        _step(cfg, version, 2)


def test_a_replay_that_is_not_the_published_merge_stops(chain, monkeypatch):
    """The prepared table must be the one the chain merged: here one cell goes missing."""
    cfg, version = chain
    real = prepare_table

    def one_cell_short(cfg_, ref):
        p = real(cfg_, ref)
        table = [list(row) for row in p.chart.titres.table]
        table[0][0] = table[0][0].__class__.parse("*")
        return dataclasses.replace(p, chart=dataclasses.replace(p.chart, titres=Titres(table)))

    monkeypatch.setattr(individual, "prepare_table", one_cell_short)
    with pytest.raises(individual.IndividualError, match="not the published one"):
        _step(cfg, version, 1)


def test_a_chain_file_that_maps_differently_stops(chain, tmp_path):
    cfg, version = chain
    with pytest.raises(individual.IndividualError, match=r"differs from the version in \['seed'\]"):
        individual.make_version(dataclasses.replace(cfg, seed=4), version, tmp_path / "o", mapper())


def test_published_beside_the_chain_and_reused_by_the_next_version(chain, tmp_path):
    cfg, version = chain
    build_review(version)
    store = Store.create(tmp_path / "store")
    chain_ref = publish_chain(store.root, DATASET, version, parent=None)
    published = store.version_dir(chain_ref)
    first_out = tmp_path / "w1"
    individual.make_version(cfg, published, first_out, mapper())
    first = individual.publish(store.root, DATASET, chain_ref, first_out, parent=None)
    assert first.dataset == DATASET + "-individual"
    doc = json.loads((store.version_dir(first) / "individual.json").read_text())
    assert doc["of"]["version"] == chain_ref.version
    assert doc["of"]["manifest_sha256"] == chain_ref.manifest_sha256
    assert store.current("chains", DATASET) == chain_ref  # the chain's CURRENT is unchanged

    again = tmp_path / "w2"
    individual.make_version(cfg, published, again, mapper(), reuse=store.version_dir(first))
    records = [json.loads(p.read_text()) for p in sorted(again.glob("tables/*/record.json"))]
    assert [r.get("reused") for r in records] == [True, True, True]
    second = individual.publish(store.root, DATASET, chain_ref, again, parent=first.version)
    table = cfg.tables[1].table_id
    a = store.version_dir(first) / "tables" / table / "individual.ace"
    b = store.version_dir(second) / "tables" / table / "individual.ace"
    assert a.stat().st_ino == b.stat().st_ino  # hard-linked, not mapped again


def test_nothing_is_published_with_a_map_missing(chain, tmp_path):
    cfg, version = chain
    build_review(version)
    store = Store.create(tmp_path / "store")
    chain_ref = publish_chain(store.root, DATASET, version, parent=None)
    out = tmp_path / "w"
    individual.make_version(cfg, store.version_dir(chain_ref), out, mapper())
    (out / "tables" / cfg.tables[1].table_id / "individual.ace").unlink()
    with pytest.raises(individual.IndividualError, match="not published"):
        individual.publish(store.root, DATASET, chain_ref, out, parent=None)


def _runner():
    from af.run.local import LocalRunner

    return LocalRunner()


def test_a_copy_of_a_directory_chains_tables_maps_the_same_version(tmp_path):
    """A chain of directory tables publishes the absolute directory it read (every Track V chain:
    /syn/.../ops/<job>/tables). Its maps must be made from a copy anywhere: each table is proven
    by its sha256, and only how tables are chosen is compared (07-v15, 6 Dec 2026)."""
    make_tables(tmp_path / "tables", GROUP, n_tables=3)

    def chosen_from(d: Path, **changes):
        selection = {"directory": str(d), "group": GROUP, **changes}
        return dataclasses.replace(config(d), selection=selection)

    run(chosen_from(tmp_path / "tables"), tmp_path / "s")
    version = tmp_path / "s" / GROUP
    shutil.copytree(tmp_path / "tables", tmp_path / "elsewhere")
    moved = chosen_from(tmp_path / "elsewhere")
    individual.check_config(moved, version)
    doc = individual.make_version(moved, version, tmp_path / "out", mapper())
    assert doc["counts"]["individual"] == {"made": 2}
    with pytest.raises(individual.IndividualError, match=r"\['selection'\]"):
        individual.check_config(chosen_from(tmp_path / "elsewhere", date_to="2021-01-31"), version)


def test_a_moved_seed_dates_chart_is_the_same_chain_and_another_is_not(tmp_path):
    """``[seed_chart] source_dates_from`` is published as the absolute path where the chain ran
    (a site); the chain file here names the same chart elsewhere. No hash of it is recorded, so
    it is compared by file name (07, 7 Dec 2026)."""
    from af.chain.config import SeedChart, config_to_json
    from af.chain.engine import CHAIN_RECORD

    make_tables(tmp_path / "tables", GROUP, n_tables=2)

    def with_dates(path: str):
        return dataclasses.replace(
            config(tmp_path / "tables"),
            first_map=tmp_path / "seeds" / "invented-chain-map.ace",
            seed_chart=SeedChart(bridge=True, source_dates_from=Path(path)),
        )

    version = tmp_path / "version"
    version.mkdir()
    ran = with_dates("/site/ops/job/seeds/invented-chain-map.raw.ace")
    (version / CHAIN_RECORD).write_text(json.dumps({"config": config_to_json(ran)}))
    individual.check_config(
        with_dates(str(tmp_path / "seeds" / "invented-chain-map.raw.ace")), version
    )
    with pytest.raises(individual.IndividualError, match=r"\['seed_chart'\]"):
        individual.check_config(with_dates(str(tmp_path / "seeds" / "another.raw.ace")), version)
    other = dataclasses.replace(ran, seed_chart=SeedChart(bridge=True, projection=1,
                                source_dates_from=ran.seed_chart.source_dates_from))  # fmt: skip
    with pytest.raises(individual.IndividualError, match=r"\['seed_chart'\]"):
        individual.check_config(other, version)
