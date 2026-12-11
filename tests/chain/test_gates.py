"""af.chain.gates: the chain gate passes each chain shape and fails each way a chain can be wrong.

Every chain here is written by hand (chain.json, step records, chosen charts) with invented
names: the gate reads those artefacts and nothing else, so the shapes can be exact.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from af.chain import gates
from af.chain.publish import publish_chain
from af.chart.ace import write_chart
from af.chart.model import Antigen, Chart, Serum, Titres, empty_table
from af.chart.titre import Titre
from af.store import Store, StoreError

DATASET = "testlab/h9-hi-test/main"
Steps = list[tuple[dict[str, Any], Chart]]


def _chart(antigens: int, sera: int, layers: int, empty: int = 0) -> Chart:
    """A chart holding ``layers`` source tables (0: a single table, which stores none)."""
    table = empty_table(antigens, sera)
    table[0][0] = Titre.parse("40")
    stored = [{(0, 0): Titre.parse("40")} for _ in range(layers - empty)] + [{}] * empty
    return Chart(
        info={"V": "A(H9N2)", "A": "HI", "l": "TEST", "r": "turkey"},
        antigens=[Antigen(name=f"TEST-{i + 1}", passage="E1") for i in range(antigens)],
        sera=[
            Serum(name=f"TEST-{j + 1}", serum_id=f"F{j + 1:03d}", species="FERRET")
            for j in range(sera)
        ],
        titres=Titres(table, stored),
    )


def _write(
    root: Path,
    *,
    tables: int,
    steps: Steps,
    mode: str = "chain",
    complete: bool = True,
    config: dict[str, Any] | None = None,
) -> Path:
    """A chain directory: chain.json, steps/NNNN/{step.json,chosen.ace}, a review page, and one
    small file per selected table (publish records each as an input)."""
    root.mkdir(parents=True)
    inputs = root.parent / f"{root.name}-inputs"
    inputs.mkdir()
    selected = []
    for k in range(tables):
        path = inputs / f"h9-hi-test-{k:04d}.ace"
        path.write_text(str(k))
        selected.append({"table_id": f"h9-hi-test-{k:04d}", "path": str(path)})
    listed = []
    for index, (record, chart) in enumerate(steps):
        directory = root / "steps" / f"{index:04d}"
        directory.mkdir(parents=True)
        (directory / "step.json").write_text(json.dumps({"index": index, **record}))
        write_chart(chart, directory / "chosen.ace")
        listed.append(
            {
                "index": index,
                "directory": f"steps/{index:04d}",
                "table_id": record.get("table_id", f"h9-hi-test-{index:04d}"),
                "chosen": "incremental",
                "chosen_file": "chosen.ace",
                "reused": False,
            }
        )
    doc = {
        "mode": mode,
        "config": {"name": "h9-hi-test", "tables": selected, **(config or {})},
        "optimiser": "stub",
        "complete": complete,
        "steps": listed,
    }
    (root / "chain.json").write_text(json.dumps(doc))
    (root / "review").mkdir()
    (root / "review" / "index.html").write_text("<html></html>")
    return root


def _ids(root: Path) -> list[str]:
    return [
        t["table_id"] for t in json.loads((root / "chain.json").read_text())["config"]["tables"]
    ]


def _finished(root: Path, sources: int | None = None) -> gates.Report:
    ids = _ids(root)
    return gates.finished(
        root,
        sources=len(ids) if sources is None else sources,
        digest=gates.selection_digest(ids),
    )


# ---------------------------------------------------------------------- the four shapes


def unseeded(root: Path, n: int = 4) -> Path:
    """Step 0 is the first table (a single-table chart, no layers); each later step adds one."""
    steps: Steps = [({"table_id": "h9-hi-test-0000"}, _chart(5, 2, 0))]
    steps += [({}, _chart(5 + k, 2, k + 1)) for k in range(1, n)]
    return _write(root, tables=n, steps=steps)


def bridged(root: Path) -> Path:
    """A seed already holding 9 of 13 sources as 20 layers (2 more are af-only, left out), then
    2 steps: 20 + 2 = 22 layers, where seed + sources would want 33."""
    seed: dict[str, Any] = {
        "table_id": "seed.ace",
        "layers": {"layers": 20, "source_tables": 9},
        "bridge": {"tables": {"in_seed": 9, "af_only": 2, "post_seed": 2}},
    }
    steps: Steps = [(seed, _chart(30, 4, 20)), ({}, _chart(31, 4, 21)), ({}, _chart(33, 5, 22))]
    return _write(
        root, tables=13, steps=steps, config={"seed_chart": {"af_only_tables": "leave-out"}}
    )


def round_merge(root: Path) -> Path:
    """A seed of 20 layers, then one step consuming 6 sources: 26 layers, where
    step 0 + (steps - 1) would want 21. Its bridge counts the whole dataset, not the selection."""
    seed: dict[str, Any] = {
        "table_id": "seed.ace",
        "layers": {"layers": 20, "source_tables": 20},
        "bridge": {"tables": {"in_seed": 20, "af_only": 0, "post_seed": 6}},
    }
    sources = [f"h9-hi-test-{k:04d}" for k in range(6)]
    steps: Steps = [(seed, _chart(30, 4, 20)), ({"sources": sources}, _chart(36, 4, 26))]
    return _write(root, tables=6, steps=steps, mode="round_merge")


def merge_all(root: Path) -> Path:
    """Every source merged in step 0, the only step."""
    ids = [f"h9-hi-test-{k:04d}" for k in range(7)]
    return _write(root, tables=7, steps=[({"merge_all": ids}, _chart(12, 3, 7))], mode="merge_all")


SHAPES = {"unseeded": unseeded, "bridged": bridged, "round_merge": round_merge}
SHAPES["merge_all"] = merge_all


@pytest.mark.parametrize("shape", SHAPES)
def test_every_shape_passes(tmp_path: Path, shape: str) -> None:
    report = _finished(SHAPES[shape](tmp_path / shape))
    assert report.passed, report.text()
    assert report.verdict == gates.PASS


def test_the_cases_separate_the_rules(tmp_path: Path) -> None:
    """The shapes above are only evidence if the shortcuts get them wrong."""
    b = json.loads((bridged(tmp_path / "b") / "chain.json").read_text())
    assert 20 + len(b["config"]["tables"]) != 22  # seed + sources overcounts a bridged seed
    r = json.loads((round_merge(tmp_path / "r") / "chain.json").read_text())
    assert 20 + len(r["steps"]) - 1 != 26  # step 0 + (steps - 1) undercounts a round merge


# ---------------------------------------------------------------------- each failure


def _failed(report: gates.Report, name: str) -> None:
    assert not report.passed
    assert any(line.startswith(name) for line in report.failed), report.text()


def test_sources_not_the_pinned_count(tmp_path: Path) -> None:
    _failed(_finished(unseeded(tmp_path / "c"), sources=5), "sources")


def test_selection_digest(tmp_path: Path) -> None:
    root = unseeded(tmp_path / "c")
    report = gates.finished(root, sources=4, digest=gates.selection_digest(["other"]))
    _failed(report, "selection digest")


def test_incomplete(tmp_path: Path) -> None:
    root = tmp_path / "c"
    _write(root, tables=1, steps=[({}, _chart(3, 1, 0))], complete=False)
    _failed(_finished(root), "complete")


def test_a_layer_short(tmp_path: Path) -> None:
    root = tmp_path / "c"
    steps: Steps = [({}, _chart(5, 2, 0)), ({}, _chart(6, 2, 2)), ({}, _chart(7, 2, 2))]
    _write(root, tables=3, steps=steps)
    _failed(_finished(root), "layers")


def test_round_merge_short_of_its_sources(tmp_path: Path) -> None:
    root = tmp_path / "c"
    seed: dict[str, Any] = {"layers": {"layers": 20}}
    sources = [f"h9-hi-test-{k:04d}" for k in range(6)]
    _write(
        root, tables=6, steps=[(seed, _chart(30, 4, 20)), ({"sources": sources}, _chart(36, 4, 25))]
    )
    _failed(_finished(root), "layers")


def test_step_0_not_what_it_records(tmp_path: Path) -> None:
    root = tmp_path / "c"
    _write(root, tables=1, steps=[({"layers": {"layers": 20}}, _chart(30, 4, 19))])
    _failed(_finished(root), "step 0 tables")


def test_ends_smaller_than_it_began(tmp_path: Path) -> None:
    root = tmp_path / "c"
    _write(root, tables=2, steps=[({}, _chart(9, 3, 0)), ({}, _chart(8, 3, 2))])
    _failed(_finished(root), "antigens, last vs first step")


def test_bridge_does_not_account_for_the_sources(tmp_path: Path) -> None:
    root = tmp_path / "c"
    seed: dict[str, Any] = {
        "layers": {"layers": 20},
        "bridge": {"tables": {"in_seed": 9, "af_only": 1, "post_seed": 2}},
    }
    steps: Steps = [(seed, _chart(30, 4, 20)), ({}, _chart(31, 4, 21)), ({}, _chart(33, 5, 22))]
    _write(root, tables=13, steps=steps, config={"seed_chart": {"af_only_tables": "leave-out"}})
    _failed(_finished(root), "bridge accounting")


def test_missing_step_record_fails_not_skips(tmp_path: Path) -> None:
    root = unseeded(tmp_path / "c")
    (root / "steps" / "0002" / "step.json").unlink()
    _failed(_finished(root), "step.json")


def test_unreadable_chart_fails_not_crashes(tmp_path: Path) -> None:
    root = unseeded(tmp_path / "c")
    (root / "steps" / "0003" / "chosen.ace").write_bytes(b"\xfd7zXZ truncated")
    _failed(_finished(root), "last chosen map")


def test_no_chain_json(tmp_path: Path) -> None:
    (tmp_path / "c").mkdir()
    _failed(_finished_empty(tmp_path / "c"), "chain.json")


def _finished_empty(root: Path) -> gates.Report:
    return gates.finished(root, sources=1, digest=gates.selection_digest([]))


def test_an_empty_layer_is_reported_not_failed(tmp_path: Path) -> None:
    root = tmp_path / "c"
    _write(root, tables=3, steps=[({"merge_all": ["a", "b", "c"]}, _chart(6, 2, 3, empty=1))])
    report = _finished(root)
    assert report.passed, report.text()
    assert "  INFO     layers carrying no titre = 1 (reported, no limit)" in report.lines


# ---------------------------------------------------------------------- published


def _published(tmp_path: Path) -> tuple[Store, Any]:
    store = Store.create(tmp_path / "store")
    ref = publish_chain(store.root, DATASET, unseeded(tmp_path / "c"), parent=None)
    return store, ref


def test_published_passes(tmp_path: Path) -> None:
    store, ref = _published(tmp_path)
    report = gates.published(store, ref, sources=4, previous=None)
    assert report.passed, report.text()


def test_published_is_the_previous_version(tmp_path: Path) -> None:
    """The false pass this gate exists for: reading the version the job was to replace."""
    store, ref = _published(tmp_path)
    _failed(gates.published(store, ref, sources=4, previous=ref.version), "published version")


def test_published_is_not_current(tmp_path: Path) -> None:
    store, old = _published(tmp_path)
    publish_chain(store.root, DATASET, bridged(tmp_path / "next"), parent=old.version)
    _failed(gates.published(store, old, sources=4, previous=None), "CURRENT")


def test_published_file_changed_since_its_manifest(tmp_path: Path) -> None:
    store, ref = _published(tmp_path)
    chart = store.version_dir(ref) / "steps" / "0003" / "chosen.ace"
    chart.chmod(0o644)
    chart.write_bytes(chart.read_bytes() + b"\0")
    _failed(gates.published(store, ref, sources=4, previous=None), "manifest")


# ---------------------------------------------------------------------- extended bridged chains


def _extended(root: Path, *, runs: list[int], mode: str = "leave-out", extra: int = 0) -> Path:
    """The bridged seed of ``bridged`` (9 in seed, 2 af-only, 2 after it), carried untouched,
    then one step per table added in each later run (``runs``: tables added per run). Step 0's
    record is never rewritten: an extension reuses it (af.chain.carry, af.chain.append).
    ``extra``: selected tables that neither the seed holds nor a step consumed."""
    seed: dict[str, Any] = {
        "table_id": "seed.ace",
        "layers": {"layers": 20, "source_tables": 9},
        "bridge": {"tables": {"in_seed": 9, "af_only": 2, "post_seed": 2}},
    }
    held, stepped = (11, 2) if mode == "leave-out" else (9, 4)
    later = stepped + sum(runs)
    steps: Steps = [(seed, _chart(30, 4, 20))]
    steps += [({}, _chart(30 + k, 4, 20 + k)) for k in range(1, later + 1)]
    config = {"seed_chart": {"af_only_tables": mode}}
    return _write(root, tables=held + later + extra, steps=steps, config=config)


@pytest.mark.parametrize("runs", [[4], [4, 3], [1, 1, 5]], ids=["once", "twice", "three-times"])
def test_an_extended_chain_passes(tmp_path: Path, runs: list[int]) -> None:
    """One extension of a bridged chain, an extension of an extended one, and three: step 0's
    record still says 9 + 2 + 2, and every added table is counted from the step records."""
    report = _finished(_extended(tmp_path / "c", runs=runs))
    assert report.passed, report.failed
    assert any(f"added since step 0 was made = {sum(runs)}" in line for line in report.lines)


def test_an_extended_chain_whose_af_only_tables_are_stepped(tmp_path: Path) -> None:
    report = _finished(_extended(tmp_path / "c", runs=[3], mode="append"))
    assert report.passed, report.failed
    assert any("added since step 0 was made = 3" in line for line in report.lines)


def test_an_unextended_bridged_chain_reports_nothing_added(tmp_path: Path) -> None:
    report = _finished(_extended(tmp_path / "c", runs=[]))
    assert report.passed, report.failed
    assert any("added since step 0 was made = 0" in line for line in report.lines)


@pytest.mark.parametrize("runs", [[], [4, 3]], ids=["unextended", "extended-twice"])
def test_a_selected_table_no_step_consumed(tmp_path: Path, runs: list[int]) -> None:
    _failed(_finished(_extended(tmp_path / "c", runs=runs, extra=1)), "bridge accounting")


def test_fewer_later_steps_than_step_0_stepped(tmp_path: Path) -> None:
    """One later step where the bridge stepped two: a table was dropped, not added."""
    root = tmp_path / "c"
    seed: dict[str, Any] = {
        "layers": {"layers": 20},
        "bridge": {"tables": {"in_seed": 9, "af_only": 2, "post_seed": 2}},
    }
    steps: Steps = [(seed, _chart(30, 4, 20)), ({}, _chart(31, 4, 21))]
    _write(root, tables=12, steps=steps, config={"seed_chart": {"af_only_tables": "leave-out"}})
    _failed(_finished(root), "bridge, later steps cover step 0's stepped tables")


def test_af_only_mode_not_recorded_is_missing_not_passed(tmp_path: Path) -> None:
    root = _extended(tmp_path / "c", runs=[4])
    doc = json.loads((root / "chain.json").read_text())
    del doc["config"]["seed_chart"]
    (root / "chain.json").write_text(json.dumps(doc))
    _failed(_finished(root), "bridge accounting")


@pytest.mark.parametrize(
    ("in_seed", "post_seed", "added", "sources"),
    [(135, 6, 4, 145), (44, 14, 17, 75)],
    ids=["as-the-niid-append-failed", "as-the-h3gp-append-failed"],
)
def test_the_shapes_the_step_0_only_form_refused(
    tmp_path: Path, in_seed: int, post_seed: int, added: int, sources: int
) -> None:
    """The two shapes that failed the step-0-only form on 9 Dec 2026 (135 + 0 + 6 against 145
    sources, 44 + 0 + 14 against 75). Counts only; no real dataset, table or point is named.
    Each passes now, reports exactly the tables added, and fails again without the later steps."""
    root = tmp_path / "c"
    seed: dict[str, Any] = {
        "layers": {"layers": 20},
        "bridge": {"tables": {"in_seed": in_seed, "af_only": 0, "post_seed": post_seed}},
    }
    steps: Steps = [(seed, _chart(30, 4, 20))]
    steps += [({}, _chart(30 + k, 4, 20 + k)) for k in range(1, post_seed + added + 1)]
    _write(
        root,
        tables=sources,
        steps=steps,
        config={"seed_chart": {"af_only_tables": "leave-out"}},
    )
    report = _finished(root)
    assert report.passed, report.failed
    assert any(f"added since step 0 was made = {added}" in line for line in report.lines)
    assert any(f"{in_seed} held at step 0" in line for line in report.lines)


def test_a_chain_publishes_only_onto_the_head_it_started_from(tmp_path: Path) -> None:
    """Q713: a run that started before another version landed is refused, not stacked on it."""
    store, first = _published(tmp_path)
    with pytest.raises(StoreError, match="another publish landed first"):
        publish_chain(store.root, DATASET, bridged(tmp_path / "next"), parent=None)
    assert store.current("chains", DATASET) == first


def test_a_run_carries_from_the_head_it_read_not_a_later_current(tmp_path: Path) -> None:
    """07's review: continuation read CURRENT again after the run read its head, so a version
    landing in between was carried from while the run published onto the other."""
    from types import SimpleNamespace

    from af.chain import carry

    store, first = _published(tmp_path)
    head = store.head("chains", DATASET)
    publish_chain(store.root, DATASET, bridged(tmp_path / "next"), parent=first.version)
    cfg = SimpleNamespace(
        options=SimpleNamespace(merge_all=False), append_published=None, tables_source=None
    )
    continues = carry.continuation(store.root, DATASET, cfg, head=head)
    assert continues is not None and continues.published.version == first.version
    assert carry.continuation(store.root, DATASET, cfg, head=None) is None
