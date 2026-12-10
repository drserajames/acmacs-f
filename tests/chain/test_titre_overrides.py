"""Named per-source titre overrides (af.chain.titre_overrides, Q605): the mechanism, then the
round merge's use of it. Invented names only (acmacs-f is public)."""

import json

import pytest

from af.chain import titre_overrides as to
from af.chain.config import ChainConfigError
from af.chart.ace import read_chart
from af.chart.model import Antigen, Chart, Serum, Titres, empty_table
from af.chart.titre import Titre, TitreType

from .test_round_merge import GROUP, REPEATING, area, load, run, tid, write_round  # noqa: F401

# serum 0 of the synthetic store tables (tests/chain/test_tables.py::make_table)
IDENT = ("TEST-SR-1", "LOT1")


def row(**kw) -> str:
    fields = {
        "name": "low-titres",
        "tables": GROUP,
        "serum": f'{{ name = "{IDENT[0]}", serum_id = "{IDENT[1]}" }}',
        "when": "{ below = 80 }",
        "then": '"missing"',
        "reason": '"test"',
        "decided": '"test"',
    }
    fields |= {k: v for k, v in kw.items()}
    body = "".join(
        f"{k} = {v if k in ('serum', 'when', 'then', 'reason', 'decided') else json.dumps(v)}\n"
        for k, v in fields.items()
    )
    return "[[override]]\n" + body


def write_file(a, *rows: str, name="overrides.toml"):
    path = a.root / name
    path.write_text("\n".join(rows))
    return path


def with_overrides(a, variant, path, sources=None, expected=4):
    return write_round(
        a, variant, "tables-scratch", sources or [tid(0), tid(1), tid(2), tid(1)], expected,
        previous=False, table_lines=f'[titres]\noverrides = "{path}"\n',
    )  # fmt: skip


def mixed_chart(*serum_ids: str) -> Chart:
    """Three antigens x len(serum_ids) sera: a regular low, a regular high, a `<` and a `>` col."""
    texts = [["20", "160", "<10", ">1280", "*"]] * len(serum_ids)
    table = empty_table(5, len(serum_ids))
    for j, col in enumerate(texts):
        for i, t in enumerate(col):
            table[i][j] = Titre.parse(t)
    return Chart(
        {"V": "A(H9N2)", "A": "HI", "l": "TEST", "D": "20210101"},
        [Antigen(name=f"TEST-A{i}", passage="E1") for i in range(5)],
        [Serum(name="TEST-SR-1", serum_id=s, passage="E1") for s in serum_ids],
        Titres(table),
    )


def override(**kw) -> to.TitreOverride:
    when = kw.pop("when", to.When(below=80))
    return to.TitreOverride(
        name="r", tables=GROUP, serum=to.SerumIdentity(*IDENT), when=when,
        reason="test", decided="test", **kw,
    )  # fmt: skip


# ----------------------------------------------------------------------
# the conditions, each counted on its own


def test_each_limb_is_counted_separately_and_missing_is_never_touched():
    chart, [rep] = to.apply((override(when=to.When(below=80, non_regular="missing")),),
                            mixed_chart("LOT1"))  # fmt: skip
    col = [str(chart.titres.table[i][0]) for i in range(5)]
    assert col == ["*", "160", "*", "*", "*"]
    assert rep["by_condition"] == {"below": 1, "non_regular": 2}
    assert rep["titres_changed"] == 3 and rep["sera_matched"] == 1  # the `*` cell is not counted


def test_below_alone_leaves_thresholded_titres_alone():
    chart, [rep] = to.apply((override(),), mixed_chart("LOT1"))
    assert [str(chart.titres.table[i][0]) for i in range(5)] == ["*", "160", "<10", ">1280", "*"]
    assert rep["by_condition"] == {"below": 1}


def test_above_takes_regular_titres_over_the_value():
    chart, [rep] = to.apply((override(when=to.When(above=100)),), mixed_chart("LOT1"))
    assert [str(chart.titres.table[i][0]) for i in range(5)] == ["20", "*", "<10", ">1280", "*"]
    assert rep["by_condition"] == {"above": 1}


def test_other_sera_and_the_input_chart_are_untouched():
    src = mixed_chart("LOT1", "LOT2")
    chart, _ = to.apply((override(),), src)
    assert str(chart.titres.table[0][1]) == "20"  # LOT2
    assert str(src.titres.table[0][0]) == "20"  # the caller's chart is not edited in place


def test_a_serum_is_matched_by_name_and_id_not_either():
    chart = mixed_chart("LOT1")
    chart.sera[0].name = "TEST-SR-OTHER"
    _, [rep] = to.apply((override(),), chart)
    assert rep["sera_matched"] == 0 and rep["titres_changed"] == 0


def test_a_table_holding_the_identity_twice_is_an_error():
    with pytest.raises(to.OverrideError, match="2 sera in one table"):
        to.apply((override(),), mixed_chart("LOT1", "LOT1"))


def test_layers_are_edited_with_the_table():
    chart = mixed_chart("LOT1")
    chart.titres.layers = [{(0, 0): Titre.parse("20"), (1, 0): Titre.parse("160")}]
    out, _ = to.apply((override(),), chart)
    assert out.titres.layers == [{(1, 0): Titre.parse("160")}]


@pytest.mark.parametrize(
    "kw, message",
    [
        ({}, "no condition"),
        ({"below": 0}, "whole number"),
        ({"non_regular": "keep"}, 'must be "missing"'),
    ],
)
def test_a_condition_must_be_stated_and_sound(kw, message):
    with pytest.raises(to.OverrideError, match=message):
        to.When(**kw)


def test_only_missing_is_a_known_outcome():
    with pytest.raises(to.OverrideError, match='then must be "missing"'):
        override(then="0")


def test_a_row_needs_a_reason_and_a_complete_identity():
    with pytest.raises(to.OverrideError, match="reason"):
        to.TitreOverride("n", GROUP, to.SerumIdentity(*IDENT), to.When(below=1), "", "x")
    with pytest.raises(to.OverrideError, match="serum_id"):
        to.TitreOverride("n", GROUP, to.SerumIdentity("TEST", ""), to.When(below=1), "r", "x")


# ----------------------------------------------------------------------
# the file


def test_the_file_is_pinned_and_only_this_groups_rows_apply(area):  # noqa: F811
    path = write_file(area, row(), row(name="elsewhere", tables="some-other-group"))
    found = to.load(path, GROUP)
    assert [r.name for r in found.rows] == ["low-titres"] and found.elsewhere == 1
    assert found.sha256 == to.sha256_path(path)


def test_a_file_with_no_row_for_the_group_is_an_error(area):  # noqa: F811
    with pytest.raises(to.OverrideError, match="no override row is for table group"):
        to.load(write_file(area, row(tables="some-other-group")), GROUP)


def test_names_are_unique(area):  # noqa: F811
    with pytest.raises(to.OverrideError, match="not unique"):
        to.load(write_file(area, row(), row()), GROUP)


def test_an_unknown_key_is_refused(area):  # noqa: F811
    with pytest.raises(Exception, match="colour"):
        to.load(write_file(area, row(colour="red")), GROUP)


# ----------------------------------------------------------------------
# the round merge


def test_the_edit_is_in_the_layer_it_belongs_to_and_counted(area):  # noqa: F811
    path = with_overrides(area, "ov", write_file(area, row()))
    [result] = run(area, path)
    rec = result.record["titre_overrides"]
    # every one of the 4 listed occurrences (a repeat is merged as listed) holds the serum
    assert rec[0]["sera_matched"] == 1 and rec[0]["tables_holding"] == 4
    assert rec[0]["titres_changed"] > 0 and set(rec[0]["by_condition"]) == {"below"}
    merged = read_chart(area.root / "out" / "steps" / "0000" / "merge.ace")
    j = next(k for k, s in enumerate(merged.sera) if (s.name, s.serum_id) == IDENT)
    edited = [t for layer in merged.titres.layers for (_, c), t in layer.items() if c == j]
    assert all(t.type != TitreType.REGULAR or t.value >= 80 for t in edited)


def test_a_round_without_the_key_has_no_record_and_keeps_its_steps(area):  # noqa: F811
    plain = write_round(area, "ov", "tables-scratch", [tid(0), tid(1)], 2, previous=False)
    [result] = run(area, plain)
    assert "titre_overrides" not in result.record
    doc = json.loads((area.root / "out" / "chain.json").read_text())
    assert "titre_overrides" not in doc["config"]


def test_a_row_matching_no_serum_is_refused_before_running(area):  # noqa: F811
    bad = write_file(area, row(serum='{ name = "TEST-SR-9", serum_id = "LOT9" }'))
    with pytest.raises(ChainConfigError, match="match no serum in any source table: low-titres"):
        load(area, with_overrides(area, "ov", bad))


def test_an_optional_row_matching_nothing_is_allowed_and_counted_zero(area):  # noqa: F811
    ok = write_file(area, row(serum='{ name = "TEST-SR-9", serum_id = "LOT9" }', optional=True))
    [result] = run(area, with_overrides(area, "ov", ok))
    assert result.record["titre_overrides"][0]["sera_matched"] == 0
    assert result.record["titre_overrides"][0]["titres_changed"] == 0


def test_a_changed_threshold_remakes_the_step_and_a_moved_file_does_not(area):  # noqa: F811
    first = with_overrides(area, "ov", write_file(area, row()))
    assert [r.reused for r in run(area, first)] == [False]
    moved = with_overrides(area, "ov", write_file(area, row(), name="elsewhere.toml"))
    assert [r.reused for r in run(area, moved)] == [True]
    changed = with_overrides(
        area, "ov", write_file(area, row(when="{ below = 160 }"), name="changed.toml")
    )
    assert [r.reused for r in run(area, changed)] == [False]


def test_the_file_is_recorded_pinned_in_the_config_and_published_as_an_input(area):  # noqa: F811
    from af.chain.roundmerge import main
    from af.store.store import Store

    path = write_file(area, row())
    round_file = with_overrides(area, "ov", path)
    assert main([str(round_file), str(area.run)]) == 0
    store = Store.open(area.root / "store")
    version = store.resolve(store.current("chains", f"{DATASET_FOR_PUBLISH}/ov"))
    doc = json.loads((version / "chain.json").read_text())
    assert doc["config"]["titre_overrides"]["sha256"] == to.sha256_path(path)
    prov = json.loads((version / "PROVENANCE.json").read_text())
    assert any(i.get("external", {}).get("sha256") == to.sha256_path(path) for i in prov["inputs"])


from .test_tables import DATASET as DATASET_FOR_PUBLISH  # noqa: E402
