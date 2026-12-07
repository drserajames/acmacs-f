"""Pinned map inputs (af.map.pins) and the orientation a chart records: a round reproduced by
styling the charts it shipped, each named with its sha1 in the round's pin table. Synthetic,
invented names only."""

from __future__ import annotations

import datetime as dt
import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from af.chart.ace import write_chart
from af.map.build import BuildError, orientation_for, title_lab
from af.map.config import Defaults, MapConfig, MapsConfig, RotationConfig, WindowConfig
from af.map.orient import RECORDED_SOURCE, decompose, recorded
from af.map.pins import PinError, PinsConfig, pinned_chart, read_table, verify
from af.map.roundconfig import ConfigError, load_maps_config
from af.map.viewport import from_y_down
from af.report.compare import aggregate, run
from af.report.compare.maps import compare as compare_maps
from af.report.figures import Resolved
from af.report.i7 import Figure
from af.report.provenance import collect

from .test_move_to import TRUE, _chart
from .test_roundconfig import GOOD, write

HEADER = "folder\tkind\tfinal_chart\tfinal_sha1\n"


def _table(tmp_path: Path, rows: str, header: str = HEADER) -> PinsConfig:
    path = tmp_path / "pins.tsv"
    path.write_text("# invented pins\n" + header + rows)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return PinsConfig(path, sha, tmp_path, "folder", "final_chart", "final_sha1")


def _chart_file(tmp_path: Path, name: str = "example-lab/final.ace") -> tuple[Path, str]:
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    write_chart(_chart(TRUE), path)
    return path, hashlib.sha1(path.read_bytes()).hexdigest()


def test_a_pinned_chart_is_read_from_its_row_and_checked(tmp_path: Path) -> None:
    path, sha1 = _chart_file(tmp_path)
    cfg = _table(tmp_path, f"example-lab\tfinal\texample-lab/final.ace\t{sha1}\n")
    rows = read_table(cfg)
    pinned = pinned_chart(cfg, rows, "example-lab")
    assert pinned.path == path and pinned.sha1 == sha1
    record = pinned.to_json()
    assert record["pin"] == {"table": str(cfg.path), "table_sha256": cfg.sha256,
                             "folder": "example-lab"}  # fmt: skip
    path.write_bytes(path.read_bytes() + b" ")  # the file changed after it was pinned
    with pytest.raises(PinError, match="has sha1"):
        verify(pinned)


def test_the_table_is_checked_against_the_sha256_the_config_names(tmp_path: Path) -> None:
    cfg = _table(tmp_path, "example-lab\tfinal\tx.ace\t" + "0" * 40 + "\n")
    with pytest.raises(PinError, match="sha256"):
        read_table(PinsConfig(cfg.path, "f" * 64, *list(vars(cfg).values())[2:]))


@pytest.mark.parametrize(
    ("rows", "header", "message"),
    [
        ("a\tk\tx.ace\t" + "0" * 40 + "\na\tk\ty.ace\t" + "1" * 40 + "\n", HEADER, "more than one"),
        ("", HEADER, "no rows"),
        ("a\tk\tx.ace\n", "folder\tkind\tfinal_chart\n", "no column final_sha1"),
    ],
)
def test_a_malformed_table_is_refused(tmp_path: Path, rows: str, header: str, message: str) -> None:
    with pytest.raises(PinError, match=message):
        read_table(_table(tmp_path, rows, header))


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("other-lab\tk\tx.ace\t" + "0" * 40, "no row for map folder"),
        ("example-lab\tk\t-\t" + "0" * 40, "names no chart"),
        ("example-lab\tk\tx.ace\tnot-a-sha1", "is no sha1"),
        ("example-lab\tk\tmissing.ace\t" + "0" * 40, "is missing"),
    ],
)
def test_a_bad_row_is_refused(tmp_path: Path, row: str, message: str) -> None:
    cfg = _table(tmp_path, row + "\n")
    with pytest.raises(PinError, match=message):
        pinned_chart(cfg, read_table(cfg), "example-lab")


def _pinned_config(tmp_path: Path, extra_map: str = "", defaults: str = "") -> str:
    _, sha1 = _chart_file(tmp_path)
    cfg = _table(tmp_path, f"example-lab\tfinal\texample-lab/final.ace\t{sha1}\n")
    text = GOOD.replace('layout_stand_in = "charts/example.ace"', "pinned = true" + extra_map, 1)
    text = text.replace('previous_round = "../previous"', defaults, 1)
    pins = (f'[pins]\npath = "pins.tsv"\nsha256 = "{cfg.sha256}"\nroot = "."\nkey = "folder"\n'
            'chart = "final_chart"\nsha1 = "final_sha1"\n\n')  # fmt: skip
    return text + "\n" + pins  # a table last: keys after it would be its own


def test_a_map_reads_its_pinned_chart_through_the_config(tmp_path: Path) -> None:
    config, _ = load_maps_config(write(tmp_path, _pinned_config(tmp_path)))
    (m,) = config.maps
    assert m.pinned is not None and m.layout_stand_in is None and m.chain is None
    assert m.pinned.path == (tmp_path / "example-lab/final.ace").resolve()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda t: t.split("[pins]")[0], r"needs the round's \[pins\]"),
        (lambda t: t.replace("pinned = true", 'pinned = "yes"'), "pinned must be true"),
        (lambda t: t.replace("pinned = true", 'pinned = true\nchain = "lab/x/merged"'),
         "exactly one of chain, layout_stand_in or pinned"),
        (lambda t: t.replace('sha256 = "', 'sha256 = "0'), "sha256"),
    ],
)  # fmt: skip
def test_a_bad_pinned_config_is_refused(tmp_path: Path, change, message: str) -> None:
    with pytest.raises((ConfigError, ValueError), match=message):
        load_maps_config(write(tmp_path, change(_pinned_config(tmp_path))))


def test_recorded_orientation_is_refused_beside_a_previous_round(tmp_path: Path) -> None:
    text = _pinned_config(tmp_path, defaults='orientation_reference = "recorded"')
    config, _ = load_maps_config(write(tmp_path, text))
    assert config.defaults.orientation_reference == "recorded"
    both = 'orientation_reference = "recorded"\nprevious_round = "../previous"'
    with pytest.raises(ConfigError, match="would be ignored"):
        load_maps_config(write(tmp_path, _pinned_config(tmp_path, defaults=both)))
    with pytest.raises(ConfigError, match="expected one of"):
        load_maps_config(
            write(tmp_path, _pinned_config(tmp_path, defaults='orientation_reference = "north"'))
        )


def _maps_config(reference: str) -> MapsConfig:
    defaults = Defaults(dt_since(), (WindowConfig("all", None),), orientation_reference=reference)
    return MapsConfig(defaults=defaults, frames=(), maps=())


def dt_since() -> dt.date:
    return dt.date(2020, 1, 1)


def test_a_recorded_orientation_draws_the_chart_as_the_round_drew_it() -> None:
    """ae and kateri draw ``layout @ t`` with y down; af draws y up. The drawn points must be the
    round's picture, so they are ``from_y_down(layout @ t)``: no fit, nothing else."""
    turn = math.radians(-150.0)
    t = np.array([[math.cos(turn), math.sin(turn)], [math.sin(turn), -math.cos(turn)]])  # a flip
    chart = _chart(TRUE, transformation=t)
    layout = chart.projections[0].layout
    cfg = MapConfig("example-lab", "clades", layout_stand_in=Path("unused.ace"))
    ori = orientation_for(chart, layout, cfg, _maps_config("recorded"), "clades")
    assert ori is not None
    drawn = layout @ ori.matrix + ori.translation
    np.testing.assert_allclose(drawn, from_y_down(layout @ t), atol=1e-12)
    report = ori.report()
    assert report["source"] == RECORDED_SOURCE
    assert report["transformation_det"] == pytest.approx(-1.0)
    assert (report["degrees"], report["reflected"]) == pytest.approx(decompose(ori.matrix))
    with_rotation = MapConfig(
        "example-lab", "clades", layout_stand_in=Path("unused.ace"),
        rotations=(RotationConfig("turn", "r", dt_since(), 10.0, "a-round"),),
    )  # fmt: skip
    with pytest.raises(BuildError, match="cannot apply on top"):
        orientation_for(chart, layout, with_rotation, _maps_config("recorded"), "clades")


def test_recorded_orientation_refuses_a_chart_that_records_none() -> None:
    """An af-built chart stores no transformation: "recorded" there would silently mean the
    optimiser's frame, not a round's hand orientation, so the build refuses it (rule 4)."""
    chart = _chart(TRUE)
    assert chart.projections[0].transformation is None
    cfg = MapConfig("example-lab", "clades", layout_stand_in=Path("unused.ace"))
    with pytest.raises(BuildError, match="stores no transformation"):
        orientation_for(chart, chart.projections[0].layout, cfg, _maps_config("recorded"), "clades")


def test_a_chart_with_no_transformation_is_drawn_y_up_from_its_layout() -> None:
    ori = recorded(None, "x", {})
    np.testing.assert_allclose(ori.matrix, np.diag([1.0, -1.0]))


@pytest.mark.parametrize(
    ("field", "labs", "title"),
    [
        ("LABX+Labx", {"LABX": "Labx"}, "Labx"),  # two spellings of one lab collapse
        ("LABX+LABY", {"LABX": "Labx", "LABY": "Laby"}, "Labx+Laby"),  # two labs stay two
        ("LABX", {"LABX": "Labx"}, "Labx"),
        ("LABX+Labx", {}, "LABX+Labx"),  # unnamed spellings are not guessed equal
    ],
)
def test_a_merged_lab_field_is_split_on_plus(field: str, labs: dict[str, str], title: str) -> None:
    assert title_lab(field, labs) == title


def test_rotation_and_reflection_are_unmeasured_when_the_orientation_is_recorded() -> None:
    """00-v25, 30 Nov 2026: a check whose input was copied from the reference never passes."""
    res: dict[str, Any] = {
        "antigens": {"jaccard": 1.0, "clade": {"adjusted_rand": 1.0}},
        "sera": {"jaccard": 1.0},
        "procrustes": {"rotation_deg": 0.0, "reflected": False, "p95": 0.0, "max": 0.0,
                       "frac_gt_1": 0.0, "rmsd": 0.0, "identical_layout": True,
                       "orientation": {"bulk": True, "recorded": {
                           "source": "recorded", "degrees": -150.0, "transformation_det": -1.0}}},
    }  # fmt: skip
    lim = run.MapLimits(rotation_deg_max=1.0)
    checks = {c["check"]: c for c in run.map_checks(res, lim)}
    for name in ("rotation deg", "reflected"):
        assert checks[name]["ok"] is None and checks[name]["value"] == 0.0  # the fit, kept
        assert "not evidence" in checks[name]["not_tested"]
        assert aggregate.cell_state(checks[name]) == "UNMEASURED"
    res["procrustes"]["orientation"]["recorded"] = None  # fitted: gated as before
    checks = {c["check"]: c for c in run.map_checks(res, lim)}
    assert checks["rotation deg"]["ok"] is True and checks["reflected"]["ok"] is True


def _resolved(slot: str, provenance: dict[str, Any]) -> Resolved:
    doc = {"placeholder": False, "title": slot, "provenance": provenance}
    return Resolved(slot, "v1", False, Figure(Path("f.pdf"), Path("f.i7.json"), doc))


def test_a_pinned_figure_is_listed_and_not_counted_as_not_from_the_store() -> None:
    """A pinned input is checked and recorded, so the report does not treat it as a stand-in
    (which needs allow_placeholders and prints DRAFT); it is listed as pinned, never silent."""
    pin = {
        "path": "x.ace",
        "sha1": "0" * 40,
        "sha256": "1" * 64,
        "pin": {"table": "pins.tsv", "table_sha256": "2" * 64, "folder": "example-lab"},
    }
    figs = {
        "map/pinned/all": _resolved("map/pinned/all", {"inputs": {"chart": pin}}),
        "map/standin/all": _resolved(
            "map/standin/all",
            {"inputs": {"chart": {"path": "y.ace", "sha256": "3" * 64}},
             "stand_in": {"layout": "y.ace"}},
        ),
        "map/both/all": _resolved(  # a pin record beside a stand-in is still a stand-in
            "map/both/all", {"inputs": {"chart": pin}, "stand_in": {"layout": "x.ace"}}
        ),
    }  # fmt: skip
    use = collect(figs)
    assert use.pinned_inputs == ["map/pinned/all"]
    assert sorted(use.not_from_store) == ["map/both/all", "map/standin/all"]
    assert use.to_json()["pinned_inputs"] == ["map/pinned/all"]


def test_the_comparison_carries_a_recorded_orientation_from_the_new_figure() -> None:
    def doc(orientation: dict[str, Any] | None) -> dict[str, Any]:
        pts = [{"id": f"ag{i}", "name": f"A(H9N9)/EXAMPLETOWN/{i}/2020", "passage_class": "cell",
                "xy": [float(i), float(i % 3)], "shown": True, "in_viewport": True,
                "clade": None, "colour": None, "greyed": False} for i in range(6)]  # fmt: skip
        m: dict[str, Any] = {"antigens": pts, "sera": [], "y_axis": "up"}
        if orientation is not None:
            m["orientation"] = orientation
        return {"title": "t", "map": m, "provenance": {}}

    rec = {"source": RECORDED_SOURCE, "degrees": 30.0, "transformation_det": 1.0}
    res = compare_maps(doc(None), doc(rec))
    assert res["procrustes"]["orientation"]["recorded"] == rec
    fitted = compare_maps(doc(None), doc({"reference": "x", "degrees": 3.0}))
    assert fitted["procrustes"]["orientation"]["recorded"] is None
