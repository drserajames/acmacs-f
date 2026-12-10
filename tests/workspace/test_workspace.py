"""af.workspace: af.toml, status across the rounds, the plans of --go, the staged versions."""

from pathlib import Path

import pytest

from af.store import Store
from af.workspace import WorkspaceError, load_workspace
from af.workspace.place import held, staged
from af.workspace.plan import PlanError, check_go, keep, plan_id
from af.workspace.status import dataset_rows, render, round_pins

from ..round.helpers import publish
from .helpers import make_workspace, stage


def test_af_toml_loads_and_resolves_its_paths(tmp_path: Path) -> None:
    w = make_workspace(tmp_path)
    space = load_workspace(w["ws"] / "af.toml")
    assert space.config.paths.tables_config == w["ws"] / "tables.toml"
    assert space.config.paths.plans == w["ws"] / "ops-plans"
    assert space.place_flags() == ["--marker", "TEST-STORE"]
    assert space.vocabulary.means("neut") == {"neut", "fra", "prn", "hint"}


@pytest.mark.parametrize(
    ("place", "said"),
    [
        ('marker = "X"\nlive = true', "exactly one"),
        ("live = false", "exactly one"),
    ],
)
def test_place_names_a_marker_or_live_never_both_or_neither(tmp_path: Path, place, said) -> None:
    w = make_workspace(tmp_path, place=place)
    with pytest.raises(WorkspaceError, match=said):
        load_workspace(w["ws"] / "af.toml")


def test_a_bad_release_or_a_relative_site_path_is_refused(tmp_path: Path) -> None:
    w = make_workspace(tmp_path)
    path = w["ws"] / "af.toml"
    text = path.read_text()
    path.write_text(text.replace('release = "0123456789ab"', 'release = "latest"'))
    with pytest.raises(WorkspaceError, match="release"):
        load_workspace(path)
    path.write_text(text.replace('synced = "/site/synced"', 'synced = "synced"'))
    with pytest.raises(WorkspaceError, match="synced"):
        load_workspace(path)


def test_status_names_the_round_that_pins_an_older_version(tmp_path: Path) -> None:
    w = make_workspace(tmp_path)
    store = Store.open(w["store"])
    newer = publish(store, "labb/h3-prn-labb/main", "again")
    pins = round_pins(tmp_path / "rounds")
    rows = {r.dataset: r for r in dataset_rows(w["store"], pins)}
    moved = rows["chains/labb/h3-prn-labb/main"]
    assert moved.current == newer
    assert moved.older == ["round"]
    assert rows["chains/laba/h3-hint-laba/main"].older == []
    text = render(list(rows.values()), pins)
    assert "round pins " + w["versions"]["chains/labb/h3-prn-labb/main"] in text
    assert "older than CURRENT" in text
    assert text.rstrip().endswith("pinning older versions: round")


def test_a_round_that_does_not_load_is_named_not_skipped(tmp_path: Path) -> None:
    w = make_workspace(tmp_path)
    broken = tmp_path / "rounds" / "broken"
    broken.mkdir()
    (broken / "round.toml").write_text('release = "nope"\n')
    pins = round_pins(tmp_path / "rounds")
    assert set(pins.pins) == {"round"}
    assert "broken" in pins.unreadable
    text = render(dataset_rows(w["store"], pins), pins)
    assert "ROUND NOT READ: broken" in text
    assert "1 not read" in text


def test_a_pinned_dataset_the_store_lacks_is_a_row(tmp_path: Path) -> None:
    w = make_workspace(tmp_path)
    path = tmp_path / "rounds" / "round" / "round.toml"
    path.write_text(
        path.read_text().replace(
            "[pins]\n", '[pins]\n"chains/labz/h3-fra-labz/main" = "%s"\n' % ("0" * 16)
        )
    )
    rows = {r.dataset: r for r in dataset_rows(w["store"], round_pins(tmp_path / "rounds"))}
    assert rows["chains/labz/h3-fra-labz/main"].current is None
    assert rows["chains/labz/h3-fra-labz/main"].older == ["round"]


def test_a_plan_id_is_its_text_and_go_must_match_it(tmp_path: Path) -> None:
    text = "af place\nrelease 0123456789ab\n"
    kept = keep(tmp_path / "plans", "place", text)
    assert kept.name == f"place-{plan_id(text)}.txt"
    assert keep(tmp_path / "plans", "place", text) == kept  # the same plan twice is one file
    check_go(plan_id(text), text)
    with pytest.raises(PlanError, match="something changed"):
        check_go(plan_id(text), text + "  PLACE one more\n")
    with pytest.raises(PlanError, match="12-character"):
        check_go("yes", text)


def test_staged_versions_are_found_finished_or_not_and_held_is_the_stores(tmp_path: Path) -> None:
    w = make_workspace(tmp_path)
    stage(w["staging"], "chains", "laba/h3-hint-laba/main", "1" * 16)
    stage(w["staging"], "chains", "labb/h3-prn-labb/main", "2" * 16, done=False)
    have = w["versions"]["chains/laba/h3-hint-laba/main"]
    stage(w["staging"], "chains", "laba/h3-hint-laba/main", have)
    found = staged(w["staging"])
    assert [(s.label, s.done) for s in found] == [
        (f"chains/laba/h3-hint-laba/main@{'1' * 16}", True),
        (f"chains/laba/h3-hint-laba/main@{have}", True),
        (f"chains/labb/h3-prn-labb/main@{'2' * 16}", False),
    ]
    assert all(s.manifest_sha256 for s in found)
    assert [held(w["store"], s) for s in found] == [False, True, False]
    assert staged(tmp_path / "nowhere") == []


def test_the_data_repos_af_toml_says_neut_is_fra_prn_and_hint(af_data: Path) -> None:
    """Q627 (b), Sarah: neut = fra, prn, hint, in the standing workspace's own af.toml."""
    path = af_data / "af.toml"
    if not path.is_file():
        pytest.skip(f"{path} not there yet")
    space = load_workspace(path)
    assert space.vocabulary.means("neut") == {"neut", "fra", "prn", "hint"}
