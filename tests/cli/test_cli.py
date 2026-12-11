"""The af command (af.cli): the release it runs as, the commands it runs, the status it returns."""

import datetime as dt
import signal
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from af import cli
from af.store import Provenance

from ..round.helpers import SLOTS, draw_figure, make_round

RELEASE = "0123456789ab"


class Exec(Exception):
    pass


def no_exec(path: str, argv: Sequence[str]) -> None:
    raise Exec(path, list(argv))


class Recorder:
    """A runner that records each command and 'draws' every slot at its pin when asked."""

    def __init__(self, code: int = 0, draw: dict | None = None) -> None:
        self.commands: list[list[str]] = []
        self.code, self.draw = code, draw

    def __call__(self, command: Sequence[str], cwd: Path) -> int:
        self.commands.append(list(command))
        if self.draw is not None:
            for folder, chain in SLOTS.items():
                version = self.draw["versions"][f"chains/{chain}"]
                draw_figure(self.draw["root"] / "figures", folder, chain, version)
        return self.code


def af(r: dict, *args: str, runner=None, running: str | None = RELEASE) -> int:
    return cli.run(
        list(args), cwd=r["root"], running=running, execv=no_exec, runner=runner or Recorder()
    )


def test_maps_runs_af_map_build_for_the_selected_slots(tmp_path: Path, capsys) -> None:
    r = make_round(tmp_path)
    runner = Recorder(draw=r)
    assert af(r, "maps", "h3-neut", runner=runner) == 0
    (command,) = runner.commands
    assert command[1:4] == ["-I", "-m", "af.map.build"]
    assert command[command.index("--launch-config") + 1] == str(r["root"] / "round.toml")
    only = [command[i + 1] for i, a in enumerate(command) if a == "--only"]
    assert only == ["h3-hint-laba", "h3-neut-labb"]  # Q627: hint is a neutralisation assay
    err = capsys.readouterr().err
    assert "maps (main): 2 of 3 slot(s): h3-hint-laba h3-neut-labb" in err
    assert "pins OK (3 rows)" in err and "drawn provenance: 3 figures, 3 chains" in err
    runner = Recorder(draw=r)
    assert af(r, "maps", "all", runner=runner) == 0
    assert "--only" not in runner.commands[0]  # all slots: the command the round always ran


def test_the_modules_exit_status_is_returned_unchanged(tmp_path: Path) -> None:
    r = make_round(tmp_path)
    assert af(r, "maps", "all", runner=Recorder(code=7)) == 7
    assert af(r, "report", runner=Recorder(code=3)) == 3


def test_report_checks_the_report_against_the_rounds_pins(tmp_path: Path) -> None:
    """Q709: the report's versions are the round's pins, so af report hands it round.toml."""
    r = make_round(tmp_path)
    runner = Recorder()
    assert af(r, "report", runner=runner) == 0
    (command,) = runner.commands
    assert command[1:4] == ["-I", "-m", "af.report.build"]
    assert command[command.index("--round") + 1] == str(r["root"] / "round.toml")


def test_a_real_subprocess_exit_and_signal_pass_through(tmp_path: Path) -> None:
    assert cli.run_command([sys.executable, "-c", "raise SystemExit(5)"], tmp_path) == 5
    kill = f"import os, signal; os.kill(os.getpid(), {int(signal.SIGTERM)})"
    assert cli.run_command([sys.executable, "-c", kill], tmp_path) == 128 + signal.SIGTERM


def test_a_pin_that_moved_stops_the_drawing(tmp_path: Path, capsys) -> None:
    r = make_round(tmp_path, pin_all=False)
    runner = Recorder()
    assert af(r, "maps", "all", runner=runner) == 1
    assert runner.commands == []
    assert "drawn by the maps but not pinned" in capsys.readouterr().err


def test_a_figure_off_its_pin_fails_after_drawing(tmp_path: Path, capsys) -> None:
    r = make_round(tmp_path)
    wrong = {**r, "versions": {k: "f" * 16 for k in r["versions"]}}
    assert af(r, "maps", "all", runner=Recorder(draw=wrong)) == 1
    assert "DRAWN CHECK FAILED" in capsys.readouterr().err


def test_a_store_written_during_the_drawing_fails_it(tmp_path: Path, capsys) -> None:
    r = make_round(tmp_path)

    def writes(command: Sequence[str], cwd: Path) -> int:
        Recorder(draw=r)(command, cwd)
        (r["store"] / "chains" / "stray.txt").write_text("x")
        return 0

    assert af(r, "maps", "all", runner=writes) == 1
    assert "STORE WRITTEN" in capsys.readouterr().err


def test_another_release_re_executes_the_rounds_and_that_one_cannot_loop(tmp_path: Path) -> None:
    r = make_round(tmp_path, release=RELEASE)
    with pytest.raises(cli.CliError, match="predates the af command"):
        cli.ensure_release(RELEASE, tmp_path / "releases", [], None, running="x", execv=no_exec)
    target = tmp_path / "releases" / RELEASE / "bin" / "af"
    target.parent.mkdir(parents=True)
    target.write_text("")
    with pytest.raises(Exec) as done:
        af(r, "maps", "all", running="fedcba987654")
    assert done.value.args == (str(target), [str(target), f"{cli.REEXEC}={RELEASE}", "maps", "all"])
    # the re-executed af is still not the release named: stop, do not exec again
    assert af(r, f"{cli.REEXEC}={RELEASE}", "maps", "all", running="fedcba987654") == 2


def test_help_lists_each_verb_with_its_module(tmp_path: Path, capsys) -> None:
    r = make_round(tmp_path)
    assert af(r) == 0
    out = capsys.readouterr().out
    for verb in cli.ROUND_VERBS:
        assert verb.usage in out and f"[{verb.module}]" in out
    assert af(r, "help") == 0


def test_unknown_words_and_selections_are_errors(tmp_path: Path, capsys) -> None:
    r = make_round(tmp_path)
    assert af(r, "maps", "h5") == 2
    assert "'h5' selects nothing" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exit_:
        af(r, "maps", "all", "--colour")
    assert exit_.value.code == 2
    assert cli.run(["maps"], cwd=tmp_path, running=RELEASE, execv=no_exec, runner=Recorder()) == 2


def test_round_pin_shows_old_and_new_and_writes_round_toml(tmp_path: Path, capsys) -> None:
    r = make_round(tmp_path, pin_all=False)
    missing = f"chains/{SLOTS['h1-labb']}"
    assert af(r, "round", "pin", "h1-labb") == 0
    out = capsys.readouterr().out
    assert f"{missing}  (new) -> {r['versions'][missing]}" in out
    assert af(r, "status") == 0
    assert "3 of 3 at their pins" in capsys.readouterr().out


def test_round_pin_offers_every_dataset_the_reports_figures_cite(
    tmp_path: Path, capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q709 (00-v55, under Q711): the round pins every dataset a figure cites, whatever its
    kind, so af round pin offers them beside the maps' chains, and pins their CURRENT."""
    r = make_round(tmp_path)
    assert af(r, "round", "pin", "serology") == 2  # no report read: serology is not offered
    assert "report main not read" in capsys.readouterr().err
    store = cli.Store.open(r["store"])
    with store.build("serology", "all") as version:
        (version.path / "data.txt").write_text("serology")
        serology = version.publish(cli_provenance())
    seen = {"serology/all": ["geo/x/2026-01"], **{k: ["map/x"] for k in r["versions"]}}
    monkeypatch.setattr(cli, "cited_datasets", lambda config, figures: seen)
    assert af(r, "round", "pin", "serology") == 0
    assert f"serology/all  (new) -> {serology.version}" in capsys.readouterr().out
    assert cli.load_round(r["root"] / "round.toml").config.pins["serology/all"] == serology.version


def cli_provenance() -> Provenance:
    started = dt.datetime(2026, 9, 1, tzinfo=dt.UTC)
    return Provenance("test", (), {}, started, started)


def test_status_is_read_only(tmp_path: Path) -> None:
    r = make_round(tmp_path)
    before = {p: p.stat().st_mtime_ns for p in r["root"].rglob("*")}
    assert af(r, "status") == 0
    assert {p: p.stat().st_mtime_ns for p in r["root"].rglob("*")} == before


def test_every_install_has_the_af_command() -> None:
    """[project.scripts] names af.cli:entry, so a release's bin/af exists for the re-exec."""
    import importlib
    import tomllib

    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    target = tomllib.loads(pyproject.read_text())["project"]["scripts"]["af"]
    module, _, name = target.partition(":")
    assert callable(getattr(importlib.import_module(module), name))
    assert target == "af.cli:entry"
