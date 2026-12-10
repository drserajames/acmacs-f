"""The af command in the workspace (af.toml): the commands it runs, and --go for every write."""

import re
import sys
from pathlib import Path

import pytest

from af import cli

from ..workspace.helpers import RELEASE, make_workspace, stage
from .test_cli import Exec, Recorder, no_exec


def af(w: dict, *args: str, runner=None, running: str | None = RELEASE) -> int:
    return cli.run(
        list(args), cwd=w["ws"], running=running, execv=no_exec, runner=runner or Recorder()
    )


def _go_id(out: str) -> str:
    found = re.findall(r"--go ([0-9a-f]{12})", out)
    assert len(found) == 1, out
    return found[0]


def test_help_lists_the_workspace_verbs_with_their_modules(tmp_path: Path, capsys) -> None:
    w = make_workspace(tmp_path)
    assert af(w, "help") == 0
    out = capsys.readouterr().out
    for verb, module in [("status", "af.workspace"), ("jobs", "af.ops.remote"),
                         ("fetch", "af.ops.remote"), ("place", "af.ops.fetch"),
                         ("tables", "af.tables.update"), ("pull", "gisaid-extractor")]:  # fmt: skip
        assert re.search(rf"af {verb}\b.*\[{re.escape(module)}\]", out), verb


def test_another_release_re_executes_the_workspaces(tmp_path: Path) -> None:
    w = make_workspace(tmp_path)
    target = tmp_path / "releases" / RELEASE / "bin" / "af"
    target.parent.mkdir(parents=True)
    target.write_text("")
    with pytest.raises(Exec) as raised:
        af(w, "status", running="ffffffffffff")
    assert raised.value.args == (str(target), [str(target), f"{cli.REEXEC}={RELEASE}", "status"])
    assert af(w, f"{cli.REEXEC}={RELEASE}", "status", running="ffffffffffff") == 2


def test_status_runs_nothing_and_names_the_rounds(tmp_path: Path, capsys) -> None:
    w = make_workspace(tmp_path)
    runner = Recorder()
    assert af(w, "status", "h3-neut", runner=runner) == 0
    assert runner.commands == []
    out = capsys.readouterr().out
    assert "chains/labb/h3-prn-labb/main" in out
    assert "chains/labb/h1pdm-hi-turkey-labb/main" not in out
    assert "round pins" in out


def test_jobs_and_fetch_dispatch_to_af_ops_remote_with_the_sites_file(tmp_path: Path) -> None:
    w = make_workspace(tmp_path)
    runner = Recorder()
    assert af(w, "jobs", "--days", "7", runner=runner) == 0
    assert af(w, "fetch", "--list", runner=runner) == 0
    site = ["--site", str(w["site"])]
    assert runner.commands[0] == [sys.executable, "-I", "-m", "af.ops.remote", *site,
                                  "status", "--days", "7"]  # fmt: skip
    assert runner.commands[1] == [sys.executable, "-I", "-m", "af.ops.remote", *site, "fetch",
                                  "--into", str(w["staging"]), "--held-in", str(w["store"]),
                                  "--list"]  # fmt: skip


def test_place_prints_its_plan_and_places_only_with_its_id(tmp_path: Path, capsys) -> None:
    w = make_workspace(tmp_path)
    one = stage(w["staging"], "chains", "laba/h3-hint-laba/main", "1" * 16)
    stage(w["staging"], "chains", "labb/h3-prn-labb/main", "2" * 16, done=False)
    runner = Recorder()
    assert af(w, "place", runner=runner) == 0
    out = capsys.readouterr().out
    assert runner.commands == []
    assert "PLACE chains/laba/h3-hint-laba/main@" in out
    assert "NOT FINISHED" in out
    go = _go_id(out)
    assert (w["ws"] / "ops-plans" / f"place-{go}.txt").is_file()
    assert af(w, "place", "--go", "000000000000", runner=runner) == 2
    assert runner.commands == []
    assert af(w, "place", "--go", go, runner=runner) == 0
    assert runner.commands == [[sys.executable, "-I", "-m", "af.ops.fetch", "place", str(one),
                                "--into", str(w["store"]), "--marker", "TEST-STORE"]]  # fmt: skip


def test_a_version_staged_after_the_plan_was_read_stops_the_go(tmp_path: Path, capsys) -> None:
    w = make_workspace(tmp_path)
    stage(w["staging"], "chains", "laba/h3-hint-laba/main", "1" * 16)
    assert af(w, "place") == 0
    go = _go_id(capsys.readouterr().out)
    stage(w["staging"], "chains", "labb/h3-prn-labb/main", "2" * 16)
    runner = Recorder()
    assert af(w, "place", "--go", go, runner=runner) == 2
    assert runner.commands == []
    assert "something changed" in capsys.readouterr().err


def test_place_stops_at_the_first_failure(tmp_path: Path, capsys) -> None:
    w = make_workspace(tmp_path)
    stage(w["staging"], "chains", "laba/h3-hint-laba/main", "1" * 16)
    stage(w["staging"], "chains", "labb/h3-prn-labb/main", "2" * 16)
    assert af(w, "place") == 0
    go = _go_id(capsys.readouterr().out)
    runner = Recorder(code=1)
    assert af(w, "place", "--go", go, runner=runner) == 1
    assert len(runner.commands) == 1
    assert "were not placed" in capsys.readouterr().err


def test_a_live_store_is_placed_with_live(tmp_path: Path, capsys) -> None:
    w = make_workspace(tmp_path, place="live = true")
    stage(w["staging"], "chains", "laba/h3-hint-laba/main", "1" * 16)
    assert af(w, "place") == 0
    runner = Recorder()
    assert af(w, "place", "--go", _go_id(capsys.readouterr().out), runner=runner) == 0
    assert runner.commands[0][-1] == "--live"


def test_tables_dry_runs_with_the_plan_and_an_edited_config_stops_the_go(
    tmp_path: Path, capsys
) -> None:
    w = make_workspace(tmp_path)
    command = [sys.executable, "-I", "-m", "af.tables.update", str(w["ws"] / "tables.toml")]
    runner = Recorder()
    assert af(w, "tables", runner=runner) == 0
    assert runner.commands == [[*command, "--dry-run"]]
    out = capsys.readouterr().out
    assert "writes the store its config names: /elsewhere/store" in out
    go = _go_id(out)
    assert af(w, "tables", "--go", go, runner=runner) == 0
    assert runner.commands[-1] == command
    (w["ws"] / "tables.toml").write_text("# edited\n")
    assert af(w, "tables", "--go", go, runner=runner) == 2
    assert len(runner.commands) == 2


def test_pull_runs_the_extractor_named_or_says_what_to_run(tmp_path: Path, capsys) -> None:
    w = make_workspace(tmp_path)
    assert af(w, "pull", "plan") == 2
    assert "gisaid_extract.py" in capsys.readouterr().err
    w = make_workspace(tmp_path / "x", extractor=True)
    runner = Recorder()
    assert af(w, "pull", "plan", "--from", "2026-12-01", runner=runner) == 0
    gx = tmp_path / "x" / "gx"
    assert runner.commands == [[str(gx / ".venv" / "bin" / "python"), str(gx / "gisaid_extract.py"),
                                "plan", "--from", "2026-12-01"]]  # fmt: skip


def test_the_plan_comes_first_and_the_line_to_type_last_even_into_a_file(tmp_path: Path) -> None:
    """Found on first real use (10 Dec): into a file, the plan landed after 1930 dry-run lines."""
    import subprocess

    w = make_workspace(tmp_path)
    module = (
        "import sys; from pathlib import Path; from af import cli; "
        "sys.exit(cli.run(['tables'], cwd=Path(sys.argv[1]), running=sys.argv[2], execv=None, "
        "runner=lambda c, d: cli.run_command([sys.executable, '-c', 'print(\\'DRY RUN\\')'], d)))"
    )
    out = tmp_path / "out.txt"
    with out.open("w") as sink:
        code = subprocess.run(
            [sys.executable, "-c", module, str(w["ws"]), RELEASE], stdout=sink, check=False
        ).returncode
    lines = out.read_text().splitlines()
    assert code == 0, lines
    assert lines[0] == "af tables"
    assert lines.index("DRY RUN") > lines.index(next(x for x in lines if x.startswith("runs ")))
    assert lines[-1].startswith("to run it: af tables --go ")


def test_a_failed_dry_run_gives_no_line_to_type(tmp_path: Path, capsys) -> None:
    w = make_workspace(tmp_path)
    assert af(w, "tables", runner=Recorder(code=1)) == 1
    assert "--go" not in capsys.readouterr().out
