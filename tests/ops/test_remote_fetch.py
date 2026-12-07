"""af.ops.remote fetch: the probe and the printed fetch lines run here with bash against a mock
site (ssh runs locally, rsync copies locally) that holds a real store with a published version."""

from __future__ import annotations

import datetime
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from af.ops.line import load_site
from af.ops.remote import DONE, Fetched, RemoteError, bash_executor, fetch, render_fetched
from af.store import Provenance, Store

from .sites import make_site

T0 = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
KIND, DATASET = "trees", "invented/weekly"


def _mock(tmp: Path) -> tuple[Path, dict[str, str], str]:
    """A site with jobs 'pub' (published, exit 0), 'fail' (no JOB EXIT=0), 'old' (published,
    10 days ago) and 'run' (still running); returns the site file, the env and the version."""
    site_file, env = make_site(tmp)
    root = Path(load_site(site_file).root)
    store = Store.create(root / "store")
    with store.build(KIND, DATASET) as build:
        (build.path / "tree.txt").write_text("(a,b);\n")
        ref = build.publish(Provenance(step="example", inputs=(), parameters={}, started=T0,
                                       finished=T0))  # fmt: skip
    version = ref.version
    now = time.time()
    for name, job, out, age in (
        ("pub", "11", f"PUBLISHED {KIND}/{DATASET}@{version}\nJOB EXIT=0\n", 0.1),
        ("fail", "12", f"PUBLISHED {KIND}/{DATASET}@{version}\nJOB EXIT=1\n", 0.1),
        ("old", "13", f"PUBLISHED {KIND}/{DATASET}@{'0' * 16}\nJOB EXIT=0\n", 10),
        ("run", "14", "starting\n", 0.1),
    ):
        d = root / "ops" / name
        d.mkdir(parents=True)
        (d / "JOB").write_text(job + "\n")
        (d / f"job-{job}.out").write_text(out)
        (d / "run.toml").write_text(f'[paths]\nstore = "{root / "store"}"\nwork = "{root}/w"\n')
        os.utime(d / "JOB", (now - age * 86400,) * 2)
    return site_file, env, version


def _runner(env: dict[str, str]):  # noqa: ANN202
    def run(script: str, root: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["bash", "-s", "--", root], input=script, capture_output=True,
                              text=True, check=False, env=env)  # fmt: skip

    return run


def _executor(env: dict[str, str]):  # noqa: ANN202
    def run(line: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["bash", "-c", line], capture_output=True, text=True, check=False,
                              env=env)  # fmt: skip

    return run


def _fetch(site_file: Path, env: dict[str, str], into: Path, **kw: Any) -> list[Fetched]:
    site = load_site(site_file)
    return fetch(site, site_file, _runner(env), into, execute=_executor(env), **kw)


def test_a_published_job_is_staged_once_and_then_skipped(tmp_path: Path) -> None:
    site_file, env, version = _mock(tmp_path)
    into = tmp_path / "fetched"
    rows = _fetch(site_file, env, into)
    assert [(r.job, r.outcome) for r in rows] == [("pub", "FETCHED")]  # fail, old, run: not
    dest = into / KIND / f"{DATASET}@{version}"
    assert (dest / DONE).is_file()
    copy = dest / "store" / KIND / DATASET / "versions" / version / "tree.txt"
    assert copy.read_text() == "(a,b);\n"
    again = _fetch(site_file, env, into)
    assert [(r.job, r.outcome) for r in again] == [("pub", "SKIP")]
    assert "1 SKIP" in render_fetched(again, "testsite")


def test_list_fetches_nothing_and_all_reaches_old_jobs(tmp_path: Path) -> None:
    site_file, env, version = _mock(tmp_path)
    into = tmp_path / "fetched"
    rows = _fetch(site_file, env, into, list_only=True, show_all=True)
    assert [(r.job, r.outcome) for r in rows] == [("old", "WOULD FETCH"), ("pub", "WOULD FETCH")]
    assert not into.exists()


def test_a_fetch_cut_short_is_a_stop_never_fetched_over(tmp_path: Path) -> None:
    site_file, env, version = _mock(tmp_path)
    into = tmp_path / "fetched"
    half = into / KIND / f"{DATASET}@{version}"
    half.mkdir(parents=True)
    (half / "partial").write_text("x")
    rows = _fetch(site_file, env, into)
    assert [(r.job, r.outcome) for r in rows] == [("pub", "STOP")]
    assert f"no {DONE}" in rows[0].note
    assert sorted(p.name for p in half.iterdir()) == ["partial"]  # untouched


def test_a_copy_that_fails_its_checks_is_a_stop_and_not_done(tmp_path: Path) -> None:
    site_file, env, version = _mock(tmp_path)
    into = tmp_path / "fetched"

    def corrupting(line: str) -> subprocess.CompletedProcess[str]:
        done = _executor(env)(line)
        for path in into.rglob("tree.txt"):  # versions are read-only, as on the site
            path.chmod(0o644)
            path.write_text("(b,a);\n")
        return done

    rows = fetch(load_site(site_file), site_file, _runner(env), into, execute=corrupting)
    assert [(r.job, r.outcome) for r in rows] == [("pub", "STOP")]
    assert "not the site's" in rows[0].note
    assert not (into / KIND / f"{DATASET}@{version}" / DONE).exists()


def test_a_failed_fetch_line_is_a_stop_with_its_last_word(tmp_path: Path) -> None:
    site_file, env, _ = _mock(tmp_path)

    def failing(line: str) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess([], 23, "", "rsync: connection unexpectedly closed")

    rows = fetch(load_site(site_file), site_file, _runner(env), tmp_path / "f", execute=failing)
    assert [(r.outcome, r.note) for r in rows] == [
        ("STOP", "rsync: connection unexpectedly closed")
    ]


def test_a_job_whose_run_config_names_no_store_is_a_stop(tmp_path: Path) -> None:
    site_file, env, _ = _mock(tmp_path)
    run_toml = Path(load_site(site_file).root) / "ops" / "pub" / "run.toml"
    run_toml.write_text('[paths]\nwork = "/w"\n')
    rows = _fetch(site_file, env, tmp_path / "f")
    assert [(r.outcome, r.note) for r in rows] == [("STOP", "its run config names no store")]


def test_the_default_executor_is_bash() -> None:
    assert bash_executor("echo hi").stdout == "hi\n"


def test_a_version_a_local_store_holds_is_skipped_and_named(tmp_path: Path) -> None:
    site_file, env, version = _mock(tmp_path)
    local = Store.create(tmp_path / "laptop-store")
    site_store = Path(load_site(site_file).root) / "store"
    held = site_store / KIND / DATASET / "versions" / version
    copy = local.root / KIND / DATASET / "versions" / version
    copy.parent.mkdir(parents=True)
    copy.mkdir()
    (copy / "MANIFEST.json").write_bytes((held / "MANIFEST.json").read_bytes())
    other = Store.create(tmp_path / "other-store")  # holds nothing
    rows = _fetch(site_file, env, tmp_path / "f", held=[other.root, local.root])
    assert [(r.outcome, r.note) for r in rows] == [("SKIP", f"held in {local.root}")]
    assert not (tmp_path / "f").exists()


def test_a_local_store_that_is_not_a_store_stops_the_run(tmp_path: Path) -> None:
    site_file, env, _ = _mock(tmp_path)
    (tmp_path / "not-a-store").mkdir()
    with pytest.raises(RemoteError, match="not stores here"):
        _fetch(site_file, env, tmp_path / "f", held=[tmp_path / "not-a-store"])


def test_held_in_stores_must_be_absolute(tmp_path: Path) -> None:
    site_file, env, _ = _mock(tmp_path)
    with pytest.raises(RemoteError, match="must be absolute"):
        _fetch(site_file, env, tmp_path / "f", held=[Path("relative/store")])


def test_the_command_line_passes_held_in_stores(tmp_path: Path, monkeypatch) -> None:
    from af.ops import remote

    site_file, _, _ = _mock(tmp_path)
    seen: dict[str, object] = {}
    monkeypatch.setattr(remote, "fetch", lambda *a, **k: seen.update(k) or [])
    argv = ["--site", str(site_file), "fetch", "--into", str(tmp_path / "f"),
            "--held-in", "/a/store", "--held-in", "/b/store"]  # fmt: skip
    assert remote.main(argv) == 0
    assert seen["held"] == [Path("/a/store"), Path("/b/store")]
