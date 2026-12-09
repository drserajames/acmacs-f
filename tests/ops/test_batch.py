"""af.ops.batch: many specs sent and submitted by one command that does not wait."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import pytest

from af.ops import batch, line

from .sites import make_site, run
from .test_chainjob import make_chain, make_dir_chain

pytestmark = pytest.mark.skipif(shutil.which("rsync") is None, reason="no rsync here")

SHAPE = "[jobs.chains]\ncpus = 4\nmemory_gb = 2\ntime_minutes = 9\n"


def _specs(tmp_path: Path) -> list[Path]:
    """A store chain and a chain of table files (its tables sent from under the spec)."""
    return [make_chain(tmp_path / "a"), make_dir_chain(tmp_path / "b")]


def _site(tmp_path: Path, queue: str = "") -> tuple[line.Site, dict[str, str]]:
    path, env = make_site(tmp_path / "s", queue=queue)
    path.write_text(path.read_text() + SHAPE)
    return line.load_site(path), env


def _command(text: str) -> str:
    return text.rstrip("\n").rsplit("\n", 1)[-1]


def _wait(directory: Path, seconds: float = 120) -> str:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        job = (directory / line.JOB_FILE).read_text().strip()
        out = directory / f"job-{job}.out"
        if out.is_file() and "JOB EXIT=" in out.read_text():
            return out.read_text()
        time.sleep(0.5)
    raise AssertionError(f"no job result in {directory}")


def test_every_spec_is_sent_and_submitted_and_the_line_returns(tmp_path) -> None:
    site, env = _site(tmp_path, queue="me other-job n3\nyou theirs n4\n")
    specs = _specs(tmp_path)
    text = batch.batch_line(specs, site, tmp_path / "b1", check_only=True)
    assert "2 job(s)" in text and "4/2/9 x2" in text
    done = run(_command(text), env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "n3 16 64000 idle" in done.stdout  # the partition, for the record
    assert "CHECKED chain-job" in done.stdout and "CHECKED dir-job" in done.stdout
    assert done.stdout.count("SUBMITTED af-ops-") == 2 and "BATCH SUBMITTED 2 of 2" in done.stdout
    argv = (tmp_path / "s" / "argv").read_text().splitlines()
    assert len(argv) == 2 and all("--exclude=n1,n2 " in a for a in argv), argv  # n3 not excluded
    root = tmp_path / "s" / "site" / "ops"
    sent = sorted(p.name for p in (root / "dir-job-check" / "tables").iterdir())
    assert sent == sorted(p.name for p in (tmp_path / "b" / "tables").iterdir())
    for name in ("chain-job-check", "dir-job-check"):  # each where a single line puts it
        assert "CHECKS PASS" in _wait(root / name)
        status = run(_command(line.status_line(_spec(specs, name), site, check_only=True)), env)
        assert status.returncode == 0, status.stdout
    again = run(_command(text), env)
    assert again.returncode != 0 and "exists: this batch already ran" in again.stdout


def _spec(specs: list[Path], name: str) -> Path:
    return next(p for p in specs if name.startswith(p.stem))


def test_one_failed_check_submits_nothing(tmp_path) -> None:
    site, env = _site(tmp_path, queue="me af-ops-dir-job-check n3\n")
    text = batch.batch_line(_specs(tmp_path), site, tmp_path / "b1", check_only=True)
    done = run(_command(text), env)
    assert done.returncode != 0
    assert "STOP: af-ops-dir-job-check is already queued" in done.stdout
    assert "STOP: nothing submitted" in done.stdout
    assert not (tmp_path / "s" / "argv").exists()


def test_a_spec_its_own_job_check_refuses_submits_nothing(tmp_path) -> None:
    """The gap that let a whole batch fail in the queue: the line's checks (shape, files)
    passed, but the job's own (af.ops.job --check) refused. The site now runs that check for
    every spec before any sbatch, and prints the refusal."""
    site, env = _site(tmp_path)
    specs = _specs(tmp_path)
    bad = specs[0]
    bad.write_text(bad.read_text().replace('dataset = "testlab/', 'dataset = "otherlab/', 1))
    text = batch.batch_line(specs, site, tmp_path / "b1")
    done = run(_command(text), env)
    assert done.returncode != 0
    assert "STOP: chain-job: af.ops.job --check refused" in done.stdout, done.stdout
    assert "chain-job: " in done.stdout and "not the spec's otherlab/" in done.stdout
    assert "CHECKED dir-job" in done.stdout  # the other spec's check ran and passed
    assert "STOP: nothing submitted" in done.stdout
    assert not (tmp_path / "s" / "argv").exists()


def test_an_edit_after_printing_or_an_existing_directory_copies_nothing(tmp_path) -> None:
    site, env = _site(tmp_path)
    specs = _specs(tmp_path)
    text = batch.batch_line(specs, site, tmp_path / "b1")
    table = sorted((tmp_path / "b" / "tables").iterdir())[0]
    table.write_bytes(table.read_bytes() + b" ")
    done = run(_command(text), env)
    assert done.returncode != 0 and "STOP: a file changed since this was printed" in done.stdout
    assert not (tmp_path / "s" / "site" / "ops").exists()
    other = batch.batch_line(specs[:1], site, tmp_path / "b2")
    (tmp_path / "s" / "site" / "ops" / "chain-job").mkdir(parents=True)
    done = run(_command(other), env)
    assert done.returncode != 0 and "chain-job exists; nothing copied" in done.stdout
    assert not (tmp_path / "s" / "site" / "ops" / "b2").exists()


def test_the_batch_is_made_once_and_names_are_distinct(tmp_path) -> None:
    site, _ = _site(tmp_path)
    specs = _specs(tmp_path)
    (tmp_path / "b1").mkdir()
    with pytest.raises(ValueError, match="exists: a batch is made once"):
        batch.batch_line(specs, site, tmp_path / "b1")
    twin = tmp_path / "c"
    shutil.copytree(tmp_path / "a", twin)
    with pytest.raises(ValueError, match="two specs share a name"):
        batch.batch_line([specs[0], twin / "chain-job.toml"], site, tmp_path / "b2")
    assert not (tmp_path / "b2").exists()
    assert batch.main([str(specs[0]), "--site", os.devnull, "--batch-dir", "x"]) == 1


@pytest.mark.skipif(shutil.which("zsh") is None, reason="no zsh here")
def test_the_batch_runs_in_zsh_too(tmp_path) -> None:
    """The command is pasted into the user's shell, which may be zsh."""
    import subprocess

    site, env = _site(tmp_path)
    text = batch.batch_line(_specs(tmp_path), site, tmp_path / "b1", check_only=True)
    done = subprocess.run(
        ["zsh", "-f", "-c", _command(text)], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0 and "BATCH SUBMITTED 2 of 2" in done.stdout, done.stdout
    for name in ("chain-job-check", "dir-job-check"):
        assert "JOB EXIT=0" in _wait(tmp_path / "s" / "site" / "ops" / name)


@pytest.mark.skipif(shutil.which("shasum") is None, reason="no shasum here")
def test_a_checksum_list_cut_short_or_with_an_unreadable_line_fails(tmp_path) -> None:
    """07, 9 Dec: ``shasum -c`` skips a line it cannot parse with a warning and exits 0, and checks
    only the files a list names. The count refuses a missing line; --strict a malformed one."""
    import subprocess

    from af.util.artefacts import sha256_path

    for name in ("a", "b"):
        (tmp_path / name).write_text(name)
    good = [f"{sha256_path(tmp_path / n)}  {n}\n" for n in ("a", "b")]
    cases = {
        "good": "".join(good),
        "short": good[0],
        "extra": "".join(good) + "not a checksum line\n",
        "malformed": good[0] + "not a checksum line\n",
    }
    rc = {}
    for case, text in cases.items():
        (tmp_path / f"{case}.sha256").write_text(text)
        check = (
            f"{batch._lines_are(f'{case}.sha256', 2)} "
            f"&& shasum -a 256 -c --strict {case}.sha256 >/dev/null 2>&1"
        )
        rc[case] = subprocess.run(["/bin/sh", "-c", check], cwd=tmp_path, check=False).returncode
    assert rc["good"] == 0
    assert rc["short"] != 0 and rc["extra"] != 0 and rc["malformed"] != 0, rc
    plain = "shasum -a 256 -c malformed.sha256 >/dev/null 2>&1"
    assert subprocess.run(["/bin/sh", "-c", plain], cwd=tmp_path, check=False).returncode == 0
