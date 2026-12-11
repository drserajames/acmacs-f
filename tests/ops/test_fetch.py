"""af.ops.fetch: a published version from a (mock) site's store into a local store."""

from __future__ import annotations

import datetime
import json
import shutil
from pathlib import Path

import pytest

from af.ops import fetch, job
from af.store import Store, StoreError, busy
from af.tree import gates

from .jobs import write_seeded, write_spec
from .sites import make_site, run

pytestmark = pytest.mark.skipif(shutil.which("rsync") is None, reason="no rsync here")


def _second_version(weekly: dict, monkeypatch) -> str:
    """Publish a second h3/weekly version on the 'site' (its parent is the first)."""
    monkeypatch.setattr(
        job.gates, "gate_populate", lambda *a, **k: gates.Report(verdict="GATE PASS")
    )
    config = weekly["config"]  # incremental: CMAPLE starts from the parent, which is recorded
    config.write_text(
        config.read_text().replace('purpose = "weekly"', 'purpose = "weekly"\nincremental = true')
    )
    path = write_spec(weekly)
    return job.run(job.load_spec(path), path)


def _fetch(
    weekly: dict,
    tmp_path: Path,
    version: str,
    name: str,
    dataset: str = "h3/weekly",
    job: str | None = None,
) -> Path:
    site, env = make_site(tmp_path) if not (tmp_path / "site.toml").exists() else _again(tmp_path)
    staging = tmp_path / name
    text = fetch.fetch_line(
        site, str(weekly["root"] / "store"), "trees", dataset, version, staging, job=job
    )
    done = run(text.rsplit("\n", 2)[-2], env)
    assert done.returncode == 0 and "FETCHED" in done.stdout, done.stdout + done.stderr
    return staging


def _again(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    import os

    env = {**os.environ, "PATH": f"{tmp_path / 'stubs'}:{os.environ['PATH']}", "USER": "me"}
    return tmp_path / "site.toml", env


def _laptop(tmp_path: Path, marker: str | None = "FIDELITY-STORE", name: str = "laptop") -> Path:
    root = tmp_path / name
    Store.create(root)
    if marker is not None:
        (root / marker).write_text("")
    return root


def test_a_first_version_then_its_child(weekly, tmp_path, monkeypatch, capsys) -> None:
    first = weekly["previous"]
    second = _second_version(weekly, monkeypatch)
    laptop = _laptop(tmp_path)
    # the child before its parent: refused, nothing written
    staged = _fetch(weekly, tmp_path, second, "s2")
    with pytest.raises(fetch.FetchError, match="not a first version"):
        fetch.place(staged, laptop, marker="FIDELITY-STORE")
    assert not (laptop / "trees").exists()
    fetch.place(_fetch(weekly, tmp_path, first, "s1"), laptop, marker="FIDELITY-STORE")
    assert "(new dataset); verifies" in capsys.readouterr().out
    ref = fetch.place(staged, laptop, marker="FIDELITY-STORE")
    out = capsys.readouterr().out
    assert ref.version == second and f"(supersedes {first})" in out
    assert f"input trees/h3/weekly@{first}: held here" in out  # the parent, in PROVENANCE
    store = Store.open(laptop)
    assert [line["version"] for line in store.history("trees", "h3/weekly")] == [first, second]
    site = Store.open(weekly["root"] / "store")
    assert (store.version_dir(ref) / "tree.nwk").read_bytes() == (
        site.version_dir(site.current("trees", "h3/weekly")) / "tree.nwk"
    ).read_bytes()
    # a version already here: refused
    with pytest.raises(fetch.FetchError, match="already"):
        fetch.place(_fetch(weekly, tmp_path, second, "s3"), laptop, marker="FIDELITY-STORE")


def test_a_copy_that_differs_from_the_site_is_refused(weekly, tmp_path) -> None:
    staged = _fetch(weekly, tmp_path, weekly["previous"], "s1")
    tree = next((staged / "store").rglob("tree.nwk"))
    tree.chmod(0o644)
    tree.write_text("(a,b);\n")
    with pytest.raises(fetch.FetchError, match="the copy is not the site's: .*differ"):
        fetch.place(staged, _laptop(tmp_path), marker="FIDELITY-STORE")


def test_the_target_store_is_checked(weekly, tmp_path) -> None:
    staged = _fetch(weekly, tmp_path, weekly["previous"], "s1")
    live = _laptop(tmp_path, marker=None)
    with pytest.raises(fetch.FetchError, match="has no FIDELITY-STORE"):
        fetch.place(staged, live, marker="FIDELITY-STORE")
    with pytest.raises(fetch.FetchError, match="--marker"):
        fetch.place(staged, live, marker=None)
    with busy.batch(live, "another", ["trees/h3/weekly"]), pytest.raises(fetch.FetchError):
        fetch.place(staged, live, marker=None, live=True)
    assert not (live / "trees").exists()
    fetch.place(staged, live, marker=None, live=True)  # said on purpose
    assert Store.open(live).current("trees", "h3/weekly").version == weekly["previous"]


def test_another_current_is_refused(weekly, tmp_path, monkeypatch) -> None:
    first = weekly["previous"]
    second = _second_version(weekly, monkeypatch)
    laptop = _laptop(tmp_path)
    fetch.place(_fetch(weekly, tmp_path, first, "s1"), laptop, marker="FIDELITY-STORE")
    (laptop / "trees" / "h3" / "weekly" / "CURRENT").write_text("0" * 16 + "\n")
    with pytest.raises(fetch.FetchError, match=f"CURRENT .* is 0+, not {second}'s parent"):
        fetch.place(_fetch(weekly, tmp_path, second, "s2"), laptop, marker="FIDELITY-STORE")


def test_the_job_output_must_say_published(weekly, tmp_path) -> None:
    jobs = tmp_path / "site" / "ops" / "next-job"
    version = weekly["previous"]
    make_site(tmp_path)
    jobs.mkdir(parents=True)
    (jobs / "job-7.out").write_text("CHECKS PASS\nJOB EXIT=0\n")
    staged = _fetch(weekly, tmp_path, version, "s1", job="next-job")
    with pytest.raises(
        fetch.FetchError, match=f"no job output says PUBLISHED trees/h3/w\\w+@{version}"
    ):
        fetch.place(staged, _laptop(tmp_path), marker="FIDELITY-STORE")
    (jobs / "job-7.out").write_text(f"PUBLISHED trees/h3/weekly@{version}\nJOB EXIT=0\n")
    staged = _fetch(weekly, tmp_path, version, "s2", job="next-job")
    fetch.place(staged, _laptop(tmp_path, "M", name="other"), marker="M")
    assert json.loads((tmp_path / "s2" / fetch.FETCH).read_text())["job"].endswith("ops/next-job")


def test_the_line_refuses_an_existing_staging_directory(weekly, tmp_path) -> None:
    _fetch(weekly, tmp_path, weekly["previous"], "s1")
    site, env = _again(tmp_path)
    text = fetch.fetch_line(
        site, str(weekly["root"] / "store"), "trees", "h3/weekly", weekly["previous"],
        tmp_path / "s1",
    )  # fmt: skip
    done = run(text.rsplit("\n", 2)[-2], env)
    assert done.returncode != 0 and "STOP: " in done.stdout and "FETCHED" not in done.stdout


def test_a_seeded_version_needs_its_seed_here(weekly, tmp_path, monkeypatch) -> None:
    """05, 6 Dec: a tree's seed (a trees input) must be held with the same manifest."""
    monkeypatch.setattr(
        job.gates, "gate_populate", lambda *a, **k: gates.Report(verdict="GATE PASS")
    )
    path = write_seeded(weekly)
    seeded = job.run(job.load_spec(path), path)
    laptop = _laptop(tmp_path)
    staged = _fetch(weekly, tmp_path, seeded, "s1", dataset="h3/seeded")
    seed = weekly["previous"]
    with pytest.raises(fetch.FetchError, match=f"trees input.* trees/h3/weekly@{seed}"):
        fetch.place(staged, laptop, marker="FIDELITY-STORE")
    assert not (laptop / "trees").exists()
    fetch.place(_fetch(weekly, tmp_path, seed, "s2"), laptop, marker="FIDELITY-STORE")
    fetch.place(staged, laptop, marker="FIDELITY-STORE")
    other = _laptop(tmp_path, name="other")
    staged = _fetch(weekly, tmp_path, seeded, "s3", dataset="h3/seeded")
    fetch.place(staged, other, marker="FIDELITY-STORE", allow_missing_inputs=True)


def _files(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


def test_a_place_that_would_leave_the_dataset_retired_writes_nothing(
    weekly, tmp_path, monkeypatch
) -> None:
    """A retirement made here, after the site published the child, is not ended by placing the
    child: refused before any write (it used to land the version, HISTORY and CURRENT, then
    fail reading them), and the store is byte-identical."""
    first = weekly["previous"]
    second = _second_version(weekly, monkeypatch)
    laptop = _laptop(tmp_path)
    fetch.place(_fetch(weekly, tmp_path, first, "s1"), laptop, marker="FIDELITY-STORE")
    Store.open(laptop).retire("trees", "h3/weekly", "test: retired here")
    before = _files(laptop)
    staged = _fetch(weekly, tmp_path, second, "s2")
    with pytest.raises(fetch.FetchError, match="would still be retired.*Nothing written"):
        fetch.place(staged, laptop, marker="FIDELITY-STORE")
    assert _files(laptop) == before


def _as_retired_then_published(
    site: Store, kind: str, dataset: str, parent: str, child: str
) -> None:
    """Write into the site's HISTORY what a site writes when it retires a dataset and then
    publishes into it (``retired <parent>``, ``unretired <child>``, ``published <child>``).
    Written rather than run: the child's own build reads the parent, which a retirement
    refuses, so a site makes such a child some other way (a chain from a named version)."""
    path = site.dataset_dir(kind, dataset) / "HISTORY.jsonl"
    lines = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    (at,) = [i for i, x in enumerate(lines) if x["event"] == "published" and x["version"] == child]
    (start,) = [x for x in lines if x["event"] == "published" and x["version"] == parent]
    begin = datetime.datetime.fromisoformat(start["created"])
    step = (datetime.datetime.fromisoformat(lines[at]["created"]) - begin) / 3
    stamp = lambda n: (begin + n * step).isoformat()  # noqa: E731  between the two
    retired = {"event": "retired", "version": parent, "created": stamp(1), "decided": "test"}
    unretired = {"event": "unretired", "version": child, "created": stamp(2), "retirement": retired}
    lines[at:at] = [retired, unretired]
    path.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in lines))


def test_the_sites_retirement_pair_comes_with_the_child(weekly, tmp_path, monkeypatch) -> None:
    """The site retired the dataset and then published into it: the child brings the site's
    ``retired <parent>`` and ``unretired <child>`` lines, so this HISTORY says what the site's
    does, and the dataset reads as current."""
    first = weekly["previous"]
    second = _second_version(weekly, monkeypatch)
    site = Store.open(weekly["root"] / "store")
    _as_retired_then_published(site, "trees", "h3/weekly", first, second)
    laptop = _laptop(tmp_path)
    fetch.place(_fetch(weekly, tmp_path, first, "s1"), laptop, marker="FIDELITY-STORE")
    ref = fetch.place(_fetch(weekly, tmp_path, second, "s2"), laptop, marker="FIDELITY-STORE")
    store = Store.open(laptop)
    events = [(x["event"], x["version"]) for x in store.history("trees", "h3/weekly")]
    assert events == [
        ("published", first),
        ("retired", first),
        ("unretired", second),
        ("published", second),
    ]
    assert events == [(x["event"], x["version"]) for x in site.history("trees", "h3/weekly")]
    assert store.current("trees", "h3/weekly") == ref
    assert store.retirement("trees", "h3/weekly") is None


def test_a_publish_landing_after_the_check_is_not_overwritten(
    weekly, tmp_path, monkeypatch
) -> None:
    """07's review: place checked CURRENT outside the dataset's lock and the merge then set
    CURRENT without looking, so a version landing in between was silently superseded."""
    first = weekly["previous"]
    second = _second_version(weekly, monkeypatch)
    laptop = _laptop(tmp_path)
    fetch.place(_fetch(weekly, tmp_path, first, "s1"), laptop, marker="FIDELITY-STORE")
    staged = _fetch(weekly, tmp_path, second, "s2")
    current = laptop / "trees" / "h3" / "weekly" / "CURRENT"
    checked = fetch._target_state

    def then_another_lands(*args):
        state = checked(*args)
        current.write_text("0" * 16 + "\n")  # another writer, between the check and the merge
        return state

    monkeypatch.setattr(fetch, "_target_state", then_another_lands)
    with pytest.raises(StoreError, match="another publish landed first; nothing written"):
        fetch.place(staged, laptop, marker="FIDELITY-STORE")
    assert current.read_text() == "0" * 16 + "\n"
    assert not (laptop / "trees" / "h3" / "weekly" / "versions" / second).exists()
