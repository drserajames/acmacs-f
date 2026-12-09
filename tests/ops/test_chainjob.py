"""af.ops chain jobs: checks, the chain, its gate, publish (synthetic tables, invented names)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from af.chain import gates
from af.ops import chainjob, job, line
from af.store import Store
from af.util.artefacts import sha256_path

from ..chain.sera_markers import select_block
from ..chain.test_tables import DATASET as TABLES
from ..chain.test_tables import make_table, publish

pytest.importorskip("af.map.optimise")

CHAIN = "testlab/h9-hi-turkey-testlab/main"
IDS = [make_table(k).table_id for k in range(3)]


def make_chain(root: Path, *, extra: str = "", run_extra: str = "") -> Path:
    """A tables store of three tables, a chain file under chains/, a run config, a spec."""
    publish(root / "store", [make_table(k) for k in range(3)])
    chain = root / "chains" / f"{CHAIN}.toml"
    chain.parent.mkdir(parents=True)
    chain.write_text(
        f'name = "h9-hi-turkey-testlab"\nseed = 1\n[tables]\ndataset = "{TABLES}"\n'
        '[options]\nminimum_column_basis = "none"\nscratch_starts = 3\nscratch_refine = 1\n'
        "incremental_starts = 2\n"
        "grid_test = false\n" + select_block(root)
    )
    (root / "run.toml").write_text(
        'optimiser = "core"\nnumerics = "original"\nthreads = 1\npublish = false\n'
        f'{run_extra}[paths]\nstore = "{root / "store"}"\nwork = "{root / "work"}"\n'
        '[runner]\nkind = "local"\n'
    )
    version = Store.open(root / "store").current("tables", TABLES).version
    spec = root / "chain-job.toml"
    spec.write_text(
        f'kind = "chain"\nchain = "chains/{CHAIN}.toml"\nrun_config = "run.toml"\n'
        f'dataset = "{CHAIN}"\nsources = 3\nselection_digest = "{gates.selection_digest(IDS)}"\n'
        f'{extra}target = "new"\npins = []\n[tables]\ndataset = "{TABLES}"\n'
        f'version = "{version}"\n'
    )
    return spec


def test_the_job_checks_runs_gates_and_publishes(tmp_path) -> None:
    spec_path = make_chain(tmp_path)
    spec = chainjob.load_chain_spec(spec_path)
    chainjob.check(spec)
    assert not (tmp_path / "work").exists()  # the selection was read without writing there
    version = chainjob.run(spec, spec_path)
    store = Store.open(tmp_path / "store")
    ref = store.current("chains", CHAIN)
    assert ref.version == version
    provenance = json.loads((store.version_dir(ref) / "PROVENANCE.json").read_text())
    assert provenance["launch"]["launcher"] == "af.ops.job"
    assert provenance["launch"]["spec"]["text"] == spec_path.read_text()
    # the dataset exists now: target new is refused; previous = it passes (in a new work area)
    with pytest.raises(job.JobError, match="target is new, but .* exists"):
        chainjob.check(chainjob.load_chain_spec(spec_path))
    spec_path.write_text(spec_path.read_text().replace('target = "new"', f'previous = "{version}"'))
    run = tmp_path / "run.toml"
    run.write_text(run.read_text().replace('/work"', '/work2"'))
    chainjob.check(chainjob.load_chain_spec(spec_path))


def _tree(root: Path) -> dict[str, tuple[int, int]]:
    return {
        str(path.relative_to(root)): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(root.rglob("*"))
    }


def test_selected_table_ids_writes_nothing(tmp_path) -> None:
    """The loader writes table charts; reading a selection must not, anywhere we can see."""
    from af.chain.config import selected_table_ids

    make_chain(tmp_path)
    before = _tree(tmp_path)
    ids = selected_table_ids(tmp_path / "chains" / f"{CHAIN}.toml", tmp_path / "store")
    assert ids == IDS
    assert _tree(tmp_path) == before


def test_a_job_that_published_nothing_fails(tmp_path, monkeypatch) -> None:
    """The false pass the published gate exists for: publish hands back the old version."""
    spec_path = make_chain(tmp_path)
    first = chainjob.run(chainjob.load_chain_spec(spec_path), spec_path)
    spec_path.write_text(spec_path.read_text().replace('target = "new"', f'previous = "{first}"'))
    run = tmp_path / "run.toml"
    run.write_text(run.read_text().replace('/work"', '/work2"'))
    old = Store.open(tmp_path / "store").current("chains", CHAIN)
    monkeypatch.setattr("af.chain.publish.publish_chain", lambda *a, **k: old)
    with pytest.raises(job.JobError, match="its gate failed:\n  published version"):
        chainjob.run(chainjob.load_chain_spec(spec_path), spec_path)


def test_every_failed_check_is_reported_at_once(tmp_path) -> None:
    spec_path = make_chain(tmp_path)
    text = spec_path.read_text().replace("sources = 3", "sources = 4")
    spec_path.write_text(text.replace('selection_digest = "', 'selection_digest = "0'))
    run = tmp_path / "run.toml"
    run.write_text(run.read_text().replace("publish = false", "publish = true"))
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "stray").write_text("not a work area")
    spec = chainjob.load_chain_spec(spec_path)
    spec = chainjob.ChainJobSpec(
        **{**spec.__dict__, "tables": chainjob.TablesPin(TABLES, "0" * 16)}
    )
    with pytest.raises(job.JobError) as refusal:
        chainjob.check(spec)
    message = str(refusal.value)
    assert message.startswith("5 check(s) failed")
    assert "publish = false" in message and "is not an af work area" in message
    assert "a pull has moved it; re-pin deliberately" in message
    assert "selects 3 tables, not the spec's 4" in message and "digest is" in message


def test_the_run_config_must_run_inside_the_allocation(tmp_path) -> None:
    spec_path = make_chain(tmp_path)
    run = tmp_path / "run.toml"
    run.write_text(run.read_text() + "[split]\nchunks = 2\nthreads = 1\n")
    with pytest.raises(job.JobError, match="must run locally, without split"):
        chainjob.check(chainjob.load_chain_spec(spec_path))


def test_the_spec_must_name_the_chain_files_dataset(tmp_path) -> None:
    spec_path = make_chain(tmp_path)
    spec_path.write_text(spec_path.read_text().replace(f'dataset = "{CHAIN}"', 'dataset = "a/b/c"'))
    with pytest.raises(job.JobError, match=f"the chain file is {CHAIN}, not the spec's a/b/c"):
        chainjob.check(chainjob.load_chain_spec(spec_path))


def test_the_gate_reads_the_artefacts(tmp_path) -> None:
    make_chain(tmp_path)
    from af.chain.__main__ import main as chain_main
    from af.store.work import Work

    Work.create(tmp_path / "work")
    assert chain_main([str(tmp_path / "chains" / f"{CHAIN}.toml"), str(tmp_path / "run.toml")]) == 0
    root = tmp_path / "work" / "chains" / CHAIN
    assert gates.finished(root, sources=3, digest=gates.selection_digest(IDS)).passed
    report = gates.finished(root, sources=2, digest="0" * 64)
    assert report.verdict.startswith(gates.FAIL) and len(report.failed) == 2
    doc = json.loads((root / "chain.json").read_text())
    last = doc["steps"][-1]
    (root / last["directory"] / last["chosen_file"]).write_text("{}")
    report = gates.finished(root, sources=3, digest=gates.selection_digest(IDS))
    assert any("does not open" in f for f in report.failed), report.failed


def test_the_job_cli_and_the_line_take_a_chain_spec(tmp_path) -> None:
    from .sites import make_site

    spec_path = make_chain(tmp_path)
    assert job.main([str(spec_path), "--check"]) == 0
    site, _ = make_site(tmp_path / "s")
    with pytest.raises(ValueError, match=r"no \[jobs.chains\] shape"):
        line.launch_line(spec_path, line.load_site(site))
    site.write_text(site.read_text() + "[jobs.chains]\ncpus = 4\nmemory_gb = 2\ntime_minutes = 9\n")
    text = line.launch_line(spec_path, line.load_site(site), check_only=True)
    assert f"chains/{CHAIN}.toml (" in text.splitlines()[1]
    assert "-c 4 --mem=2G -t 9" in text


def test_a_refusal_run_as_a_module_prints_stop(tmp_path) -> None:
    """As o runs it: ``python -m af.ops.job`` makes job.py ``__main__``, while chainjob raises
    af.ops.job's JobError. A refused chain check must end in a STOP line and exit 1, not a
    traceback, because the o lines grep for STOP."""
    import os
    import subprocess
    import sys

    spec_path = make_chain(tmp_path)
    spec_path.write_text(spec_path.read_text().replace(f'dataset = "{CHAIN}"', 'dataset = "a/b/c"'))
    # the child resolves af exactly as this process did (repo root, editable install)
    path = os.pathsep.join(entry for entry in sys.path if entry)
    done = subprocess.run(
        [sys.executable, "-m", "af.ops.job", str(spec_path), "--check"],
        cwd=tmp_path,
        env={"PYTHONPATH": path, "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 1, done.stdout + done.stderr
    assert "Traceback" not in done.stderr, done.stderr
    stop = [x for x in done.stdout.splitlines() if x.startswith("STOP: ")]
    assert stop and "1 check(s) failed" in stop[0], done.stdout
    assert f"the chain file is {CHAIN}, not the spec's a/b/c" in done.stdout


def test_a_seeded_chain_must_pin_its_seed_chart(tmp_path) -> None:
    """07-v12, 6 Dec: the seed is a chart, not a table; the selection digest does not cover it."""
    import shutil

    from af.chain.__main__ import main as chain_main
    from af.store.work import Work

    spec_path = make_chain(tmp_path)
    Work.create(tmp_path / "made")
    run = tmp_path / "run.toml"
    made = run.read_text().replace('/work"', '/made"')
    (tmp_path / "made.toml").write_text(made)
    chain = tmp_path / "chains" / f"{CHAIN}.toml"
    assert chain_main([str(chain), str(tmp_path / "made.toml")]) == 0
    doc = json.loads((tmp_path / "made" / "chains" / CHAIN / "chain.json").read_text())
    last = doc["steps"][-1]
    seed = tmp_path / "seed.ace"
    shutil.copy(
        tmp_path / "made" / "chains" / CHAIN / last["directory"] / last["chosen_file"], seed
    )
    chain.write_text(chain.read_text().replace("seed = 1\n", f'seed = 1\nfirst_map = "{seed}"\n'))
    with pytest.raises(job.JobError, match="seed chart not pinned"):
        chainjob.check(chainjob.load_chain_spec(spec_path))
    pin = f'[[pins]]\npath = "seed.ace"\nsha256 = "{sha256_path(seed)}"\n'
    spec_path.write_text(spec_path.read_text().replace("pins = []\n", "") + pin)
    chainjob.check(chainjob.load_chain_spec(spec_path))


def test_the_preflight_refuses_a_seed_layer_no_table_covers(tmp_path) -> None:
    """07's seed-coverage refusal (af.chain.engine.check_seed_coverage) is in the preflight too, so
    a batch's pre-check stops the job before an allocation does: the seed reads one table twice."""
    import shutil

    from af.chain.__main__ import main as chain_main
    from af.chart.ace import read_chart, write_chart
    from af.store.work import Work

    spec_path = make_chain(tmp_path)
    Work.create(tmp_path / "made")
    (tmp_path / "made.toml").write_text(
        (tmp_path / "run.toml").read_text().replace('/work"', '/made"')
    )
    chain = tmp_path / "chains" / f"{CHAIN}.toml"
    assert chain_main([str(chain), str(tmp_path / "made.toml")]) == 0
    doc = json.loads((tmp_path / "made" / "chains" / CHAIN / "chain.json").read_text())
    last = doc["steps"][-1]
    seed_path = tmp_path / "seed.ace"
    shutil.copy(
        tmp_path / "made" / "chains" / CHAIN / last["directory"] / last["chosen_file"], seed_path
    )
    seed = read_chart(seed_path)
    seed.info["S"] = [seed.info["S"][0], *seed.info["S"]]
    seed.titres.layers = [seed.titres.layers[0], *seed.titres.layers]
    write_chart(seed, seed_path)
    first = seed.info["S"][0]["D"]
    date = f"{first[:4]}-{first[4:6]}-{first[6:8]}"
    plain = chain.read_text().replace("seed = 1\n", f'seed = 1\nfirst_map = "{seed_path}"\n')
    chain.write_text(plain + "[seed_chart]\nbridge = true\n")
    pin = f'[[pins]]\npath = "seed.ace"\nsha256 = "{sha256_path(seed_path)}"\n'
    spec_path.write_text(spec_path.read_text().replace("pins = []\n", "") + pin)
    with pytest.raises(job.JobError, match=f"1 seed layer.s. no table covers: {date}"):
        chainjob.check(chainjob.load_chain_spec(spec_path))
    chain.write_text(plain + f"[seed_chart]\nbridge = true\nuncovered_layer_dates = [{date}]\n")
    chainjob.check(chainjob.load_chain_spec(spec_path))  # declared: the job may run


def test_the_tables_pin_must_be_the_chains_own(tmp_path) -> None:
    spec_path = make_chain(tmp_path)
    text = spec_path.read_text().replace(
        f'[tables]\ndataset = "{TABLES}"', '[tables]\ndataset = "x/y"'
    )
    spec_path.write_text(text)
    with pytest.raises(job.JobError, match=f"the chain reads tables {TABLES}; the spec pins x/y"):
        chainjob.check(chainjob.load_chain_spec(spec_path))
    spec_path.write_text(text.split("[tables]")[0])
    with pytest.raises(job.JobError, match=f"the chain reads tables {TABLES}; the spec pins None"):
        chainjob.check(chainjob.load_chain_spec(spec_path))


def make_dir_chain(root: Path) -> Path:
    """A chain of table files (AD/ae inputs): no tables dataset, a directory under the spec."""
    from ..chain.synthetic import make_tables

    make_tables(root / "tables", "h9-hi-test-lab", n_tables=3)
    Store.create(root / "store")
    chain = root / "chains" / "testlab" / "h9" / "main.toml"
    chain.parent.mkdir(parents=True)
    chain.write_text(
        'name = "h9-hi-test-lab"\nseed = 1\n[tables]\ndirectory = "../../../tables"\n'
        'group = "h9-hi-test-lab"\n[options]\nminimum_column_basis = "none"\nscratch_starts = 3\n'
        "scratch_refine = 1\n" + select_block(root)
    )
    (root / "run.toml").write_text(
        'optimiser = "core"\nnumerics = "original"\nthreads = 1\npublish = false\n'
        f'[paths]\nstore = "{root / "store"}"\nwork = "{root / "work"}"\n[runner]\nkind = "local"\n'
    )
    found = chainjob.values(chain, root / "run.toml")
    spec = root / "dir-job.toml"
    spec.write_text(
        f'kind = "chain"\nchain = "chains/testlab/h9/main.toml"\nrun_config = "run.toml"\n'
        f'dataset = "testlab/h9/main"\nsources = {found["sources"]}\n'
        f'selection_digest = "{found["selection_digest"]}"\n'
        f'tables_dir_digest = "{found["tables_dir_digest"]}"\ntarget = "new"\npins = []\n'
    )
    return spec


def test_a_chain_of_table_files_pins_their_bytes(tmp_path) -> None:
    """00-v35, 6 Dec: one digest over the files, not a pin per file."""
    spec_path = make_dir_chain(tmp_path)
    found = chainjob.values(
        tmp_path / "chains" / "testlab" / "h9" / "main.toml", tmp_path / "run.toml"
    )
    assert found["sources"] == 3 and "tables" not in found
    chainjob.check(chainjob.load_chain_spec(spec_path))
    table = sorted((tmp_path / "tables").glob("*.ace"))[1]
    table.write_bytes(table.read_bytes() + b" ")  # same table id, different bytes
    with pytest.raises(job.JobError, match="the table files' digest is"):
        chainjob.check(chainjob.load_chain_spec(spec_path))


def test_the_dir_digest_goes_with_a_chain_of_table_files_only(tmp_path) -> None:
    spec_path = make_dir_chain(tmp_path / "d")
    text = spec_path.read_text()
    spec_path.write_text("\n".join(x for x in text.splitlines() if "tables_dir_digest" not in x))
    with pytest.raises(job.JobError, match="must pin tables_dir_digest"):
        chainjob.check(chainjob.load_chain_spec(spec_path))
    store_spec = make_chain(tmp_path / "s")
    store_spec.write_text('tables_dir_digest = "' + "0" * 64 + '"\n' + store_spec.read_text())
    with pytest.raises(job.JobError, match="for a chain of table files; this one reads a store"):
        chainjob.check(chainjob.load_chain_spec(store_spec))


def test_the_line_sends_table_files_under_the_spec(tmp_path) -> None:
    from .sites import make_site

    spec_path = make_dir_chain(tmp_path)
    site, _ = make_site(tmp_path / "s")
    site.write_text(site.read_text() + "[jobs.chains]\ncpus = 4\nmemory_gb = 2\ntime_minutes = 9\n")
    sent = line.launch_line(spec_path, line.load_site(site)).splitlines()[1]
    names = sorted(p.name for p in (tmp_path / "tables").glob("*.ace"))
    assert all(f"tables/{name} (" in sent for name in names), sent


def test_a_chain_spec_may_carry_its_own_time_limit(tmp_path) -> None:
    """00-v35, 6 Dec: chains run 2 h to 17 h; the spec's limit wins over the site's."""
    from .sites import make_site

    spec_path = make_chain(tmp_path)
    site, _ = make_site(tmp_path / "s")
    site.write_text(
        site.read_text() + "[jobs.chains]\ncpus = 16\nmemory_gb = 8\ntime_minutes = 120\n"
    )
    loaded = line.load_site(site)
    assert "-c 16 --mem=8G -t 120 " in line.launch_line(spec_path, loaded)
    spec_path.write_text("time_minutes = 1080\n" + spec_path.read_text())
    text = line.launch_line(spec_path, loaded)
    assert "-c 16 --mem=8G -t 1080 " in text and "limit 1080 min" in text
    spec_path.write_text(spec_path.read_text().replace("time_minutes = 1080", "time_minutes = 0"))
    with pytest.raises(Exception, match="time_minutes must be at least 1"):
        chainjob.load_chain_spec(spec_path)


def test_no_time_limit_unless_one_is_named(tmp_path) -> None:
    """A partition with no MaxTime runs a job to its end, and a limit guessed too short killed a
    good chain at its own -t (9 Dec 2026). A site shape without time_minutes sets no -t; a spec
    may also say no_time_limit = true over a site that names one, but not both settings."""
    from .sites import make_site

    spec_path = make_chain(tmp_path)
    site, env = make_site(tmp_path / "s")
    site.write_text(site.read_text() + "[jobs.chains]\ncpus = 16\nmemory_gb = 8\n")
    text = line.launch_line(spec_path, line.load_site(site))
    command = text.rstrip("\n").rsplit("\n", 1)[-1]
    assert "-c 16 --mem=8G -J " in command and " -t " not in command
    assert "NO time limit" in text and "limit " not in text.replace("NO time limit", "")
    spec_path.write_text("time_minutes = 300\n" + spec_path.read_text())
    assert "--mem=8G -t 300 " in line.launch_line(spec_path, line.load_site(site))

    site.write_text(site.read_text() + "time_minutes = 4320\n")
    spec_path.write_text(
        spec_path.read_text().replace("time_minutes = 300", "no_time_limit = true")
    )
    text = line.launch_line(spec_path, line.load_site(site))
    assert " -t " not in text.rstrip("\n").rsplit("\n", 1)[-1] and "NO time limit" in text
    spec_path.write_text("time_minutes = 60\n" + spec_path.read_text())
    with pytest.raises(Exception, match="at most one of time_minutes and no_time_limit"):
        chainjob.load_chain_spec(spec_path)


def test_a_spec_sets_its_own_cpus_and_its_threads_must_fit(tmp_path) -> None:
    """00-v35/00-v36, 6 Dec: one chain needs 24 CPUs where the others take the site's 16, and a
    run config asking for more threads than the job is given is refused, not oversubscribed."""
    from .sites import make_site

    spec_path = make_chain(tmp_path)
    site, _ = make_site(tmp_path / "s")
    site.write_text(
        site.read_text() + "[jobs.chains]\ncpus = 16\nmemory_gb = 8\ntime_minutes = 120\n"
    )
    loaded = line.load_site(site)
    spec_path.write_text("cpus = 24\ntime_minutes = 1080\n" + spec_path.read_text())
    assert "-c 24 --mem=8G -t 1080 " in line.launch_line(spec_path, loaded)
    run = spec_path.parent / chainjob.load_chain_spec(spec_path).run_config
    run.write_text(run.read_text().replace("threads = 1\n", "threads = 24\n"))
    assert "-c 24 " in line.launch_line(spec_path, loaded)  # 24 threads in 24 CPUs: fits
    spec_path.write_text(spec_path.read_text().replace("cpus = 24\n", ""))
    with pytest.raises(ValueError, match="asks for 24 threads; the job shape has 16 CPUs"):
        line.launch_line(spec_path, loaded)  # the site's 16: refused
    run.write_text(run.read_text().replace("threads = 24\n", "threads = 0\n"))
    assert "-c 16 " in line.launch_line(spec_path, loaded)  # 0 = all cores: takes what it gets
    spec_path.write_text("cpus = 0\n" + spec_path.read_text())
    with pytest.raises(Exception, match="cpus must be at least 1"):
        chainjob.load_chain_spec(spec_path)


def test_peak_memory_is_recorded_and_printed(tmp_path, capsys) -> None:
    """07-v12, 6 Dec: o's sacct MaxRSS is blank, so each job records its own."""
    spec_path = make_chain(tmp_path)
    assert job.main([str(spec_path)]) == 0
    out = capsys.readouterr().out
    assert re.search(r"^PEAK MEMORY self=\d+ children=\d+ (KiB|bytes)$", out, re.M), out
    store = Store.open(tmp_path / "store")
    ref = store.current("chains", CHAIN)
    launch = json.loads((store.version_dir(ref) / "PROVENANCE.json").read_text())["launch"]
    assert launch["peak_memory"]["self"] > 0 and launch["peak_memory"]["unit"] in ("KiB", "bytes")
    assert job.main([str(spec_path), "--check"]) == 1  # a refusal prints it too
    assert "PEAK MEMORY" in capsys.readouterr().out


def test_a_sent_table_directory_must_be_written_relative(tmp_path) -> None:
    """An absolute path under the spec's directory names this machine's copy, not the site's."""
    from .sites import make_site

    spec_path = make_dir_chain(tmp_path)
    chain = tmp_path / "chains" / "testlab" / "h9" / "main.toml"
    chain.write_text(chain.read_text().replace("../../../tables", str(tmp_path / "tables")))
    site, _ = make_site(tmp_path / "s")
    site.write_text(site.read_text() + "[jobs.chains]\ncpus = 4\nmemory_gb = 2\ntime_minutes = 9\n")
    with pytest.raises(ValueError, match="write it relative to the chain file"):
        line.launch_line(spec_path, line.load_site(site))


def test_a_new_chain_must_state_its_scratch_refine(tmp_path) -> None:
    """Q458 (00-v36, 6 Dec 2026): the default 5 reproduces the chains made before the option; a
    new chain that left the option out would silently take it, so its job stops."""
    spec_path = make_chain(tmp_path)
    chain = tmp_path / "chains" / f"{CHAIN}.toml"
    chain.write_text(chain.read_text().replace("scratch_refine = 1\n", ""))
    with pytest.raises(job.JobError, match="a new chain must state scratch_refine"):
        chainjob.check(chainjob.load_chain_spec(spec_path))
    old = "scratch_starts = 3\n"
    stated = chain.read_text().replace(old, old + "scratch_refine = 5\n")
    chain.write_text(stated)
    chainjob.check(chainjob.load_chain_spec(spec_path))  # stated, even as the old value, passes
