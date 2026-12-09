"""af.ops.steps: a chain planned as one job per step and per arm (Q533)."""

from __future__ import annotations

import itertools
import os
import subprocess
import sys
from pathlib import Path

import pytest

from af.ops.scheduler import Slurm
from af.ops.steps import (
    JOBS_FILE,
    ORDERS,
    SUBMITTED,
    Node,
    main,
    plan_steps,
    submit_script,
    verdict,
)


def names(plan: list[Node]) -> list[str]:
    return [n.name for n in plan]


def after(plan: list[Node]) -> dict[str, tuple[str, ...]]:
    return {n.name: n.after for n in plan}


def test_both_arms_of_a_step_wait_for_the_previous_choice_only() -> None:
    """Mode A: a step's two arms run at once, each on its own node; the choice waits for both."""
    plan = plan_steps(2)
    assert names(plan) == [
        "first-0000",
        *("scr-0001", "inc-0001", "choose-0001"),
        *("scr-0002", "inc-0002", "choose-0002"),
        "publish",
    ]
    deps = after(plan)
    assert deps["inc-0001"] == deps["scr-0001"] == ("first-0000",)
    assert deps["inc-0002"] == deps["scr-0002"] == ("choose-0001",)
    assert deps["choose-0002"] == ("inc-0002", "scr-0002")
    assert deps["publish"] == ("choose-0002",)


def test_incremental_first_puts_the_incremental_arm_in_ahead_of_its_scratch_arm() -> None:
    assert names(plan_steps(1, order="incremental-first"))[:3] == [
        "first-0000",
        "inc-0001",
        "scr-0001",
    ]


def test_scratch_ahead_submits_every_scratch_arm_first() -> None:
    """Mode B (needs the recorded seed list): from the named step on, a scratch arm needs nothing,
    so a busy site takes all of them first and the incremental chain after."""
    plan = plan_steps(3, scratch_ahead_from=2, order="scratch-first")
    assert names(plan)[:2] == ["scr-0002", "scr-0003"]
    deps = after(plan)
    assert deps["scr-0002"] == deps["scr-0003"] == ()
    assert deps["scr-0001"] == ("first-0000",)  # before the named step: today's rule
    assert deps["inc-0003"] == ("choose-0002",)


def test_a_scratch_arm_that_cannot_win_is_measured_but_not_waited_for() -> None:
    """step_choice = "incremental": the choice never reads the scratch arm, so the chain walks on
    without it; publish still waits for every arm, so each is in the record."""
    deps = after(plan_steps(2, scratch_decides=False))
    assert deps["choose-0001"] == ("inc-0001",)
    assert deps["publish"] == ("choose-0002", "scr-0001", "scr-0002")


def test_made_steps_and_made_arms_are_not_planned_again() -> None:
    """Q532: a resubmission keeps every map already made, a lone made arm included."""
    plan = plan_steps(3, made=frozenset({"first-0000", "choose-0001", "scr-0002"}))
    assert names(plan) == [
        "inc-0002",
        "choose-0002",
        "scr-0003",
        "inc-0003",
        "choose-0003",
        "publish",
    ]
    deps = after(plan)
    assert deps["inc-0002"] == ()  # its step 1 is chosen: free to start
    assert deps["choose-0002"] == ("inc-0002",)  # the made scratch arm is read, not waited for


def test_a_chosen_step_needs_neither_arm_kept() -> None:
    assert "inc-0001" not in names(plan_steps(1, made=frozenset({"first-0000", "choose-0001"})))


def test_names_that_are_not_this_chains_jobs_are_refused() -> None:
    with pytest.raises(ValueError, match="made names no job of this chain: choose-0009"):
        plan_steps(2, made=frozenset({"choose-0009"}))
    with pytest.raises(ValueError, match="order 'fastest'"):
        plan_steps(2, order="fastest")
    with pytest.raises(ValueError, match="scratch_ahead_from 3: not a step in 1..2"):
        plan_steps(2, scratch_ahead_from=3)


@pytest.mark.parametrize(
    ("order", "ahead", "decides"), list(itertools.product(ORDERS, (None, 1, 3), (True, False)))
)
def test_every_plan_submits_a_job_after_the_jobs_it_needs(order, ahead, decides) -> None:
    """afterok needs each dependency's id, so it must have been submitted first; and every job
    of the chain is planned exactly once."""
    plan = plan_steps(4, scratch_ahead_from=ahead, scratch_decides=decides, order=order)
    seen: set[str] = set()
    for node in plan:
        assert set(node.after) <= seen, (node.name, node.after)
        seen.add(node.name)
    assert len(seen) == len(plan) == 1 + 3 * 4 + 1


# ----------------------------------------------------------------------
# the site script, under a fake scheduler that keeps what it was asked

FAKE_SBATCH = """#!/bin/bash
c=$(cat count 2>/dev/null || echo 100); c=$((c + 1)); echo $c > count
for a in "$@"; do printf '%s\\t' "$a"; done >> argv; echo >> argv
case " $* " in *" --job-name=t-{fail} "*) echo "sbatch: error: refused" >&2; exit 1;; esac
echo "$c;o"
"""


def submit(tmp_path: Path, plan: list[Node], fail: str = "-") -> subprocess.CompletedProcess:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, text in (("sbatch", FAKE_SBATCH.replace("{fail}", fail)),
                       ("scancel", '#!/bin/bash\necho "$@" >> scancelled\n')):  # fmt: skip
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    script = submit_script(
        plan,
        prefix="t",
        options=lambda n: ["--cpus-per-task=1" if n.arm == "choose" else "--cpus-per-task=16"],
        command=lambda n: f"python -m af.ops.job spec.toml --step {n.step} --arm {n.arm}",
    )
    (tmp_path / "submit.sh").write_text(script)
    return subprocess.run(
        ["/bin/bash", "submit.sh"],
        cwd=tmp_path,
        env={"PATH": f"{bin_dir}:/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )


def submissions(tmp_path: Path) -> list[tuple[str, str, list[str]]]:
    """(id, job name, dependency ids) per sbatch call, in the order they were made."""
    out = []
    for i, row in enumerate((tmp_path / "argv").read_text().splitlines()):
        argv = row.rstrip("\t").split("\t")
        name = next(a.split("=", 1)[1] for a in argv if a.startswith("--job-name="))
        deps = [a.split(":")[1:] for a in argv if a.startswith("--dependency=afterok:")]
        assert "--kill-on-invalid-dep=yes" in argv and "--parsable" in argv
        out.append((str(101 + i), name.removeprefix("t-"), deps[0] if deps else []))
    return out


def run_queue(subs: list[tuple[str, str, list[str]]], fails: set[str]) -> dict[str, str]:
    """What the scheduler does with them: a job runs once its dependencies completed, and is
    cancelled when one did not (kill-on-invalid-dep). Submission order is a topological order."""
    state: dict[str, str] = {}
    by_id: dict[str, str] = {}
    for job_id, name, deps in subs:
        if any(state[by_id[d]] != "COMPLETED" for d in deps):
            state[name] = "CANCELLED"
        else:
            state[name] = "FAILED" if name in fails else "COMPLETED"
        by_id[job_id] = name
    return state


def test_the_script_submits_each_job_after_the_ids_it_needs(tmp_path) -> None:
    plan = plan_steps(2)
    done = submit(tmp_path, plan)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.rstrip().endswith(f"{SUBMITTED} 8 of 8")
    subs = submissions(tmp_path)
    ids = {name: job_id for job_id, name, _ in subs}
    assert [name for _, name, _ in subs] == names(plan)
    for _, name, deps in subs:
        assert deps == [ids[a] for a in after(plan)[name]], name
    assert (tmp_path / JOBS_FILE).read_text().splitlines()[1] == f"scr-0001 {ids['scr-0001']}"


def test_a_failed_arm_cancels_what_needs_it_and_the_resubmission_is_the_rest(tmp_path) -> None:
    """Q532 end to end: one arm fails; the scheduler cancels exactly the jobs downstream of it;
    planned again from what was made, the chain is those jobs and no other."""
    plan = plan_steps(3)
    assert submit(tmp_path, plan).returncode == 0
    state = run_queue(submissions(tmp_path), fails={"scr-0002"})
    lost = {n for n, s in state.items() if s != "COMPLETED"}
    assert lost == {
        "scr-0002",
        "choose-0002",
        *("inc-0003", "scr-0003", "choose-0003"),
        "publish",
    }
    made = frozenset(n for n, s in state.items() if s == "COMPLETED")
    assert "inc-0002" in made  # the arm that ran is kept
    again = plan_steps(3, made=made)
    assert set(names(again)) == lost
    assert after(again)["choose-0002"] == ("scr-0002",)


def test_a_refused_submission_cancels_everything_already_queued(tmp_path) -> None:
    """All or nothing: half a chain in the queue would run steps whose successors nothing
    submits."""
    done = submit(tmp_path, plan_steps(2), fail="inc-0002")
    assert done.returncode == 3
    assert "STOP: inc-0002: sbatch exit 1" in done.stdout
    assert (tmp_path / "scancelled").read_text().split() == ["101", "102", "103", "104", "105"]
    assert "cancelled the 5 job(s) submitted" in done.stdout
    assert SUBMITTED not in done.stdout


# ----------------------------------------------------------------------
# the read-only status: one line per job, then the chain's state

JOBS = [("first-0000", "101"), ("scr-0001", "102"), ("inc-0001", "103"), ("publish", "104")]


def test_the_status_names_the_failure_before_anything_else() -> None:
    lines, state = verdict(
        JOBS, {"101": "COMPLETED", "102": "OUT_OF_MEMORY", "103": "COMPLETED", "104": "CANCELLED"}
    )
    assert state == "FAILED"
    assert lines[1] == "scr-0001 job 102: OUT_OF_MEMORY"
    assert lines[-1] == "FAILED: scr-0001; 1 job(s) cancelled after it"


def test_waiting_done_stopped_and_unknown() -> None:
    lines, state = verdict(JOBS, {"101": "COMPLETED", "102": "RUNNING", "103": "PENDING"})
    assert state == "UNKNOWN" and lines[-1] == "UNKNOWN: no state understood for publish"
    lines, state = verdict(
        JOBS, {"101": "COMPLETED", "102": "RUNNING", "103": "PENDING", "104": "PENDING"}
    )
    assert (state, lines[-1]) == ("WAITING", "WAITING: 1 running, 2 pending, 1 completed of 4")
    lines, state = verdict(JOBS, dict.fromkeys(("101", "102", "103", "104"), "COMPLETED"))
    assert (state, lines[-1]) == ("CHAIN DONE", "CHAIN DONE: 4 of 4 job(s) completed")
    _, state = verdict(JOBS, {"101": "COMPLETED", "102": "CANCELLED", "103": "PENDING"})
    assert state == "STOPPED"
    _, state = verdict(JOBS, dict.fromkeys(("101", "102", "103", "104"), "SUSPENDED"))
    assert state == "UNKNOWN"  # an answer not understood is never read as progress


def test_the_queue_wins_over_accounting_and_a_cancel_reason_is_read() -> None:
    states = Slurm.parse_states(
        ["103|RUNNING\n", "101|COMPLETED\n103|PENDING\n104|CANCELLED by 5\n"]
    )
    assert states == {"101": "COMPLETED", "103": "RUNNING", "104": "CANCELLED"}


def test_the_status_module_runs_on_the_site_and_exits_by_state(tmp_path) -> None:
    """``python -m af.ops.steps status`` with the site's scheduler commands, read-only."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "squeue").write_text("#!/bin/bash\necho '104|PENDING'\n")
    (bin_dir / "sacct").write_text(
        "#!/bin/bash\nprintf '101|COMPLETED\\n102|COMPLETED\\n103|COMPLETED\\n'\n"
    )
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    (tmp_path / JOBS_FILE).write_text("".join(f"{n} {i}\n" for n, i in JOBS))
    done = subprocess.run(
        [sys.executable, "-m", "af.ops.steps", "status", JOBS_FILE, "--scheduler", "slurm"],
        cwd=tmp_path,
        env={"PATH": f"{bin_dir}:/usr/bin:/bin", "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 4, done.stdout + done.stderr
    assert done.stdout.splitlines()[-1] == "WAITING: 0 running, 1 pending, 3 completed of 4"
    (tmp_path / JOBS_FILE).write_text("publish\n")
    assert main(["status", str(tmp_path / JOBS_FILE), "--scheduler", "slurm"]) == 2
