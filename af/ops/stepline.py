"""Print the one command that sends a chain spec to a site as per-step jobs. Never run it.

    python -m af.ops.stepline SPEC --site SITE --order ORDER [--scratch-ahead-from K]
    python -m af.ops.stepline SPEC --site SITE --status

The chain's steps become one scheduler job per step and per arm (af.ops.steps, Q533), ordered
by ``afterok`` alone. The command is for a person to read and run, like af.ops.line's:

- the spec's files are re-hashed here (an edit after printing stops it), the remote directory
  must not exist (a line runs once), and the files are copied (af.ops.line.sending);
- on the site the copies are re-hashed strictly, the free-space floor is checked, and the job's
  own checks run once (``af.ops.job SPEC --check``, which must end ``CHECK ONLY``);
- then ``python -m af.ops.steps submit`` plans the jobs from the site's store and work area (a
  resubmission plans only what is not made, Q532) and submits them all or none. The command
  returns: nothing waits for the chain. ``--status`` prints the read-only command that says
  where it is (``python -m af.ops.steps status``).

The arm jobs (and step 0's and publish) take the site's ``chains`` shape and the spec's own CPUs
and limit, as one chain job does; a choice takes ``chain-choose``, which the site file must
have (it is not guessed: design rule 4).
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

from af.ops.batch import CHECKED
from af.ops.job import spec_kind
from af.ops.line import Site, _shape, load_site, plan, sending
from af.ops.steps import JOBS_FILE, ORDERS, SUBMITTED

CHOOSE_SHAPE = "chain-choose"


def steps_line(
    spec_path: Path, site: Site, *, order: str, scratch_ahead_from: int | None = None
) -> str:
    """The comment block and the command, as text to print."""
    if order not in ORDERS:
        raise ValueError(f"order {order!r}: known {', '.join(ORDERS)}")
    if spec_kind(Path(spec_path)) != "chain":
        raise ValueError(f"{spec_path} is not a chain spec: only a chain has steps")
    job = plan(spec_path, site)
    spec_path, files, remote, name, shape = (
        job.spec_path,
        job.files,
        job.remote,
        job.name,
        job.shape,
    )
    choose = _shape(site, CHOOSE_SHAPE)
    python = f"{site.root}/releases/{site.release}/bin/python"
    exclude = ",".join(site.exclude)
    arm_options = (
        f"-p {site.partition} -c {shape.cpus} --mem={shape.memory_gb}G -t {shape.time_minutes}"
        f" --exclude={exclude}"
    )
    choose_options = (
        f"-p {site.partition} -c {choose.cpus} --mem={choose.memory_gb}G -t {choose.time_minutes}"
        f" --exclude={exclude}"
    )
    submit = [
        python, "-m", "af.ops.steps", "submit", spec_path.name, "--scheduler", site.scheduler,
        "--prefix", name, "--python", python, "--order", order,
        *([] if scratch_ahead_from is None else ["--scratch-ahead-from", str(scratch_ahead_from)]),
        "--arm-options", arm_options, "--choose-options", choose_options,
    ]  # fmt: skip
    q = shlex.quote
    hashes = "".join(f"{sha}  {file}\\n" for file, sha in files.items())
    on_site = (
        f"cd {q(remote)} || exit 2; "
        f"printf {q(hashes)} | sha256sum -c --quiet --strict "
        "|| { echo 'STOP: copies differ'; exit 3; }; "
        f"free=$(df -Pk {q(site.root)} | awk 'NR == 2 {{print int($4 / 1048576)}}'); "
        f'if [ "${{free:-0}}" -lt {site.min_free_gb} ]; then '
        f'echo "STOP: $free GB free under {site.root}, below {site.min_free_gb}"; exit 5; fi; '
        f"out=$({job.check} 2>&1); rc=$?; "
        f"if [ $rc != 0 ] || ! printf '%s\\n' \"$out\" | grep -qx {q(CHECKED)}; then "
        "printf '%s\\n' \"$out\"; "
        'echo "STOP: af.ops.job --check refused (exit $rc): nothing submitted"; exit 4; fi; '
        f"echo {q(f'CHECKED {spec_path.stem}')}; "
        f"{shlex.join(submit)}"
    )
    local, fresh, copies = sending(files, remote, site)
    log = f"{spec_path.stem}-steps.log"
    ssh = "ssh -o ServerAliveInterval=30"
    command = (
        f"cd {q(str(spec_path.parent))} "
        f"&& {{ {local} || {{ echo 'STOP: a file changed since this line was printed'; "
        "false; }; } "
        f"&& {{ test ! -e {q(log)} || {{ echo 'STOP: {log} exists: this line already ran'; "
        "false; }; } "
        f"&& {ssh} {site.host} {q(fresh)} </dev/null "
        f"&& {copies} "
        f"&& {{ {ssh} {site.host} {q(on_site)} </dev/null 2>&1 | tee {q(log)}; "
        f"grep -q '^{SUBMITTED} ' {q(log)}; }}"
    )
    ahead = (
        "" if scratch_ahead_from is None else f", scratch arms ahead from step {scratch_ahead_from}"
    )
    comment = [
        f"# af.ops steps line for {spec_path.name} on {site.host}: the chain as per-step jobs"
        f" (order {order}{ahead}), then gate and publish.",
        f"# Sends {', '.join(f'{f} ({s[:16]})' for f, s in files.items())} to {remote}/,",
        f"# checks once with release {site.release}, then plans on the site and submits every job"
        f" named {name}-* at once, all or none, and RETURNS.",
        f"# Arms {shape.cpus} CPU, {shape.memory_gb}G, {shape.time_minutes} min; choices"
        f" {choose.cpus} CPU, {choose.memory_gb}G, {choose.time_minutes} min; partition"
        f" {site.partition}, excluding {exclude}.",
        "# Where it is: af.ops.stepline ... --status.",
    ]
    return "\n".join([*comment, command]) + "\n"


def status_line(spec_path: Path, site: Site) -> str:
    """A read-only command: every job's state and the chain's (af.ops.steps status)."""
    job = plan(spec_path, site)
    python = f"{site.root}/releases/{site.release}/bin/python"
    query = [python, "-m", "af.ops.steps", "status", JOBS_FILE, "--scheduler", site.scheduler]
    on_site = (
        f"cd {shlex.quote(job.remote)} || {{ echo 'STOP: no {job.remote}: the line never ran'; "
        f"exit 2; }}; {shlex.join(query)}"
    )
    comment = (
        f"# af.ops steps status of {Path(spec_path).name} on {site.host}: read-only. Exit 0 when "
        "the chain is done, 4 while it waits, 1 when it failed or was stopped."
    )
    return (
        f"{comment}\nssh -o ServerAliveInterval=30 {site.host} {shlex.quote(on_site)} </dev/null\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("spec", type=Path)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--order", choices=ORDERS)
    parser.add_argument("--scratch-ahead-from", type=int)
    parser.add_argument("--status", action="store_true", help="the read-only status command")
    args = parser.parse_args(argv)
    if not args.status and args.order is None:
        parser.error("--order is required to send a chain")
    try:
        site = load_site(args.site)
        if args.status:
            text = status_line(args.spec, site)
        else:
            text = steps_line(
                args.spec, site, order=args.order, scratch_ahead_from=args.scratch_ahead_from
            )
    except ValueError as error:
        print(f"REFUSE: {error}", file=sys.stderr)
        return 1
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
