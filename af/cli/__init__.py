"""``af``: one-word commands, run inside a report round or the standing workspace (Q626;
design AF-CLI-DESIGN-V2, approved 10 Dec 2026).

Why: a round used to be run through a hand-written ``./build`` (21 to 144 lines, its release
and pins typed in) and some 45 ``python -m af.*`` entry points. Sarah: "Please make the one word
commands now". ``af`` is a thin dispatcher over those same entry points:

- It finds its layer by walking up from the working directory to ``round.toml`` (a round,
  :mod:`af.round`) or ``af.toml`` (the workspace, :mod:`af.workspace`, verbs in
  :mod:`af.cli.workspace`); no path is typed on the command line.
- It runs as the round's own release: an ``af`` of any other release re-executes
  ``<releases>/<release>/bin/af``, and that one stops unless it is the release named, so a
  re-execution cannot loop and a round is never drawn by whichever ``af`` came first on PATH.
- Each verb builds an entry point's command line from ``round.toml``, prints it to stderr (so
  stdout stays the module's own), runs it as ``python -I -m <module>`` with the release's
  python, and returns its exit status unchanged (a signal N gives 128+N). Nothing runs after a
  failure that could hide it.
- The checks around drawing are :mod:`af.round.guards`, run before and after.

Exit status: the module's own; 1 when a check fails; 2 when the command or config is unusable.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

from af.report.build import BuildError, cited_datasets
from af.report.figures import FigureError
from af.report.provenance import ProvenanceError
from af.round.config import Round, find_round, load_round
from af.round.guards import (
    drawn_problems,
    pin_problems,
    pin_rows,
    pinned_map_problems,
    slots,
    store_changes,
)
from af.round.pin import write_pins
from af.store import Store, StoreError
from af.util.config import ConfigError
from af.util.select import Item, resolve

REEXEC = "--af-reexec-of"

Runner = Callable[[Sequence[str], Path], int]
Execv = Callable[[str, Sequence[str]], object]


class CliError(Exception):
    """A command that cannot run as asked; exit status 2."""


@dataclass(frozen=True)
class Verb:
    usage: str
    module: str
    summary: str


ROUND_VERBS = (
    Verb("af help", "-", "this list"),
    Verb("af status", "af.round", "each pin against the store's CURRENT (read only)"),
    Verb(
        "af maps SEL... [--variant V]",
        "af.map.build",
        "draw the selected map slots; pins checked before, drawn versions and the store after",
    ),
    Verb(
        "af report [--variant V]",
        "af.report.build",
        "build the report PDF from the drawn figures; pins checked before, the store after",
    ),
    Verb(
        "af round download --site S --name N | --place DIR",
        "af.round.download",
        "write the line that copies the round's pinned versions from the server's store; then"
        " check that copy and add it to the round's store (Q709)",
    ),
    Verb(
        "af round pin SEL...",
        "af.round.pin",
        "record the store's CURRENT of the selected datasets (the maps' chains and every dataset"
        " the report's figures cite, any kind) as the round's pins",
    ),
)

SELECTORS_HELP = (
    "SEL: all, a slot or dataset name, or hyphen-joined words (h3, h3-neut, h1-crick);"
    " several are a union. A word that selects nothing is an error."
)


def say(message: str) -> None:
    print(f"af: {message}", file=sys.stderr, flush=True)


def run_command(command: Sequence[str], cwd: Path) -> int:
    """Run one entry point; its exit status unchanged (a signal N gives 128+N)."""
    say(shlex.join(command))
    sys.stdout.flush()  # what af printed comes before the module's output, even into a file
    code = subprocess.run(list(command), cwd=cwd).returncode
    return 128 - code if code < 0 else code


def ensure_release(
    wanted: str,
    releases: Path,
    args: Sequence[str],
    reexec_of: str | None,
    *,
    running: str | None,
    execv: Execv,
) -> None:
    """Return when this af is release ``wanted``; otherwise re-execute that release's af. An af
    that was itself re-executed and is still not ``wanted`` stops: it would loop."""
    target = releases / wanted / "bin" / "af"
    if running == wanted:
        return
    if reexec_of is not None:
        raise CliError(
            f"re-executed as release {reexec_of} ({target}), but this af is release"
            f" {running or 'none (not a release)'}: stopping rather than looping"
        )
    if not target.is_file():
        raise CliError(
            f"the round's release {wanted} has no {target}: it predates the af command, or is"
            " not built. Name a release that has one in round.toml."
        )
    say(f"this af is release {running or 'none (not a release)'}; running release {wanted}")
    execv(str(target), [str(target), f"{REEXEC}={wanted}", *args])
    raise CliError(f"could not run {target}")  # execv returns only when it fails


def main(argv: Sequence[str] | None = None) -> int:
    """The ``af`` console script."""
    from af.util.running import running_af

    return run(
        list(sys.argv[1:] if argv is None else argv),
        cwd=Path.cwd(),
        running=running_af()["release"],
        execv=_execv,
        runner=run_command,
    )


def _execv(path: str, argv: Sequence[str]) -> NoReturn:
    os.execv(path, list(argv))


def entry() -> NoReturn:
    sys.exit(main())


def run(args: list[str], *, cwd: Path, running: str | None, execv: Execv, runner: Runner) -> int:
    reexec_of = None
    if args and args[0].startswith(f"{REEXEC}="):
        reexec_of = args.pop(0).partition("=")[2]
    try:
        found = find_round(cwd)
        if found is None:
            if args in ([], ["help"]):
                print_help()
                return 0
            raise CliError(
                "not inside a round or the workspace: no round.toml or af.toml here or above"
            )
        layer, path = found
        if layer == "workspace":
            from af.cli import workspace as ws
            from af.workspace import load_workspace

            space = load_workspace(path)
            ensure_release(
                space.config.release,
                space.config.paths.releases,
                args,
                reexec_of,
                running=running,
                execv=execv,
            )
            return ws.dispatch(space, args, runner)
        round_ = load_round(path)
        ensure_release(
            round_.config.release,
            round_.config.paths.releases,
            args,
            reexec_of,
            running=running,
            execv=execv,
        )
        return dispatch(round_, args, runner)
    except (CliError, ValueError, StoreError, OSError) as error:
        say(str(error))
        return 2


def print_help(round_: Round | None = None) -> None:
    where = f"round {round_.root}" if round_ else "a round (a folder with round.toml)"
    print(f"af: one-word commands for {where}\n")
    width = max(len(v.usage) for v in ROUND_VERBS)
    for verb in ROUND_VERBS:
        print(f"  {verb.usage:{width}s}  {verb.summary}  [{verb.module}]")
    print(f"\n{SELECTORS_HELP}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="af", add_help=False)
    verbs = parser.add_subparsers(dest="verb")
    verbs.add_parser("help", add_help=False)
    verbs.add_parser("status", add_help=False)
    maps = verbs.add_parser("maps", add_help=False)
    maps.add_argument("words", nargs="*")
    maps.add_argument("--variant")
    report = verbs.add_parser("report", add_help=False)
    report.add_argument("--variant")
    round_verbs = verbs.add_parser("round", add_help=False).add_subparsers(dest="action")
    pin = round_verbs.add_parser("pin", add_help=False)
    pin.add_argument("words", nargs="*")
    get = round_verbs.add_parser("download", add_help=False)
    get.add_argument("--site", type=Path)
    get.add_argument("--name")
    get.add_argument("--place", type=Path)
    get.add_argument("--laptop-store", type=Path, action="append", default=[])
    return parser


def dispatch(round_: Round, args: Sequence[str], runner: Runner) -> int:
    options = _parser().parse_args(list(args))
    if options.verb in (None, "help"):
        print_help(round_)
        return 0
    if options.verb == "status":
        return status(round_)
    if options.verb == "maps":
        return maps(round_, options.words, options.variant, runner)
    if options.verb == "report":
        return report(round_, options.variant, runner)
    if options.verb == "round" and options.action == "pin":
        return pin(round_, options.words)
    if options.verb == "round" and options.action == "download":
        return download(round_, options)
    raise CliError(f"no such command: af {' '.join(args)} (af help lists them)")


# ---- the verbs ---------------------------------------------------------------------------


def _drawn_chains(round_: Round) -> list[str]:
    chains: list[str] = []
    for step in round_.config.maps.values():
        chains += [s.chain for s in slots(step.config) if s.chain]
    return list(dict.fromkeys(chains))


def _checked_before(round_: Round, problems: list[str]) -> bool:
    rows = pin_rows(round_.config.paths.store, round_.config.pins, _drawn_chains(round_))
    problems = pin_problems(rows) + problems
    for line in problems:
        say(line)
    if problems:
        say("checks failed: nothing drawn")
        return False
    say(f"pins OK ({len(rows)} rows)")
    return True


def _store_untouched(round_: Round, since_ns: int) -> bool:
    if not round_.config.guards.store_untouched:
        return True
    changed = store_changes(round_.config.paths.store, since_ns)
    for path in changed:
        say(f"STORE WRITTEN: {path}")
    return not changed


def status(round_: Round) -> int:
    rows = pin_rows(round_.config.paths.store, round_.config.pins, _drawn_chains(round_))
    for row in rows:
        mark = "ok   " if row.ok else "DIFF "
        print(f"{mark}{row.dataset}  pinned {row.pinned or '-'}  CURRENT {row.current or '-'}")
        if row.note:
            print(f"       {row.note}")
    print(f"{sum(r.ok for r in rows)} of {len(rows)} at their pins")
    return 0


def maps(round_: Round, words: Sequence[str], variant: str | None, runner: Runner) -> int:
    name, step = round_.variant(round_.config.maps, "maps", variant)
    round_slots = slots(step.config)
    items = [Item(s.folder, (s.folder,) + ((s.chain,) if s.chain else ())) for s in round_slots]
    chosen = resolve(words, items, round_.vocabulary)
    say(f"maps ({name}): {len(chosen)} of {len(items)} slot(s): {' '.join(chosen)}")
    problems = pinned_map_problems(round_slots) if round_.config.guards.no_pinned_maps else []
    if not _checked_before(round_, problems):
        return 1
    step.figures.mkdir(parents=True, exist_ok=True)
    only = [] if len(chosen) == len(items) else [a for f in chosen for a in ("--only", f)]
    since = time.time_ns()
    code = runner(
        [
            sys.executable,
            "-I",
            "-m",
            "af.map.build",
            "--config",
            str(step.config),
            "--store",
            str(round_.config.paths.store),
            "--out",
            str(step.figures),
            "--launch-config",
            str(round_.path),
            *only,
        ],
        round_.root,
    )
    untouched = _store_untouched(round_, since)
    if code:
        return code
    if round_.config.guards.drawn_at_pins:
        bad, summary = drawn_problems(step.figures, round_.config.pins)
        for line in bad:
            say(line)
        say(summary)
        if bad:
            return 1
    return 0 if untouched else 1


def report(round_: Round, variant: str | None, runner: Runner) -> int:
    name, step = round_.variant(round_.config.report, "report", variant)
    say(f"report ({name})")
    if not _checked_before(round_, []):
        return 1
    step.out.mkdir(parents=True, exist_ok=True)
    manifest = ["--manifest", str(step.manifest)] if step.manifest else []
    since = time.time_ns()
    code = runner(
        [
            sys.executable,
            "-I",
            "-m",
            "af.report.build",
            str(step.config),
            "--figures",
            str(step.figures),
            "--store",
            str(round_.config.paths.store),
            "--out",
            str(step.out),
            *manifest,
            "--round",
            str(round_.path),
        ],
        round_.root,
    )
    untouched = _store_untouched(round_, since)
    return code or (0 if untouched else 1)


def _cited(round_: Round) -> dict[str, list[str]]:
    """Every dataset the round's reports' figures cite directly, any kind (Q709: the round pins
    each). A report whose figures cannot be read yet (not all drawn) is said, not skipped
    silently: its datasets are then not offered."""
    cited: dict[str, list[str]] = {}
    for name, step in round_.config.report.items():
        try:
            found = cited_datasets(step.config, step.figures)
        except (BuildError, ConfigError, FigureError, ProvenanceError, OSError) as error:
            say(f"pin: report {name} not read, so its figures' datasets are not offered: {error}")
            continue
        for dataset, slots_ in found.items():
            cited.setdefault(dataset, []).extend(slots_)
    return cited


def download(round_: Round, options: argparse.Namespace) -> int:
    """Q709: the round reads its pinned versions from the server, into its own store."""
    from af.ops.line import load_site
    from af.round import download as dl

    if options.place is not None:
        if options.site or options.name:
            raise CliError("af round download --place DIR takes no --site or --name")
        copy = dl.place(options.place, round_.config.paths.store, options.laptop_store)
        say(f"download: {len(copy.versions)} version(s) in {copy.root}")
        return 0
    if options.site is None or options.name is None:
        raise CliError("af round download needs --site and --name (or --place DIR)")
    pins = dl.round_pins(round_.config.pins, [s.config for s in round_.config.maps.values()])
    line = dl.write_line(pins, load_site(options.site), round_.root / "download" / options.name,
                         options.name)  # fmt: skip
    say(f"download: {len(pins)} pin(s); the line is {line}")
    return 0


def pin(round_: Round, words: Sequence[str]) -> int:
    cited = _cited(round_)
    datasets = list(dict.fromkeys([*round_.config.pins, *_drawn_chains(round_), *cited]))
    folders: dict[str, list[str]] = {}
    for step in round_.config.maps.values():
        for s in slots(step.config):
            if s.chain:
                folders.setdefault(s.chain, []).append(s.folder)
    items = [Item(d, (d, d.split("/", 1)[1], *folders.get(d, ()))) for d in datasets]
    chosen = resolve(words, items, round_.vocabulary)
    say(f"pin: {len(chosen)} of {len(items)} dataset(s)")
    store = Store.open(round_.config.paths.store)
    new = {}
    for dataset in chosen:
        kind, name = dataset.split("/", 1)
        version = store.current(kind, name).version
        old = round_.config.pins.get(dataset)
        print(
            f"{dataset}  {old or '(new)'} -> {version}" + ("  unchanged" if old == version else "")
        )
        new[dataset] = version
    backup = write_pins(round_, new)
    print(f"round.toml written; the old one is {backup}" if backup else "round.toml unchanged")
    return 0
