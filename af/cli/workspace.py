"""``af`` in the standing workspace (``af.toml``): the long-lived work between meetings.

Read-only verbs run at once. A verb that writes the store prints its plan and runs only with
``--go <id>`` of that plan (:mod:`af.workspace.plan`). Every verb is a dispatch to an existing,
reviewed entry point; nothing here writes a store itself.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path

from af.cli import SELECTORS_HELP, CliError, Runner, Verb, say
from af.util.select import Item, resolve
from af.workspace import Workspace
from af.workspace.place import Staged, held, staged
from af.workspace.plan import check_go, keep, plan_id
from af.workspace.status import dataset_rows, render, round_pins

WORKSPACE_VERBS = (
    Verb("af help", "-", "this list"),
    Verb(
        "af status [SEL...]",
        "af.workspace",
        "each chain and tree's CURRENT, and which rounds pin which version (read only)",
    ),
    Verb("af jobs [--days N | --all]", "af.ops.remote", "our jobs on the site (read only there)"),
    Verb(
        "af fetch [--list] [--days N | --all]",
        "af.ops.remote",
        "stage every newly published version from the site (writes the staging area only)",
    ),
    Verb(
        "af place [SEL...] [--go ID]",
        "af.ops.fetch",
        "place staged versions into the store: the plan, then --go its id",
    ),
    Verb(
        "af tables [--go ID]",
        "af.tables.update",
        "re-read the raw tables into the store: the plan and a dry run, then --go its id",
    ),
    Verb("af pull ARGS...", "gisaid-extractor", "the GISAID extractor's own command, as given"),
)


def print_help(workspace: Workspace) -> None:
    print(f"af: one-word commands for the workspace {workspace.root}\n")
    width = max(len(v.usage) for v in WORKSPACE_VERBS)
    for verb in WORKSPACE_VERBS:
        print(f"  {verb.usage:{width}s}  {verb.summary}  [{verb.module}]")
    print(f"\n{SELECTORS_HELP}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="af", add_help=False)
    verbs = parser.add_subparsers(dest="verb")
    verbs.add_parser("help", add_help=False)
    status = verbs.add_parser("status", add_help=False)
    status.add_argument("words", nargs="*")
    for name in ("jobs", "fetch"):
        sub = verbs.add_parser(name, add_help=False)
        when = sub.add_mutually_exclusive_group()
        when.add_argument("--days", type=float)
        when.add_argument("--all", action="store_true")
        if name == "fetch":
            sub.add_argument("--list", action="store_true")
    place = verbs.add_parser("place", add_help=False)
    place.add_argument("words", nargs="*")
    place.add_argument("--go")
    tables = verbs.add_parser("tables", add_help=False)
    tables.add_argument("--go")
    pull = verbs.add_parser("pull", add_help=False)
    pull.add_argument("rest", nargs=argparse.REMAINDER)
    return parser


def dispatch(workspace: Workspace, args: Sequence[str], runner: Runner) -> int:
    options = _parser().parse_args(list(args))
    if options.verb in (None, "help"):
        print_help(workspace)
        return 0
    if options.verb == "status":
        return status(workspace, options.words)
    if options.verb in ("jobs", "fetch"):
        return remote(workspace, options, runner)
    if options.verb == "place":
        return place(workspace, options.words, options.go, runner)
    if options.verb == "tables":
        return tables(workspace, options.go, runner)
    if options.verb == "pull":
        return pull(workspace, options.rest, runner)
    raise CliError(f"no such command: af {' '.join(args)} (af help lists them)")


def _module(module: str, *args: str) -> list[str]:
    return [sys.executable, "-I", "-m", module, *args]


def status(workspace: Workspace, words: Sequence[str]) -> int:
    pins = round_pins(workspace.config.paths.rounds)
    rows = dataset_rows(workspace.config.paths.store, pins)
    if words:
        items = [Item(r.dataset, (r.dataset, r.dataset.split("/", 1)[1])) for r in rows]
        chosen = set(resolve(words, items, workspace.vocabulary))
        say(f"status: {len(chosen)} of {len(rows)} dataset(s)")
        rows = [r for r in rows if r.dataset in chosen]
    print(render(rows, pins), end="")
    return 0


def remote(workspace: Workspace, options: argparse.Namespace, runner: Runner) -> int:
    when = (
        ["--all"]
        if options.all
        else ([] if options.days is None else ["--days", f"{options.days:g}"])
    )
    site = ["--site", str(workspace.config.site.file)]
    if options.verb == "jobs":
        return runner(_module("af.ops.remote", *site, "status", *when), workspace.root)
    paths = workspace.config.paths
    listing = ["--list"] if options.list else []
    command = _module(
        "af.ops.remote", *site, "fetch", "--into", str(paths.staging),
        "--held-in", str(paths.store), *when, *listing,
    )  # fmt: skip
    return runner(command, workspace.root)


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _plan_or_go(workspace: Workspace, verb: str, text: str, go: str | None) -> bool:
    """Print and keep the plan; True only when ``go`` is its id. Without ``go`` the caller ends
    with :func:`_how_to_go`, after anything it shows for review (a dry run), so the line to type
    is the last one printed."""
    keep(workspace.config.paths.plans, verb, text)
    print(text, end="", flush=True)
    if go is None:
        return False
    check_go(go, text)
    say(f"plan {go} confirmed")
    return True


def _how_to_go(workspace: Workspace, verb: str, text: str) -> None:
    kept = Path(workspace.config.paths.plans) / f"{verb}-{plan_id(text)}.txt"
    print(f"plan {plan_id(text)} kept as {kept}\nto run it: af {verb} --go {plan_id(text)}")


def place(workspace: Workspace, words: Sequence[str], go: str | None, runner: Runner) -> int:
    paths = workspace.config.paths
    found = staged(paths.staging)
    items = [Item(s.label, (s.label, f"{s.kind}/{s.dataset}", s.dataset)) for s in found]
    chosen = set(resolve(words or ["all"], items, workspace.vocabulary)) if items else set()
    todo: list[Staged] = []
    lines = [
        "af place",
        f"release {workspace.config.release}",
        f"store {paths.store} ({' '.join(workspace.place_flags())})",
        f"staging {paths.staging}",
    ]
    for item in (s for s in found if s.label in chosen):
        if not item.done:
            lines.append(f"  NOT FINISHED (no DONE; not placed): {item.label}  {item.path}")
        elif held(paths.store, item):
            lines.append(f"  held already (not placed): {item.label}")
        else:
            todo.append(item)
            lines.append(f"  PLACE {item.label}  from {item.path}  manifest {item.manifest_sha256}")
    lines.append(f"{len(todo)} to place")
    text = "\n".join(lines) + "\n"
    if not todo:
        print(text, end="")
        return 0
    if not _plan_or_go(workspace, "place", text, go):
        _how_to_go(workspace, "place", text)
        return 0
    for item in todo:
        code = runner(
            _module("af.ops.fetch", "place", str(item.path), "--into", str(paths.store),
                    *workspace.place_flags()),
            workspace.root,
        )  # fmt: skip
        if code:
            say(f"stopped at {item.label} (exit {code}); the versions after it were not placed")
            return code
    return 0


def _named_store(config: Path) -> str:
    """The tables config's own [paths] store, as written: it need not be the workspace's."""
    try:
        return str(tomllib.loads(Path(config).read_text())["paths"]["store"])
    except (KeyError, TypeError, tomllib.TOMLDecodeError):
        return "(none named: af.tables.update will refuse it)"


def tables(workspace: Workspace, go: str | None, runner: Runner) -> int:
    config = workspace.config.paths.tables_config
    command = _module("af.tables.update", str(config))
    text = (
        "af tables\n"
        f"release {workspace.config.release}\n"
        f"config {config} sha256 {_sha256(config)}\n"
        f"writes the store its config names: {_named_store(config)}\n"
        f"runs {' '.join(command[2:])}\n"
    )
    if not _plan_or_go(workspace, "tables", text, go):
        say("the dry run (reads every input, writes nothing):")
        code = runner([*command, "--dry-run"], workspace.root)
        if code:
            say(f"the dry run failed (exit {code}): fix that before any --go")
            return code
        _how_to_go(workspace, "tables", text)
        return 0
    return runner(command, workspace.root)


def pull(workspace: Workspace, rest: Sequence[str], runner: Runner) -> int:
    extractor = workspace.config.paths.gisaid_extractor
    if extractor is None:
        raise CliError(
            "af.toml names no [paths] gisaid_extractor; run the extractor yourself, e.g."
            " <gisaid-extractor>/.venv/bin/python <gisaid-extractor>/gisaid_extract.py plan"
        )
    command = [str(extractor / ".venv" / "bin" / "python"), str(extractor / "gisaid_extract.py")]
    return runner([*command, *rest], extractor)
