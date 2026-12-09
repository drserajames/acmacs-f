#!/usr/bin/env python3
"""Make a frozen, self-contained af install for one commit: a *release*.

Why: a long run (a chain replay, a tree build, a report) must use the same af code
from its first job to its last. A shared editable clone that someone pulls mid-run
mixes new Python with an old compiled optimiser. That happened on `o` on 25 Sep 2026,
and an H1 chain had to be rerun from scratch. A release can't change after it is made.

    python3 tools/make-release.py --repo <git clone> --rev <commit> \\
        --releases <dir> --micromamba <path> --mamba-root <dir> \\
        [--cxx /usr/bin/g++] [--extras dev,geo] [--link <path>] [--resolve] \\
        [--tools-rev origin/master] [--wheels <dir>]

It makes ``<releases>/<sha12>/`` containing:

- ``src/``: the commit's files (``git archive``; not a clone, so it cannot be pulled);
- ``env/``: its own micromamba environment, which also freezes the tool versions.
  micromamba hard-links from its package cache, so a release costs little disk. **Packages
  are locked per platform:** if an earlier complete release in ``<releases>`` was built for
  this platform from a byte-identical environment.yml, the newest such release's
  ``conda-explicit.txt`` and pip-only pins are replayed exactly, with no solve, and the new
  release's locks are checked to be identical to it. If environment.yml only **adds**
  dependencies to the newest earlier release's (its channels and every other line kept), that
  release's lock is replayed and *extended*: the added packages are installed with every
  locked package frozen, and the new lock must be the old one plus packages only (nothing
  moved, nothing removed), or the release stops. Any other change to environment.yml stops
  the release unless ``--resolve`` is given; then, and for the first release on this
  platform, environment.yml is solved afresh, and every package may move.
  A lock is never replayed on another platform: each site's releases dir is its own chain;
  but the first release on a new platform may take its **versions** from another platform's
  release, ``--versions-from <that release>/conda-explicit.txt``: environment.yml is solved
  with every locked package pinned to its version (``name==version``; the builds are this
  platform's), the pip-only pins beside it are installed, and the release stops unless every
  locked package is there at its version (an Intel Mac matched to the laptop's osx-arm64
  release, 8 Dec 2026: all 192 packages solve on osx-64 at their versions; solved freely, 56
  moved). It is recorded in RELEASE.toml; later releases on that platform replay their own lock;
- af installed into ``env`` **non-editable**, with the C++ optimiser built there using
  ``--cxx`` (recorded), in a clean environment. Compiler flags exported by your shell
  (LDFLAGS, CPPFLAGS, …) are not inherited;
- checks: every runtime dependency af declares (pyproject.toml, with the extras installed)
  is present at a version it accepts, so a dependency added to pyproject.toml but not to
  environment.yml stops the release instead of being silently missing (a replay installs af
  with ``--no-deps``); af and its compiled optimisers import from inside the release; ``af.run.smoke
  --local`` passes; the optimisers built here keep their arithmetic (below); every tool test
  passes with ``--require-tools`` (``UNPROVIDED_TOOLS`` excepted);
- ``RELEASE.toml`` (commit, compiler, arithmetic, figure fonts, versions, host, time),
  ``conda-explicit.txt`` and ``pip-freeze.txt``, written last. The whole tree is then made
  read-only;
- ``CONTENTS.txt``: first, ``# packages:`` lines saying how the env was made (replayed or
  solved, and why) and every package that moved since the newest earlier release on this
  platform, generated from the two releases' locks; then every pull request merged into the
  commit's history, newest first, one per line
  (``#182<TAB>maps-align<TAB><merge sha><TAB><date><TAB><title>``). A project that
  pins a release can see whether it has the change it needs with ``grep '^#182' CONTENTS.txt``,
  without a clone or a git walk. A commit made on that line directly, not through a pull
  request (a release branch's cherry-picks), is listed too, in its place:
  ``-<TAB><subject><TAB><sha><TAB><date><TAB>cherry picked from <source sha>``.

**The optimiser's arithmetic.** The C++ compiler is the system's, outside the package locks:
two releases with identical locks can hold optimisers built by different compilers, and an
operating-system update changes the compiler unasked. So the build that was just made is
tested, in two ways, and ``RELEASE.toml`` says what was found.

- A build offers two arithmetics (``af.map.optimise.NUMERICS_OFFERED``): the default, under a
  contract of the same bits on every machine, and the original, which repeats only on the
  machine and compiler that built it. The commit's ``tests/map/test_numerics.py`` is run
  against the installed af: it compares maps it makes with hashes recorded in that file. Any
  failure stops the release, and so does a skipped test: a check that did not run must not
  read as one that passed. ``numerics_default`` and ``numerics_offered`` record the names;
  two releases with the same non-empty default give the same map bits from the same input.
- The original has no recorded hashes, since they would belong to one machine. It is
  compared with the newest earlier release for this platform in ``<releases>``, by the
  commit's ``tools/check-original-arithmetic.py``. Different bits stop the release: maps
  made with the original would no longer repeat here. When that is expected (a new system
  compiler), ``--accept-original-change`` lets the build finish and the change is recorded.
  ``original_reference`` and ``original_result`` say which release it was compared with and
  the answer; with no earlier release there, that it was not compared.
  ``original_tool_commit`` names the commit whose tool made the comparison.

**The figure fonts.** The build fetches them itself (``fonts/CMakeLists.txt``, hash-checked), so
they are not in the package locks either. A build with ``af.fonts`` must have them installed
inside the release, or it stops; ``fonts_archive_url``, ``fonts_archive_sha256`` and
``fonts_version`` record which (the TeX Gyre archive), and ``fonts_courier_prime_url``,
``fonts_courier_prime_sha256`` and ``fonts_courier_prime_version`` the one Courier Prime file.
A commit from before them records the fields empty.

**The pip-only packages.** The conda lock pins each package with a checksum; ``pip-freeze.txt``
pins the pip-only ones (the dev extras) by version alone, and pip fetches them from PyPI.
``--wheels <dir>`` installs every pip package from ``<dir>`` instead, with no index: the
directory holds the wheels and a ``SHA256SUMS`` (``sha256sum`` format) listing every one of
them, fetched and hashed elsewhere. Before anything is built, each wheel must match its line and
every wheel must be listed, or the release stops. ``pip_wheels`` records the lines it checked;
empty, the pip packages came from the index.

A commit from before the contract declares no arithmetic and has no such tests: it still
builds, the log says there was nothing to check, and the names are empty. Its optimiser is
the original, so it is still compared with the release before: by the tool, and the table the
tool runs (``tests/map/test_numerics.py``), from ``--tools-rev`` in the same clone. That
defaults to ``origin/master``, where the release steps take make-release itself from.

The last line printed is the release's python, ``<release>/bin/python`` (``bin`` links
to ``env/bin``). Launch runs with it, and every Python job
they submit inherits it (``Job.python_module`` uses ``sys.executable``). Point tool paths
in configs at ``<release>/env/bin/``.

Run a release's python from outside any acmacs-f checkout (or with ``python -P``):
``python -c``/``-m`` put the current directory first on sys.path, so inside a checkout it
would import that checkout's af. af refuses that when its python is a release.

Running it again for a commit that already has a release just verifies it and prints the
python. A half-made release (no RELEASE.toml) is refused unless ``--replace-incomplete``.
``--link`` points a stable symlink (e.g. the laptop's ``~/AC/eu/af-env``) at the release.
To delete one: ``chmod -R u+w <release> && rm -rf <release>``.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import fcntl
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from pathlib import Path

RELEASE_FILE = "RELEASE.toml"


def main() -> int:
    args = parse_args()
    repo = args.repo.resolve()
    sha = git(repo, "rev-parse", "--verify", f"{args.rev}^{{commit}}")
    releases = args.releases.resolve()
    releases.mkdir(parents=True, exist_ok=True)
    release = releases / sha[:12]
    with locked(releases / ".lock"):
        if (release / RELEASE_FILE).is_file():
            print(f"release {sha[:12]} exists; verifying", flush=True)
            verify_imports(release)
        else:
            build(args, repo, sha, release)
    if args.link:
        relink(args.link, release)
        print(public_python(args.link))
    else:
        print(public_python(release))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", type=Path, required=True, help="a git clone holding --rev")
    parser.add_argument("--rev", required=True, help="commit, tag or branch to release")
    parser.add_argument("--releases", type=Path, required=True, help="directory of releases")
    parser.add_argument("--micromamba", type=Path, required=True, help="micromamba executable")
    parser.add_argument("--mamba-root", type=Path, required=True, help="MAMBA_ROOT_PREFIX")
    parser.add_argument("--cxx", help="C++ compiler for the optimiser (recorded); default c++")
    parser.add_argument("--extras", default="dev,geo", help="af extras to install")
    parser.add_argument("--link", type=Path, help="point this symlink at the release")
    parser.add_argument("--replace-incomplete", action="store_true")
    parser.add_argument(
        "--resolve",
        action="store_true",
        help="solve environment.yml afresh, every package free to move: needed when "
        "environment.yml changed other than by adding dependencies; by default an earlier "
        "release's packages are replayed exactly (or extended by the added ones)",
    )
    parser.add_argument(
        "--versions-from",
        type=Path,
        help="the first release on this platform only: another platform's release's "
        "conda-explicit.txt (its pip-freeze.txt beside it), whose package versions this "
        "release must have, each built for this platform",
    )
    parser.add_argument(
        "--time-solve",
        action="store_true",
        help="time the package solve alone first (a micromamba --dry-run), so a slow "
        "'environment' stage can be split into solving and fetching/linking",
    )
    parser.add_argument(
        "--accept-original-change",
        action="store_true",
        help="finish the release although its original optimiser arithmetic gives different "
        "bits from the newest earlier release here (expected after a system compiler change); "
        "recorded in RELEASE.toml",
    )
    parser.add_argument(
        "--tools-rev",
        default="origin/master",
        help="for a commit from before the arithmetic contract, the commit in --repo whose "
        "tools/check-original-arithmetic.py compares its optimiser with the release before "
        "(recorded in RELEASE.toml); default %(default)s",
    )
    parser.add_argument(
        "--wheels",
        type=Path,
        help="install the pip packages from this directory's wheels, with no index; it must "
        "hold a SHA256SUMS listing every wheel in it, which is checked first and recorded",
    )
    return parser.parse_args()


def build(args: argparse.Namespace, repo: Path, sha: str, release: Path) -> None:
    # Before anything is made: a wheel that does not match its hash must stop the release
    # here, not after the environment is built.
    wheels = check_wheels(args.wheels) if args.wheels else {}
    source = pip_source(args.wheels)
    if release.exists():
        if not args.replace_incomplete:
            raise SystemExit(
                f"{release} exists but has no {RELEASE_FILE} (an interrupted build). "
                "Delete it, or pass --replace-incomplete."
            )
        remove_tree(release)
    started = now()
    src, env = release / "src", release / "env"
    src.mkdir(parents=True)
    step(f"exporting {sha[:12]} from {repo}", "export")
    archive = subprocess.run(
        ["git", "-C", str(repo), "archive", sha], check=True, capture_output=True
    )
    subprocess.run(["tar", "-x", "-C", str(src)], input=archive.stdout, check=True)

    base_env = clean_environment(args)
    choice = choose_lock(
        release.parent,
        (src / "environment.yml").read_bytes(),
        conda_platform(),
        args.resolve,
        versions_from=args.versions_from,
    )
    step(f"packages: {choice.reason}")
    spec = choice.replay / LOCK_FILE if choice.replay else src / "environment.yml"
    if choice.versions_from:
        spec = release / VERSIONS_SPEC
        spec.write_text(
            versions_spec(choice.versions_from.read_text(), (src / "environment.yml").read_text())
        )
    create = [str(args.micromamba), "create", "--yes", "--quiet", "--prefix", str(env)]
    create += ["--file", str(spec)]
    if args.time_solve and not choice.replay:
        # Repodata + solve only; nothing is written. The real create solves again (from the
        # now-warm repodata), so environment minus solve is about the fetch and link time:
        # on CSD3 that is hard links on Lustre (package cache and releases on one filesystem).
        step("solving environment.yml (dry run, timed alone)", "solve")
        run([*create, "--dry-run"], base_env)
    step(f"creating the environment from {spec.relative_to(release.parent)}", "environment")
    run(create, base_env)
    python = python_of(release)
    build_env = {**base_env, "PATH": f"{env / 'bin'}{os.pathsep}{base_env['PATH']}"}
    if choice.extend:
        step(f"adding {', '.join(choice.extend)}, every locked package frozen", "extend")
        run(extend_command(args.micromamba, env, choice), base_env)
    pinned = choice.replay / PIP_FILE if choice.replay else None
    if choice.versions_from:
        pinned = choice.versions_from.parent / PIP_FILE
    if pinned:
        step("installing the locked pip-only packages", "pip_lock")
        install_pip_pins(python, pinned.read_text(), build_env, release, source)
    # The first launch of a freshly installed cmake can take longer than scikit-build-core's
    # probe allows (macOS scans a new binary; NFS is slow on first read): it then reports
    # "Could not find CMake". Launch the build tools once, untimed.
    step("first launch of cmake and ninja", "tool_warmup")
    for tool in ("cmake", "ninja"):
        run([str(env / "bin" / tool), "--version"], build_env)
    step(
        f"installing af (non-editable, extras {args.extras}) with {build_env.get('CXX', 'c++')}",
        "install",
    )
    # On macOS, link the optimiser to the env's own libomp: numpy's OpenBLAS already loads
    # it, and a second libomp copy (e.g. Homebrew's) aborts the process at run time.
    # On Linux, a RUNPATH to the env's lib: _core's libgomp and libstdc++ then come from the
    # release whichever module loads first (o, 28 Sep: they came from the env only because
    # numpy happened to load first; imported first, _core would have pulled in the system's).
    openmp: list[str] = []
    if platform.system() == "Darwin":
        openmp = [f"--config-settings=cmake.define.AF_OPENMP_PREFIX={env}"]
    else:
        openmp = [f"--config-settings=cmake.define.CMAKE_INSTALL_RPATH={env / 'lib'}"]
    # Replaying a lock, every dependency is already in place at its locked version: --no-deps
    # stops pip fetching a newer one from PyPI (it took the day's newest dev extras before).
    no_deps = ["--no-deps"] if choice.replay or choice.versions_from else []
    install = [python, "-m", "pip", "install", "--no-build-isolation", *no_deps, *source, *openmp]
    run([*install, f"{src}[{args.extras}]"], build_env, cwd=release)

    step("verifying requirements, imports, linkage and the OpenMP runtime", "verify")
    verify_requirements(python, args.extras, build_env)
    verify_imports(release)
    verify_conda_dependencies(release / "env")
    verify_every_module(release, base_env["HOME"])
    verify_linkage(release)
    verify_one_openmp(python, build_env)
    fonts = verify_fonts(release)
    with tempfile.TemporaryDirectory() as scratch:
        step("smoke test", "smoke")
        smoke = [python, "-m", "af.run.smoke", "--local", "--work-dir", scratch]
        run(smoke, build_env, cwd=scratch)
        # The tests without the source tree beside them, so they exercise the installed af
        # (with its compiled optimiser), not src/af.
        (Path(scratch) / "tests").symlink_to(src / "tests")
        shutil.copy2(src / "pyproject.toml", Path(scratch) / "pyproject.toml")
        step("the optimiser's arithmetic", "numerics")
        numerics = verify_numerics(python, src, build_env, Path(scratch))
        step("the original arithmetic against the release before", "original")
        tool = None
        if choice.previous:
            tool = original_tool(src, sha, numerics, repo, args.tools_rev, Path(scratch))
        original = compare_original(
            python,
            tool,
            build_env,
            Path(scratch),
            choice.previous,
            accept_change=args.accept_original_change,
        )
        step("tool tests", "tool_tests")
        tool_tests = [python, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", "tool"]
        skips = [arg for name in UNPROVIDED_TOOLS for arg in ("--skip-tool", name)]
        run([*tool_tests, "--require-tools", *skips], build_env, cwd=scratch)

    step("recording", "record")
    lock = capture(
        [str(args.micromamba), "env", "export", "--explicit", "--prefix", str(env)], base_env
    )
    pip = capture([python, "-m", "pip", "freeze"], build_env)
    if choice.replay and choice.extend:
        added = check_extension(choice.replay, lock, pip)
        step(f"lock = {choice.replay.name}'s + {len(added)} package(s): {', '.join(added)}")
    elif choice.replay:
        check_replay(choice.replay, lock, pip)
    elif choice.versions_from:
        extra = check_versions(choice.versions_from, lock, pip)
        step(f"every package of {choice.versions_from} at its version; this platform's own: "
             f"{', '.join(extra) or 'none'}")  # fmt: skip
    (release / LOCK_FILE).write_text(lock)
    (release / PIP_FILE).write_text(pip)
    previous = None
    if choice.previous:
        previous = (
            (choice.previous / LOCK_FILE).read_text(),
            (choice.previous / PIP_FILE).read_text(),
        )
    packages = package_section(choice, previous, lock, pip)
    (release / "CONTENTS.txt").write_text(packages + contents(repo, sha))
    write_release_file(
        args, release, sha, started, build_env, numerics, original, fonts, wheels=wheels
    )
    (release / "bin").symlink_to("env/bin")  # so <release>/bin/python, like o's env/bin/python
    make_read_only(release)
    step(f"release {sha[:12]} ready in {release}")
    print(f"== stage times: {stage_summary()}", flush=True)


LOCK_FILE = "conda-explicit.txt"
PIP_FILE = "pip-freeze.txt"
VERSIONS_SPEC = "versions-from.yml"  # --versions-from: the spec solved, kept in the release

# Package locks. environment.yml has lower bounds only, so solving it again for every release
# let packages move between releases unasked (af67b40 -> 6653bec, 5 Oct 2026: nextclade
# 3.23.0 -> 3.24.0, openssl, sqlite; and the dev extras came from PyPI at the day's newest).
# A release whose environment.yml is byte-identical to an earlier release's ON THIS PLATFORM
# replays that release's exact packages instead. A lock lists one platform's binaries, so each
# site (laptop osx-arm64, o and CSD3 linux-64, each its own releases dir) keeps its own chain.

CONDA_PLATFORMS = {
    ("Darwin", "arm64"): "osx-arm64",
    ("Darwin", "x86_64"): "osx-64",
    ("Linux", "x86_64"): "linux-64",
    ("Linux", "aarch64"): "linux-aarch64",
}


def conda_platform() -> str:
    key = (platform.system(), platform.machine())
    if key not in CONDA_PLATFORMS:
        raise SystemExit(f"no conda platform known for {key}; add it to CONDA_PLATFORMS")
    return CONDA_PLATFORMS[key]


def lock_platform(text: str) -> str:
    """The ``# platform: <subdir>`` line micromamba writes into an explicit lock."""
    for line in text.splitlines():
        if line.startswith("# platform:"):
            return line.partition(":")[2].strip()
    raise SystemExit("a conda-explicit lock with no '# platform:' line: cannot tell its platform")


@dataclasses.dataclass(frozen=True)
class LockChoice:
    replay: Path | None  # the release whose packages are replayed; None = solve afresh
    previous: Path | None  # the newest earlier release on this platform, for the package diff
    platform: str
    reason: str
    extend: tuple[str, ...] = ()  # environment.yml's added dependencies, installed on the replay
    channels: tuple[str, ...] = ()  # where the added ones come from: environment.yml's channels
    versions_from: Path | None = None  # another platform's lock whose versions are pinned


def earlier_releases(releases: Path, platform_name: str) -> list[Path]:
    """Complete releases in ``releases`` built for ``platform_name``, newest first.

    Complete means RELEASE.toml (written last), the lock, the pip freeze and the
    environment.yml it came from. Releases for another platform are skipped by their lock's
    own platform line, not by where they live, so a copied-in lock can never be replayed
    on the wrong platform.
    """
    found = []
    for release in sorted(releases.iterdir()):
        files = (release / RELEASE_FILE, release / LOCK_FILE, release / PIP_FILE)
        if not all(path.is_file() for path in files) or not (release / "src").is_dir():
            continue
        if lock_platform((release / LOCK_FILE).read_text()) != platform_name:
            continue
        found.append((finished_at(release), release))
    return [release for _, release in sorted(found, reverse=True)]


FINISHED = re.compile(r'^finished = "([^"]+)"$', re.MULTILINE)


def finished_at(release: Path) -> datetime.datetime:
    """When a release was finished, from the line every make-release version writes.

    Read with a pattern, not tomllib: the sites run make-release under their bootstrap
    python, which may predate 3.11.
    """
    found = FINISHED.search((release / RELEASE_FILE).read_text())
    if not found:
        raise SystemExit(f"{release / RELEASE_FILE} has no finished time")
    return datetime.datetime.fromisoformat(found[1])


def choose_lock(
    releases: Path,
    environment_yml: bytes,
    platform_name: str,
    resolve: bool,
    *,
    versions_from: Path | None = None,
) -> LockChoice:
    """Replay the newest earlier release on this platform with the same environment.yml."""
    earlier = earlier_releases(releases, platform_name)
    previous = earlier[0] if earlier else None
    if versions_from is not None:
        return versions_choice(versions_from, earlier, platform_name, resolve)
    if resolve:
        return LockChoice(
            None, previous, platform_name, f"solved afresh ({platform_name}): --resolve"
        )
    for release in earlier:
        source = release / "src" / "environment.yml"
        if source.is_file() and source.read_bytes() == environment_yml:
            reason = (
                f"replayed the lock of {release.name} ({platform_name}): environment.yml identical"
            )
            return LockChoice(release, previous, platform_name, reason)
    if previous is None:
        reason = f"solved afresh: the first release on {platform_name} in {releases}"
        return LockChoice(None, previous, platform_name, reason)
    # Only the newest is extended: an older one's lock would also take back whatever moved since.
    source = previous / "src" / "environment.yml"
    old = source.read_text() if source.is_file() else ""
    new = environment_yml.decode()
    added, why = added_dependencies(old, new)
    if added is None:
        raise SystemExit(
            f"environment.yml changed since {previous.name} other than by adding dependencies "
            f"({why}). Pass --resolve to solve it afresh, every package free to move."
        )
    if not added:
        reason = (
            f"replayed the lock of {previous.name} ({platform_name}): environment.yml "
            "differs in comments or layout only"
        )
        return LockChoice(previous, previous, platform_name, reason)
    reason = (
        f"extended the lock of {previous.name} ({platform_name}): environment.yml adds "
        f"{', '.join(added)}"
    )
    channels = tuple(c for c in yaml_list(new, "channels") or [] if c != "nodefaults")
    return LockChoice(previous, previous, platform_name, reason, tuple(added), channels)


def versions_choice(
    lock: Path, earlier: list[Path], platform_name: str, resolve: bool
) -> LockChoice:
    """``--versions-from``: only for a first release, only from another platform's lock."""
    if not lock.is_file() or not (lock.parent / PIP_FILE).is_file():
        raise SystemExit(f"--versions-from {lock}: needs that file and {PIP_FILE} beside it")
    source = lock_platform(lock.read_text())
    if source == platform_name:
        raise SystemExit(
            f"--versions-from {lock} is a {platform_name} lock, this platform's own: a release "
            "here replays its own platform's lock, never pins to one"
        )
    if resolve:
        raise SystemExit("--versions-from pins every version; --resolve frees them: not both")
    if earlier:
        raise SystemExit(
            f"--versions-from is for the first release on {platform_name}; {earlier[0].name} "
            "is one already, so a release here replays its lock"
        )
    reason = (
        f"solved afresh ({platform_name}), every package pinned to its version in {lock} ({source})"
    )
    return LockChoice(None, None, platform_name, reason, versions_from=lock)


def versions_spec(lock: str, environment_yml: str) -> str:
    """environment.yml's channels, and its dependencies with every locked package pinned
    (``name==version``); a dependency the lock lacks keeps its own bound."""
    channels = yaml_list(environment_yml, "channels")
    dependencies = yaml_list(environment_yml, "dependencies")
    if channels is None or dependencies is None:
        raise SystemExit("environment.yml: no channels or dependencies list understood")
    locked = lock_packages(lock)
    pins = [f"{name}=={version}" for name, (version, _) in sorted(locked.items())]
    unlocked = [d for d in dependencies if re.split(r"[\s<>=!~]", d, maxsplit=1)[0] not in locked]
    lines = ["name: versions-from", "channels:", *(f"  - {c}" for c in channels)]
    lines += ["dependencies:", *(f"  - {d}" for d in pins + unlocked)]
    return "\n".join(lines) + "\n"


def check_versions(source: Path, lock: str, pip: str) -> list[str]:
    """Every package of ``source`` (another platform's lock) at its version in the new lock,
    and every pip-only pin unchanged; the builds may differ. Returns the new lock's own
    packages (this platform's only). Anything moved or missing stops the release."""
    old, new = lock_packages(source.read_text()), lock_packages(lock)
    moved = [f"{n} {v} -> {new[n][0]}" for n, (v, _) in sorted(old.items()) if n in new
             and new[n][0] != v]  # fmt: skip
    if missing := sorted(set(old) - set(new)):
        moved += [f"{n} {old[n][0]} -> absent" for n in missing]
    old_pins = pip_pins("\n".join(without_af((source.parent / PIP_FILE).read_text())))
    new_pins = pip_pins("\n".join(without_af(pip)))
    moved += [f"{pin} -> {new_pins.get(n, 'absent')}" for n, pin in sorted(old_pins.items())
              if new_pins.get(n) != pin]  # fmt: skip
    if moved:
        raise SystemExit(f"--versions-from {source}: not at its versions: " + "; ".join(moved))
    return sorted(set(new) - set(old))


def yaml_list(text: str, key: str) -> list[str] | None:
    """The items of a top-level ``key:`` list in environment.yml, comments dropped.

    A deliberately small reader (make-release runs under the sites' bootstrap python, which may
    lack a YAML library) for the one shape environment.yml has: ``key:`` at column 0, then
    ``  - item`` lines. A nested item (``- pip:``) or any other line inside the list gives None:
    not understood, so never extended from.
    """
    lines = text.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.rstrip() == f"{key}:")
    except StopIteration:
        return None
    items = []
    for line in lines[start + 1 :]:
        body = line.split("#", 1)[0].rstrip()
        if not body:
            continue
        if not line[0].isspace():
            break
        item = body.strip()
        if not item.startswith("- ") or item.endswith(":"):
            return None
        items.append(" ".join(item[2:].split()))
    return items


def yaml_frame(text: str) -> list[str]:
    """environment.yml's lines outside the dependencies list, comments and blanks dropped."""
    frame, inside = [], False
    for line in text.splitlines():
        body = line.split("#", 1)[0].rstrip()
        if not body:
            continue
        if not line[0].isspace():
            inside = body == "dependencies:"
        if not inside:
            frame.append(body)
    return frame


def added_dependencies(old: str, new: str) -> tuple[list[str] | None, str]:
    """The dependencies ``new`` adds to ``old``, if that is ALL that changed; else None and why.

    Channels, name and every other line must be the same, and every old dependency must still
    be there, spelled the same (a changed bound is a change, not an addition)."""
    old_deps, new_deps = yaml_list(old, "dependencies"), yaml_list(new, "dependencies")
    if old_deps is None or new_deps is None:
        return None, "a dependencies list this reader does not understand"
    if yaml_frame(old) != yaml_frame(new):
        return None, "lines outside the dependencies changed"
    if gone := [dep for dep in old_deps if dep not in new_deps]:
        return None, f"dependencies changed or removed: {', '.join(gone)}"
    return [dep for dep in new_deps if dep not in old_deps], ""


def extend_command(micromamba: Path, env: Path, choice: LockChoice) -> list[str]:
    """Install the added dependencies into a replayed env, every package already there frozen."""
    channels = [arg for channel in choice.channels for arg in ("-c", channel)]
    return [
        str(micromamba), "install", "--yes", "--quiet", "--prefix", str(env),
        "--freeze-installed", "--override-channels", *channels, *choice.extend,
    ]  # fmt: skip


def pip_pins(freeze: str) -> dict[str, str]:
    """``name==version`` lines of a pip freeze, by normalised name (``@`` lines are not pins)."""
    pins = {}
    for line in freeze.splitlines():
        name, sep, _ = line.partition("==")
        if sep and " @ " not in line:
            pins[normalise(name)] = line.strip()
    return pins


def normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower().strip()


def install_pip_pins(
    python: str, freeze: str, env: dict[str, str], cwd: Path, source: Sequence[str] = ()
) -> None:
    """Install, at their locked versions, the lock's pip packages the conda env lacks.

    The release's dev extras (pytest, ruff, mypy and their dependencies) come from PyPI, not
    conda, so the conda lock alone does not hold them. ``source`` is :func:`pip_source`'s.
    """
    installed = {
        normalise(line.partition("==")[0].partition(" @ ")[0])
        for line in capture([python, "-m", "pip", "freeze"], env).splitlines()
        if line.strip()
    }
    missing = [pin for name, pin in sorted(pip_pins(freeze).items()) if name not in installed]
    if missing:
        run([python, "-m", "pip", "install", "--no-deps", *source, *missing], env, cwd=cwd)


WHEEL_SUMS = "SHA256SUMS"


def check_wheels(directory: Path) -> dict[str, str]:
    """Wheel file name -> sha256, for a ``--wheels`` directory whose wheels all match.

    The wheels were fetched and hashed elsewhere and then copied: this is the check at this
    end. Every line of ``SHA256SUMS`` must name a wheel in the directory with that hash, and
    every wheel there must have a line, or pip could install one nobody hashed.
    """
    sums = directory / WHEEL_SUMS
    if not sums.is_file():
        raise SystemExit(f"--wheels {directory}: no {WHEEL_SUMS} there")
    listed: dict[str, str] = {}
    for number, line in enumerate(sums.read_text().splitlines(), 1):
        if not line.strip():
            continue
        digest, _, name = line.partition("  ")
        name = name.removeprefix("*")
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or not name or "/" in name:
            raise SystemExit(f"{sums}:{number}: not '<sha256>  <file name>': {line!r}")
        listed[name] = digest
    present = {path.name for path in directory.glob("*.whl")}
    if not present:
        raise SystemExit(f"--wheels {directory}: no wheels there")
    if unlisted := sorted(present - set(listed)):
        raise SystemExit(f"--wheels {directory}: not in {WHEEL_SUMS}: {', '.join(unlisted)}")
    for name, digest in sorted(listed.items()):
        path = directory / name
        if not path.is_file():
            raise SystemExit(f"--wheels {directory}: {WHEEL_SUMS} lists {name}, which is absent")
        if (found := hashlib.sha256(path.read_bytes()).hexdigest()) != digest:
            raise SystemExit(f"--wheels {directory}: {name} has sha256 {found}, not {digest}")
    return listed


def pip_source(wheels: Path | None) -> list[str]:
    """pip's options for where packages come from: the checked wheels alone, or the index."""
    return ["--no-index", "--find-links", str(wheels.resolve())] if wheels else []


def without_af(freeze: str) -> list[str]:
    """A pip freeze without af's own lines: they name where af came from (the release's src,
    or an editable worktree as ``-e …`` under a ``#`` comment), which is meant to differ."""
    return [
        line
        for line in freeze.splitlines()
        if not line.startswith(("acmacs-f ", "-e ", "#")) and line.strip()
    ]


def check_replay(replayed: Path, lock: str, pip: str) -> None:
    """A replay must reproduce the lock exactly, or the release is not what it claims to be."""
    if lock != (replayed / LOCK_FILE).read_text():
        raise SystemExit(f"the new env's {LOCK_FILE} differs from {replayed.name}'s: not a replay")
    if without_af(pip) != without_af((replayed / PIP_FILE).read_text()):
        raise SystemExit(f"the new env's {PIP_FILE} differs from {replayed.name}'s: not a replay")


def check_extension(base: Path, lock: str, pip: str) -> list[str]:
    """An extended replay must hold every package of ``base`` unchanged, and add packages only.

    Returns the added conda packages (``name version build``). Anything moved or removed stops
    the release: that is a new solve, which only ``--resolve`` may make."""
    old_lines = {line for line in (base / LOCK_FILE).read_text().splitlines() if "://" in line}
    new_lines = {line for line in lock.splitlines() if "://" in line}
    old, new = lock_packages("\n".join(sorted(old_lines))), lock_packages("\n".join(new_lines))
    if moved := [line for line in package_diff(old, new) if not line.startswith("+ ")]:
        raise SystemExit(
            f"the extended env's {LOCK_FILE} moved or removed {base.name}'s packages: "
            + "; ".join(moved)
        )
    if missing := sorted(old_lines - new_lines):  # same name, version and build, other URL
        raise SystemExit(f"the extended env's {LOCK_FILE} lacks {base.name}'s lines: {missing}")
    added = [line.removeprefix("+ ") for line in package_diff(old, new)]
    if not added:
        raise SystemExit(f"an extension of {base.name} that added no conda package")
    kept = set(without_af(pip))
    if gone := [line for line in without_af((base / PIP_FILE).read_text()) if line not in kept]:
        raise SystemExit(f"the extended env's {PIP_FILE} lost or changed {base.name}'s: {gone}")
    return added


def lock_packages(text: str) -> dict[str, tuple[str, str]]:
    """Package name -> (version, build), from the URLs of an explicit lock."""
    packages = {}
    for line in text.splitlines():
        if not line.startswith(("http://", "https://", "file://")):
            continue
        filename = line.split("#", 1)[0].rsplit("/", 1)[1]
        stem = filename.removesuffix(".conda").removesuffix(".tar.bz2")
        name, version, build = stem.rsplit("-", 2)
        packages[name] = (version, build)
    return packages


def package_diff(
    old: Mapping[str, tuple[str, ...]], new: Mapping[str, tuple[str, ...]]
) -> list[str]:
    """``name old -> new`` for changed packages, ``+``/``-`` for added and removed."""
    lines = []
    for name in sorted(old.keys() | new.keys()):
        if name not in new:
            lines.append(f"- {name} {' '.join(old[name])}")
        elif name not in old:
            lines.append(f"+ {name} {' '.join(new[name])}")
        elif old[name] != new[name]:
            lines.append(f"{name} {' '.join(old[name])} -> {' '.join(new[name])}")
    return lines


def package_section(
    choice: LockChoice, previous: tuple[str, str] | None, lock: str, pip: str
) -> str:
    """CONTENTS.txt's packages header: how the env was made and what moved since the newest
    earlier release on this platform, generated from the two locks (never written by hand)."""
    out = [f"# packages: {choice.reason}"]
    if choice.previous is None or previous is None:
        out.append(f"# packages: no earlier release on {choice.platform} to compare with")
        return "".join(f"{line}\n" for line in out)
    conda = package_diff(lock_packages(previous[0]), lock_packages(lock))
    pins = {name: (pin.partition("==")[2],) for name, pin in pip_pins(pip).items()}
    old_pins = {name: (pin.partition("==")[2],) for name, pin in pip_pins(previous[1]).items()}
    pypi = package_diff(old_pins, pins)
    out.append(
        f"# packages vs {choice.previous.name}: conda {len(conda)} changed/added/removed of "
        f"{len(lock_packages(lock))}; pip pins {len(pypi)} changed/added/removed"
    )
    out += [f"#   conda {line}" for line in conda] + [f"#   pip {line}" for line in pypi]
    return "".join(f"{line}\n" for line in out)


def clean_environment(args: argparse.Namespace) -> dict[str, str]:
    """Only what the build needs: no compiler flags leak in from the caller's shell."""
    env = {
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": os.environ["HOME"],
        "MAMBA_ROOT_PREFIX": str(args.mamba_root.resolve()),
        "LANG": "C.UTF-8",
        # Never the user's own site-packages (~/.local/lib/pythonX.Y): a package pip put there
        # was taken as installed while extending the lock, so micromamba left pdfminer.six's
        # dependencies out of laptop release 698dbc20c06d, and every check run without -I
        # passed on them (6 Dec 2026).
        "PYTHONNOUSERSITE": "1",
    }
    for name in ("TMPDIR", "PIP_CACHE_DIR"):
        if name in os.environ:
            env[name] = os.environ[name]
    if args.cxx:
        env["CXX"] = args.cxx
    return env


REQUIREMENTS_PROBE = """
import sys, importlib.metadata as md
try:
    from packaging.requirements import Requirement
    from packaging.version import Version
except ImportError:
    from pip._vendor.packaging.requirements import Requirement
    from pip._vendor.packaging.version import Version
dist, extras = sys.argv[1], [e for e in sys.argv[2].split(",") if e]
sys.path[:0] = sys.argv[3:]
envs = [{"extra": e} for e in extras] or [{"extra": ""}]
bad = []
for text in md.requires(dist) or []:
    req = Requirement(text)
    if req.marker is not None and not any(req.marker.evaluate(env) for env in envs):
        continue
    try:
        version = md.version(req.name)
    except md.PackageNotFoundError:
        bad.append(f"{req.name} (not installed)")
        continue
    if req.specifier and not req.specifier.contains(Version(version), prereleases=True):
        bad.append(f"{req.name} {version} (wants {req.specifier})")
    else:
        print(f"{req.name} {version}")
for line in bad:
    print("MISSING", line)
sys.exit(1 if bad else 0)
"""


def verify_requirements(
    python: str,
    extras: str,
    env: dict[str, str],
    dist: str = "acmacs-f",
    search: Sequence[str] = (),  # extra sys.path entries: the tests' made-up distributions
) -> None:
    """Every requirement af declares (with these extras) is installed at a version it accepts.

    A replay or extension installs af with ``--no-deps``, so a dependency added to
    pyproject.toml alone would otherwise be silently absent from the release (00-v36)."""
    result = subprocess.run(
        [python, "-I", "-c", REQUIREMENTS_PROBE, dist, extras, *search],
        env=env, capture_output=True, text=True,
    )  # fmt: skip
    missing = [line for line in result.stdout.splitlines() if line.startswith("MISSING ")]
    if result.returncode != 0 or missing:
        detail = "; ".join(m.removeprefix("MISSING ") for m in missing) or result.stderr.strip()
        raise SystemExit(
            f"af's declared requirements are not all in the release: {detail}. Add each to "
            "environment.yml too (a replay installs af with --no-deps)."
        )
    print(f"== requirements: {len(result.stdout.splitlines())} present", flush=True)


IMPORTS_PROBE = """
import importlib.util
import af, af.map._core as core
print(af.__file__)
print(core.__file__)
if importlib.util.find_spec("af.map._core_original"):  # absent before the arithmetic contract
    import af.map._core_original as original
    print(original.__file__)
"""


def verify_imports(release: Path) -> None:
    """af and its compiled optimisers must import from inside this release's env."""
    env = {"PATH": "/usr/bin:/bin"}
    lines = capture([python_of(release), "-I", "-c", IMPORTS_PROBE], env).splitlines()
    outside = [line for line in lines if not Path(line).resolve().is_relative_to(release)]
    if len(lines) not in (2, 3) or outside:
        raise SystemExit(f"af does not import from inside {release}: {lines}")


EVERY_MODULE_PROBE = """
import importlib, pkgutil, sys
import af
failed, n = [], 0
for info in pkgutil.walk_packages(af.__path__, "af."):
    if info.name.rsplit(".", 1)[-1] == "__main__":  # runs a command when imported
        continue
    n += 1
    try:
        importlib.import_module(info.name)
    except BaseException as error:  # every failure, not the first
        failed.append(f"{info.name}: {type(error).__name__}: {error}")
print(f"imported {n - len(failed)} of {n} af modules")
for line in failed:
    print("FAILED", line)
sys.exit(1 if failed else 0)
"""


def verify_every_module(release: Path, home: str) -> None:
    """Every af module must import in the release, isolated (-I: no user site, no PYTHONPATH).

    The smoke imports a few entry points; a module nothing in it imports (af.report.compare's
    PDF reading, 6 Dec 2026) could lack a dependency and still pass.

    ``home`` is the build's own HOME (``clean_environment``), given as every run of af has
    one: matplotlib finds its config and cache directories through it when imported, and
    without it falls back to the user's passwd entry, which a compute node may not resolve.
    Without HOME, 16 modules that import matplotlib failed to import on o's i18 ("Could not
    determine home directory", release 02d87eaa40ed, 7 Dec 2026) while every laptop build,
    whose passwd lookup works, passed."""
    env = {"PATH": "/usr/bin:/bin", "HOME": home}
    with tempfile.TemporaryDirectory() as scratch:
        result = subprocess.run(
            [python_of(release), "-I", "-B", "-c", EVERY_MODULE_PROBE],
            env=env, cwd=scratch, capture_output=True, text=True,
        )  # fmt: skip
    print(f"   {result.stdout.splitlines()[0] if result.stdout else '(no output)'}", flush=True)
    if result.returncode != 0:
        output = result.stdout + result.stderr
        raise SystemExit(f"af modules that do not import in {release}:\n{output}")


def conda_dependency_gaps(env: Path) -> list[str]:
    """Each installed conda package's dependencies that are not installed, by name.

    conda-meta/<pkg>.json lists what the package depends on; virtual packages (__osx, __glibc)
    are the machine's, never installed."""
    records = [json.loads(p.read_text()) for p in sorted((env / "conda-meta").glob("*.json"))]
    installed = {r["name"] for r in records}
    gaps = []
    for r in records:
        for spec in r.get("depends", []):
            name = spec.split()[0]
            if not name.startswith("__") and name not in installed:
                gaps.append(f"{r['name']} {r['version']} needs {spec}")
    return gaps


def verify_conda_dependencies(env: Path) -> None:
    """The environment holds every dependency of every conda package in it. An install that
    skipped some (micromamba, extending a lock while pip packages were visible) STOPs here."""
    gaps = conda_dependency_gaps(env)
    if gaps:
        raise SystemExit("conda packages without their dependencies:\n  " + "\n  ".join(gaps))


FONTS_PROBE = """
import importlib.util, json
if importlib.util.find_spec("af.fonts") is None:  # a commit from before the fonts
    print(json.dumps({}))
else:
    import af.fonts
    source = af.fonts.source()
    for name in af.fonts.names():
        af.fonts.path(name)  # each one installed
    found = {"url": source["archive_url"], "sha256": source["archive_sha256"],
             "version": source["version"], "directory": str(af.fonts.directory())}
    if "courier_prime" in source:  # a commit from before it has the archive only
        mono = source["courier_prime"]
        found["courier_prime"] = {k: mono[k] for k in ("url", "sha256", "version")}
    print(json.dumps(found))
"""


@dataclasses.dataclass(frozen=True)
class Fonts:
    """The figure fonts' archive, and the Courier Prime file, as the build recorded them; empty
    before af had them."""

    url: str = ""
    sha256: str = ""
    version: str = ""
    courier_prime_url: str = ""
    courier_prime_sha256: str = ""
    courier_prime_version: str = ""


def verify_fonts(release: Path) -> Fonts:
    """A build with af.fonts must have its fonts, inside this release; where they came from."""
    env = {"PATH": "/usr/bin:/bin"}
    done = subprocess.run(
        [python_of(release), "-I", "-c", FONTS_PROBE], env=env, capture_output=True, text=True
    )
    if done.returncode != 0:
        tail = (done.stderr.strip().splitlines() or ["no output"])[-1]
        raise SystemExit(f"the release's figure fonts are not usable: {tail}")
    found = json.loads(done.stdout)
    if not found:
        print("   this commit predates the figure fonts (no af.fonts)", flush=True)
        return Fonts()
    if not Path(found["directory"]).resolve().is_relative_to(release):
        raise SystemExit(f"the figure fonts are not inside {release}: {found['directory']}")
    mono = found.get("courier_prime", {})
    extra = f", Courier Prime {mono['version']} ({mono['sha256'][:12]})" if mono else ""
    print(
        f"   figure fonts: TeX Gyre {found['version']} ({found['sha256'][:12]}){extra}", flush=True
    )
    return Fonts(
        found["url"],
        found["sha256"],
        found["version"],
        mono.get("url", ""),
        mono.get("sha256", ""),
        mono.get("version", ""),
    )


def verify_linkage(release: Path) -> None:
    """af's compiled extensions must take their libraries from the release.

    A library from outside the release and the operating system (e.g. /opt/homebrew) means
    the release is not self-contained. On Linux also: a library the release itself ships
    (by soname, e.g. libgomp.so.1, libstdc++.so.6) must resolve to the release's copy, not
    the system's, or which copy a process uses depends on import order.
    A scan that finds no extension, or reads no libraries from one, fails: a check that
    examined nothing must not pass.
    """
    extensions = sorted((release / "env" / "lib").glob("python3.*/site-packages/af/**/*.so"))
    if not extensions:
        raise SystemExit(f"no compiled af extension found in {release}: cannot check linkage")
    darwin = platform.system() == "Darwin"
    shipped = {path.name for path in (release / "env" / "lib").iterdir()}
    for extension in extensions:
        libraries = _linked_libraries(extension, darwin)
        if not libraries:
            raise SystemExit(f"read no linked libraries from {extension}: cannot check linkage")
        foreign = foreign_libraries(libraries, release, shipped, darwin=darwin)
        if foreign:
            raise SystemExit(
                f"{extension.name} links libraries from outside the release: {foreign}"
            )


MACOS_SYSTEM = ("/usr/lib/", "/System/", "@rpath/", "@loader_path/")
LINUX_SYSTEM = ("/lib/", "/lib64/", "/usr/lib/", "/usr/lib64/")


def foreign_libraries(
    libraries: list[tuple[str, str]], release: Path, shipped: set[str], *, darwin: bool
) -> list[str]:
    """The resolved paths among ``(name, path)`` pairs that break self-containment.

    macOS: anything outside the release and the OS (conda ships a libc++ too, but a
    system libc++ beside it is normal there: two-level namespaces keep them apart).
    Linux: also anything the release ships by the same soname but resolved elsewhere.
    """
    foreign = []
    for name, path in libraries:
        if path.startswith("@") or Path(path).resolve().is_relative_to(release.resolve()):
            continue
        if darwin:
            if not path.startswith(MACOS_SYSTEM):
                foreign.append(path)
        elif not path.startswith(LINUX_SYSTEM) or name in shipped:
            foreign.append(path)
    return foreign


def _linked_libraries(extension: Path, darwin: bool) -> list[tuple[str, str]]:
    tool = ["otool", "-L"] if darwin else ["ldd"]
    output = capture([*tool, str(extension)], {"PATH": "/usr/bin:/bin"})
    return parse_otool(output) if darwin else parse_ldd(output)


def parse_otool(output: str) -> list[tuple[str, str]]:
    """``otool -L`` lines after the first: the install name is both name and path."""
    paths = [line.split()[0] for line in output.splitlines()[1:] if line.strip()]
    return [(Path(path).name, path) for path in paths]


def parse_ldd(output: str) -> list[tuple[str, str]]:
    """``ldd`` lines ``soname => /resolved/path (0x…)``; unresolved or vdso lines are skipped."""
    pairs = []
    for line in output.splitlines():
        if "=>" not in line:
            continue
        name, _, rest = line.partition("=>")
        path = rest.split()[0] if rest.split() else ""
        if path.startswith("/"):
            pairs.append((name.strip(), path))
    return pairs


OPENMP_PROBE = """
import numpy as np
from af.map.optimise import MapProblem, TitreType, relax
a = np.random.default_rng(0).random((600, 600)); a @ a   # numpy's BLAS starts its threads
rng = np.random.default_rng(1)
truth = rng.uniform(-4, 4, (30, 2)); d = np.linalg.norm(truth[:24, None] - truth[None, 24:], axis=2)
cb = rng.uniform(6, 9, 6); v = np.round(cb[None] - d)
t = np.full(v.shape, TitreType.REGULAR, dtype=np.int8)
p = MapProblem(titre_value=v, titre_type=t, column_bases=cb,
               disconnected=np.zeros(30, dtype=bool), dodgy_is_regular=False)
relax(p, n_starts=8, seed=1, threads=4)                  # and the optimiser starts its own
print("one OpenMP runtime")
"""


def verify_one_openmp(python: str, env: dict[str, str]) -> None:
    """numpy's BLAS threads and the optimiser's threads in one process must not abort.

    Two OpenMP runtimes in one process abort it ("OMP: Error #15", exit 134). Imports
    alone don't show it; only running both thread pools does, so run both.
    """
    with tempfile.TemporaryDirectory() as scratch:
        result = subprocess.run(
            [python, "-I", "-c", OPENMP_PROBE], env=env, cwd=scratch, capture_output=True, text=True
        )
    if result.returncode != 0:
        raise SystemExit(
            f"numpy + optimiser threads in one process failed (exit {result.returncode}); "
            f"two OpenMP runtimes? {result.stderr.strip()[-400:]}"
        )


# System tools environment.yml does not provide, so a release cannot run their tool tests. CI's
# macOS job skips the same list; tests/test_make_release.py holds the two together.
UNPROVIDED_TOOLS = ("pdfinfo", "pdflatex", "pdftoppm", "pdftotext", "qpdf")

NUMERICS_TESTS = "tests/map/test_numerics.py"
NUMERICS_PROBE = (
    "import json, af.map.optimise as o; "
    "print(json.dumps([getattr(o, 'NUMERICS', ''), list(getattr(o, 'NUMERICS_OFFERED', ()))]))"
)


@dataclasses.dataclass(frozen=True)
class Numerics:
    """The arithmetics a build says it offers; nothing at all before the contract."""

    default: str
    offered: tuple[str, ...]


def verify_numerics(python: str, src: Path, env: dict[str, str], scratch: Path) -> Numerics:
    """The arithmetics this build declares, after checking that it keeps them.

    ``scratch`` holds ``tests`` (the commit's) and no ``af``, so the tests import the
    installed af. A build under the contract must offer its default and at least one other
    (the original), and pass every test, with none skipped. A commit from before the
    contract declares nothing and has no tests of it: that is said in the log, and the names
    are empty. A declaration without the tests, or the tests without one, is an error.
    """
    declared = declared_numerics(python, env)
    tests = src / NUMERICS_TESTS
    if not declared.default:
        if tests.is_file() or declared.offered:
            raise SystemExit(
                f"the commit has {NUMERICS_TESTS} or offers {declared.offered}, but the "
                "optimiser built from it declares no default arithmetic "
                "(af.map.optimise.NUMERICS): not releasing it"
            )
        print(
            "   this commit predates the arithmetic contract (no af.map.optimise.NUMERICS): "
            "nothing to check; its maps may differ between machines",
            flush=True,
        )
        return declared
    if declared.default not in declared.offered or len(set(declared.offered)) < 2:
        raise SystemExit(
            f"the build's default arithmetic is {declared.default!r} but it offers "
            f"{declared.offered}: a release must offer its default and the original"
        )
    if not tests.is_file():
        raise SystemExit(
            f"the optimiser declares arithmetic {declared.default!r} but the commit has no "
            f"{NUMERICS_TESTS} to check it with: not releasing it"
        )
    report = scratch / "numerics.xml"
    tests_run = [python, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "xfail_strict=true"]
    run([*tests_run, f"--junitxml={report}", NUMERICS_TESTS], env, cwd=scratch)
    counts = junit_counts(report.read_text())
    not_passed = {key: n for key, n in counts.items() if key != "tests" and n}
    if counts["tests"] == 0 or not_passed:
        raise SystemExit(
            f"arithmetic {declared.default!r} not shown: of {counts['tests']} tests in "
            f"{NUMERICS_TESTS} {not_passed or 'none ran'} (a skipped test is not a passed one)"
        )
    print(
        f"   arithmetic {declared.default} (offered: {', '.join(declared.offered)}): "
        f"{counts['tests']} tests passed, none skipped",
        flush=True,
    )
    return declared


def declared_numerics(python: str, env: dict[str, str]) -> Numerics:
    """``af.map.optimise``'s NUMERICS and NUMERICS_OFFERED in the installed build."""
    default, offered = json.loads(capture([python, "-I", "-c", NUMERICS_PROBE], env))
    return Numerics(str(default), tuple(str(name) for name in offered))


def junit_counts(report: str) -> dict[str, int]:
    """Tests, failures, errors and skipped in a pytest ``--junitxml`` report (xfail is skipped)."""
    suites = list(ET.fromstring(report).iter("testsuite"))
    if not suites:
        raise SystemExit("the test report holds no test suite: cannot tell what ran")
    keys = ("tests", "failures", "errors", "skipped")
    return {key: sum(int(suite.attrib[key]) for suite in suites) for key in keys}


ORIGINAL_TOOL = "tools/check-original-arithmetic.py"
ORIGINAL_SAME = "original arithmetic: the same bits"
ORIGINAL_DIFFERENT = "original arithmetic: DIFFERENT bits"
NOT_COMPARED = "not compared: no earlier release for this platform"


@dataclasses.dataclass(frozen=True)
class Tool:
    """The check-original-arithmetic.py to run, and the commit it comes from."""

    path: Path
    commit: str


@dataclasses.dataclass(frozen=True)
class Original:
    """What RELEASE.toml says of the original arithmetic: compared with which release, the
    answer, and whose tool answered."""

    reference: str
    result: str
    tool_commit: str


def original_tool(
    src: Path, sha: str, numerics: Numerics, repo: Path, tools_rev: str, scratch: Path
) -> Tool:
    """The tool that compares this build's original arithmetic with the release before.

    A commit under the contract brings its own. One from before it has none, and has no
    other arithmetic either: its optimiser is the original, so it is compared all the same,
    by the tool and its table taken from ``tools_rev`` (they are found beside each other, as
    in a checkout). Otherwise a release cut from an old commit, after the contract, would
    have its optimiser held to nothing.
    """
    if numerics.default:
        return Tool(src / ORIGINAL_TOOL, sha)
    tools_sha = git(repo, "rev-parse", "--verify", f"{tools_rev}^{{commit}}")
    archive = subprocess.run(
        ["git", "-C", str(repo), "archive", tools_sha, ORIGINAL_TOOL, NUMERICS_TESTS],
        capture_output=True,
    )
    if archive.returncode != 0:
        raise SystemExit(
            f"--tools-rev {tools_rev} ({tools_sha[:12]}) has no {ORIGINAL_TOOL} and "
            f"{NUMERICS_TESTS} to compare a commit from before the arithmetic contract with: "
            "not releasing it"
        )
    where = scratch / "original-tool"
    where.mkdir()
    subprocess.run(["tar", "-x", "-C", str(where)], input=archive.stdout, check=True)
    print(
        f"   the commit predates the contract, so its optimiser is the original: compared by "
        f"{ORIGINAL_TOOL} from {tools_rev} ({tools_sha[:12]})",
        flush=True,
    )
    return Tool(where / ORIGINAL_TOOL, tools_sha)


def compare_original(
    python: str,
    tool: Tool | None,
    env: dict[str, str],
    scratch: Path,
    previous: Path | None,
    *,
    accept_change: bool,
) -> Original:
    """The release the original arithmetic was compared with, the answer, and whose tool.

    The original repeats only on the machine and compiler that built it, so the one thing
    to hold it to is the newest earlier release here. Different bits stop the release unless
    ``accept_change``; a comparison that could not be made always does, since accepting a
    change is not accepting not knowing.
    """
    if previous is None:
        print(f"   {NOT_COMPARED}", flush=True)
        return Original("", NOT_COMPARED, "")
    if tool is None or not tool.path.is_file():
        raise SystemExit(f"the commit has no {ORIGINAL_TOOL} to compare the original with")
    command = [python, "-I", str(tool.path), "--reference", python_of(previous)]
    done = subprocess.run(command, env=env, cwd=scratch, capture_output=True, text=True)
    print(textwrap.indent(done.stdout + done.stderr, "   "), end="", flush=True)
    outcome = original_outcome(done.returncode, done.stdout)
    if outcome is None:
        raise SystemExit(
            f"could not compare the original arithmetic with release {previous.name} "
            f"(exit {done.returncode}): not releasing it"
        )
    if outcome == "same":
        return Original(previous.name, "same", tool.commit)
    if not accept_change:
        raise SystemExit(
            f"the original arithmetic gives different bits from release {previous.name}: maps "
            "made with it would no longer repeat on this machine. If that is expected (a new "
            "system compiler), build again with --accept-original-change; it is recorded."
        )
    print(f"   DIFFERENT from {previous.name}: accepted (--accept-original-change)", flush=True)
    return Original(previous.name, "different: accepted with --accept-original-change", tool.commit)


def original_outcome(returncode: int, stdout: str) -> str | None:
    """ "same" or "different" when the tool's exit status and its summary line agree; else None.

    Both, not the status alone: a python that dies of an unhandled error also exits 1, and
    that is not a comparison.
    """
    lines = stdout.strip().splitlines()
    summary = lines[-1] if lines else ""
    if returncode == 0 and summary.startswith(ORIGINAL_SAME):
        return "same"
    if returncode == 1 and summary.startswith(ORIGINAL_DIFFERENT):
        return "different"
    return None


def write_release_file(
    args: argparse.Namespace,
    release: Path,
    sha: str,
    started: str,
    env: dict[str, str],
    numerics: Numerics,
    original: Original,
    fonts: Fonts,
    *,
    wheels: Mapping[str, str] | None = None,
) -> None:
    python = python_of(release)
    af_version = capture([python, "-I", "-c", "import af; print(af.__version__)"], env).strip()
    cxx = env.get("CXX", "c++")
    cxx_version = capture([cxx, "--version"], env).splitlines()[0]
    fields = {
        "commit": sha,
        "rev": args.rev,
        "af_version": af_version,
        "python": python,
        "cxx": cxx,
        "cxx_version": cxx_version,
        "numerics_default": numerics.default,
        "numerics_offered": list(numerics.offered),
        "original_reference": original.reference,
        "original_result": original.result,
        "original_tool_commit": original.tool_commit,
        "fonts_archive_url": fonts.url,
        "fonts_archive_sha256": fonts.sha256,
        "fonts_version": fonts.version,
        "fonts_courier_prime_url": fonts.courier_prime_url,
        "fonts_courier_prime_sha256": fonts.courier_prime_sha256,
        "fonts_courier_prime_version": fonts.courier_prime_version,
        "pip_wheels": [f"{digest}  {name}" for name, digest in sorted((wheels or {}).items())],
        "micromamba": capture([str(args.micromamba), "--version"], env).strip(),
        "versions_from": versions_record(args.versions_from),
        "extras": args.extras,
        "host": platform.node(),
        "started": started,
        "finished": now(),
        "stage_seconds": stage_summary(),
    }
    body = "".join(f"{key} = {toml_value(value)}\n" for key, value in fields.items())
    (release / RELEASE_FILE).write_text("# af release: frozen; do not edit\n" + body)


def versions_record(lock: Path | None) -> str:
    """``<sha256>  <path>`` of the ``--versions-from`` lock; empty when none was given."""
    if lock is None:
        return ""
    return f"{hashlib.sha256(lock.read_bytes()).hexdigest()}  {lock.resolve()}"


def toml_value(value: object) -> str:
    """A string, or a list of strings, as TOML (a double quote in one becomes a single one)."""
    if isinstance(value, list):
        return "[" + ", ".join(toml_value(item) for item in value) + "]"
    return '"' + str(value).replace('"', "'") + '"'


def python_of(release: Path) -> str:
    return str(release / "env" / "bin" / "python")


def public_python(release: Path) -> str:
    """The path to give people and configs: <release>/bin/python (through the link)."""
    return str(release / "bin" / "python")


def relink(link: Path, release: Path) -> None:
    """Point ``link`` at ``release`` atomically (a new symlink renamed over the old)."""
    if link.exists() and not link.is_symlink():
        raise SystemExit(f"--link {link} exists and is not a symlink; not replacing it")
    temporary = link.with_name(f".{link.name}.{os.getpid()}")
    temporary.symlink_to(release)
    temporary.replace(link)
    step(f"{link} -> {release}")


def make_read_only(root: Path) -> None:
    for path in [root, *root.rglob("*")]:
        if path.is_symlink():
            continue
        mode = path.stat().st_mode
        path.chmod(mode & 0o555)


def remove_tree(root: Path) -> None:
    for path in [root, *root.rglob("*")]:
        if not path.is_symlink() and path.is_dir():
            path.chmod(path.stat().st_mode | 0o700)
    shutil.rmtree(root)


class locked:
    """Serialise releases in one directory (two builds of one commit would collide)."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __enter__(self) -> None:
        self.handle = self.path.open("w")
        fcntl.flock(self.handle, fcntl.LOCK_EX)

    def __exit__(self, *exc: object) -> None:
        fcntl.flock(self.handle, fcntl.LOCK_UN)
        self.handle.close()


def run(command: list[str], env: dict[str, str], cwd: Path | str | None = None) -> None:
    result = subprocess.run(command, env=env, cwd=cwd)
    if result.returncode != 0:
        raise SystemExit(f"failed ({result.returncode}): {' '.join(command)}")


def capture(command: list[str], env: dict[str, str]) -> str:
    return subprocess.run(command, env=env, check=True, capture_output=True, text=True).stdout


MERGED_PR = re.compile(r"Merge pull request (#\d+) from [^/\s]+/(\S+)")
CHERRY_PICKED = re.compile(r"\(cherry picked from commit ([0-9a-f]{7,40})\)")


def contents(repo: Path, sha: str) -> str:
    """Everything on ``sha``'s first-parent line: the pull requests merged, and any commit made
    on it directly.

    Every change reaches master through a pull request merged with a merge commit, whose
    subject names the PR and branch and whose body is the PR title. A release branch cut from
    an older commit carries cherry-picks instead, made on its first-parent line: those are
    listed in their place, with where each was picked from, or CONTENTS would read as the
    older commit's.
    """
    log = git(repo, "log", "--first-parent", "--format=%h%x1f%ci%x1f%P%x1f%s%x1f%b%x1e", sha)
    lines = []
    for record in filter(None, (part.strip() for part in log.split("\x1e"))):
        short, committed, parents, subject, body = (record.split("\x1f") + [""] * 5)[:5]
        date = committed[:10]  # %ci, not %cs: older gits (o's) lack %cs
        if len(parents.split()) < 2:  # made on this line, not merged into it
            picked = ", ".join(CHERRY_PICKED.findall(body))
            lines.append(
                "\t".join(
                    ("-", subject, short, date, f"cherry picked from {picked}" if picked else "")
                )
            )
            continue
        title = body.strip().splitlines()[0] if body.strip() else ""
        found = MERGED_PR.match(subject)
        if found:
            lines.append("\t".join((found[1], found[2], short, date, title)))
        else:
            lines.append("\t".join(("-", subject, short, date, title)))
    header = (
        f"# pull requests merged into {sha} (newest first): pr, branch, merge, date, title; "
        "commits made on that line directly: -, subject, commit, date, cherry-picked source\n"
    )
    return header + "\n".join(lines) + "\n"


def git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(
            f"git {' '.join(args)} failed in {repo}: {result.stderr.strip()} "
            "(fetch the commit into that clone first)"
        )
    return result.stdout.strip()


# Stages so far, as (key, start), for the timings printed and kept in RELEASE.toml. A release
# build on CSD3 took 7, 12 and then 36 min with the same environment.yml (csd3-v2, 2 Oct
# 2026), apparently all in "creating the environment", but unmeasured. Each stage now logs
# its wall time, so the next slow build says where the time went.
_stages: list[tuple[str, float]] = []


def step(message: str, key: str | None = None) -> None:
    """Log a stage (with UTC time); with ``key``, time it until the next step."""
    if _stages and _stages[-1][0]:
        name, started = _stages[-1]
        print(f"   ({name}: {time.monotonic() - started:.0f} s)", flush=True)
    _stages.append((key or "", time.monotonic()))
    print(f"== {now()} {message}", flush=True)


def stage_summary() -> str:
    """Seconds per timed stage, in order, e.g. "export=2 environment=118 ..."; the stage
    still running is counted up to now."""
    ends = [start for _, start in _stages[1:]] + [time.monotonic()]
    return " ".join(
        f"{key}={end - start:.0f}" for (key, start), end in zip(_stages, ends, strict=True) if key
    )


def now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


if __name__ == "__main__":
    sys.exit(main())
