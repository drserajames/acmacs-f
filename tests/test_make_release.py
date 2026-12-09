"""tools/make-release.py's linkage gate, on real otool/ldd output (Linux can't run here)."""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from types import ModuleType

import pytest

from tests.helpers import REPO_ROOT

RELEASE = Path("/syn/acmacs-f/releases/abc")


@pytest.fixture(scope="module")
def mr() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "make_release", REPO_ROOT / "tools" / "make-release.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["make_release"] = module
    spec.loader.exec_module(module)
    return module


# o's release b6da3f4e06df (28 Sep): _core built with system g++, no RUNPATH.
O_LDD = """\
\tlinux-vdso.so.1 (0x00007ffd1d7f8000)
\tlibgomp.so.1 => /lib/x86_64-linux-gnu/libgomp.so.1 (0x0000748df217d000)
\tlibstdc++.so.6 => /lib/x86_64-linux-gnu/libstdc++.so.6 (0x0000748df1e00000)
\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x0000748df1a00000)
\t/lib64/ld-linux-x86-64.so.2 (0x0000748df21e0000)
"""


def test_parse_ldd(mr: ModuleType) -> None:
    assert mr.parse_ldd(O_LDD) == [
        ("libgomp.so.1", "/lib/x86_64-linux-gnu/libgomp.so.1"),
        ("libstdc++.so.6", "/lib/x86_64-linux-gnu/libstdc++.so.6"),
        ("libc.so.6", "/lib/x86_64-linux-gnu/libc.so.6"),
    ]


def test_linux_system_copy_of_a_shipped_library_is_foreign(mr: ModuleType) -> None:
    """o's case: the env ships libgomp and libstdc++, ldd resolved the system's."""
    shipped = {"libgomp.so.1", "libgomp.so.1.0.0", "libstdc++.so.6", "libpython3.12.so"}
    foreign = mr.foreign_libraries(mr.parse_ldd(O_LDD), RELEASE, shipped, darwin=False)
    assert foreign == ["/lib/x86_64-linux-gnu/libgomp.so.1", "/lib/x86_64-linux-gnu/libstdc++.so.6"]


def test_linux_runpath_build_passes(mr: ModuleType) -> None:
    fixed = O_LDD.replace("/lib/x86_64-linux-gnu/libgomp.so.1", f"{RELEASE}/env/lib/libgomp.so.1")
    fixed = fixed.replace(
        "/lib/x86_64-linux-gnu/libstdc++.so.6", f"{RELEASE}/env/lib/libstdc++.so.6"
    )
    shipped = {"libgomp.so.1", "libstdc++.so.6"}
    assert mr.foreign_libraries(mr.parse_ldd(fixed), RELEASE, shipped, darwin=False) == []


def test_linux_non_system_path_is_foreign(mr: ModuleType) -> None:
    libs = [("libfoo.so.1", "/opt/other/lib/libfoo.so.1")]
    assert mr.foreign_libraries(libs, RELEASE, set(), darwin=False) == [
        "/opt/other/lib/libfoo.so.1"
    ]


def test_macos_rules(mr: ModuleType) -> None:
    otool = (
        "_core.so:\n"
        "\t@rpath/libomp.dylib (compatibility version 5.0.0)\n"
        "\t/usr/lib/libc++.1.dylib (compatibility version 1.0.0)\n"
    )
    shipped = {"libomp.dylib", "libc++.1.dylib"}  # conda ships libc++ too: fine on macOS
    assert mr.foreign_libraries(mr.parse_otool(otool), RELEASE, shipped, darwin=True) == []
    homebrew = otool.replace("@rpath/libomp.dylib", "/opt/homebrew/opt/libomp/lib/libomp.dylib")
    assert mr.foreign_libraries(mr.parse_otool(homebrew), RELEASE, shipped, darwin=True) == [
        "/opt/homebrew/opt/libomp/lib/libomp.dylib"
    ]


def git_in(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return done.stdout.strip()


def repo_with_two_pull_requests(repo: Path) -> None:
    """master: a first commit, then two pull requests merged as GitHub merges them."""
    repo.mkdir(exist_ok=True)
    git_in(repo, "init", "-q")
    git_in(repo, "symbolic-ref", "HEAD", "refs/heads/master")  # not `init -b`: git 2.23 lacks it
    git_in(repo, "commit", "-q", "--allow-empty", "-m", "start")
    for number, branch, title in [(1, "first-thing", "Add a"), (2, "second-thing", "Add b")]:
        git_in(repo, "checkout", "-q", "-b", branch)
        git_in(repo, "commit", "-q", "--allow-empty", "-m", f"work on {branch}")
        git_in(repo, "checkout", "-q", "master")
        message = f"Merge pull request #{number} from someone/{branch}\n\n{title}"
        git_in(repo, "merge", "-q", "--no-ff", branch, "-m", message)


def test_contents_lists_merged_pull_requests_newest_first(mr: ModuleType, tmp_path: Path) -> None:
    """CONTENTS.txt: a consumer greps for a PR number instead of walking git."""
    repo_with_two_pull_requests(tmp_path)
    lines = mr.contents(tmp_path, "HEAD").splitlines()
    assert lines[0].startswith("# pull requests merged into HEAD")
    rows = [line.split("\t") for line in lines[1:]]
    assert [(r[0], r[1], r[4]) for r in rows] == [
        ("#2", "second-thing", "Add b"),
        ("#1", "first-thing", "Add a"),
        ("-", "start", ""),  # the first commit was made on master itself
    ]
    assert all(len(r[3]) == 10 and r[3][4] == "-" for r in rows), "dates as YYYY-MM-DD"


def test_contents_lists_a_release_branchs_cherry_picks_with_their_sources(
    mr: ModuleType, tmp_path: Path
) -> None:
    """A release cut from an older commit plus picks: CONTENTS must not read as the older one."""
    repo_with_two_pull_requests(tmp_path)
    git_in(tmp_path, "checkout", "-q", "-b", "later", "master")
    git_in(tmp_path, "commit", "-q", "--allow-empty", "-m", "fix one thing")
    fix = git_in(tmp_path, "rev-parse", "HEAD")
    git_in(tmp_path, "commit", "-q", "--allow-empty", "-m", "and another")
    git_in(tmp_path, "checkout", "-q", "-b", "release", "master~1")  # #1 only
    git_in(tmp_path, "cherry-pick", "-x", "--allow-empty", fix)
    git_in(tmp_path, "commit", "-q", "--allow-empty", "-m", "a commit of the branch's own")
    rows = [line.split("\t") for line in mr.contents(tmp_path, "HEAD").splitlines()[1:]]
    assert [(r[0], r[1], r[4]) for r in rows] == [
        ("-", "a commit of the branch's own", ""),
        ("-", "fix one thing", f"cherry picked from {fix}"),
        ("#1", "first-thing", "Add a"),
        ("-", "start", ""),
    ]
    picked = git_in(tmp_path, "rev-parse", "--short", "HEAD~1")
    assert rows[1][2] == picked, "the commit in the release, not its source"


def test_stage_times_are_logged_and_summarised(
    mr: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each timed stage reports its wall time, so a slow build says where the time went."""
    clock = iter([0.0, 2.0, 2.0, 120.0, 120.0, 125.0, 125.0, 140.0])
    monkeypatch.setattr(mr.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(mr, "_stages", [])
    mr.step("exporting", "export")  # t=0
    mr.step("creating the environment", "environment")  # export took 2 s
    mr.step("verifying", "verify")  # environment took 118 s
    mr.step("untimed note")  # verify took 5 s; no key: not timed
    assert mr.stage_summary() == "export=2 environment=118 verify=5"
    log = capsys.readouterr().out
    assert "(export: 2 s)" in log and "(environment: 118 s)" in log and "(verify: 5 s)" in log


# Package locks. Explicit-lock lines in micromamba's format; the packages are public conda
# packages, the versions invented.
def lock_text(platform_name: str, packages: dict[str, str]) -> str:
    head = f"# created by micromamba\n# platform: {platform_name}\n@EXPLICIT\n"
    lines = [
        f"https://conda.anaconda.org/conda-forge/{platform_name}/{name}-{vb}.conda#00{i}"
        for i, (name, vb) in enumerate(sorted(packages.items()))
    ]
    return head + "\n".join(lines) + "\n"


FREEZE = "acmacs-f @ file:///r/src\nnumpy @ file:///b/numpy\npytest==9.0.0\nruff==0.16.0\n"


def make_release(
    root: Path,
    name: str,
    *,
    platform_name: str,
    env_yml: str,
    finished: str,
    packages: dict[str, str],
    freeze: str = FREEZE,
) -> Path:
    release = root / name
    (release / "src").mkdir(parents=True)
    (release / "src" / "environment.yml").write_text(env_yml)
    (release / "conda-explicit.txt").write_text(lock_text(platform_name, packages))
    (release / "pip-freeze.txt").write_text(freeze)
    (release / "RELEASE.toml").write_text(f'commit = "{name}"\nfinished = "{finished}"\n')
    return release


PKGS = {"python": "3.12.1-h0_0", "nextclade": "3.23.0-h1_0", "sqlite": "3.53.4-h2_1"}


@pytest.fixture
def releases(tmp_path: Path) -> Path:
    """Three releases: two osx-arm64 with one environment.yml, one linux-64, and a
    half-made one (no RELEASE.toml) that must never be chosen."""
    make_release(
        tmp_path,
        "aaa",
        platform_name="osx-arm64",
        env_yml="e1",
        finished="2026-10-01T10:00:00+00:00",
        packages=PKGS,
    )
    make_release(
        tmp_path,
        "bbb",
        platform_name="osx-arm64",
        env_yml="e1",
        finished="2026-10-02T09:00:00+00:00",
        packages={**PKGS, "nextclade": "3.24.0-h1_0"},
    )
    make_release(
        tmp_path,
        "ccc",
        platform_name="linux-64",
        env_yml="e1",
        finished="2026-10-03T09:00:00+00:00",
        packages=PKGS,
    )
    half = make_release(
        tmp_path,
        "ddd",
        platform_name="osx-arm64",
        env_yml="e1",
        finished="2026-10-04T09:00:00+00:00",
        packages=PKGS,
    )
    (half / "RELEASE.toml").unlink()
    return tmp_path


def test_lock_platform_is_read_from_the_lock(mr: ModuleType) -> None:
    assert mr.lock_platform(lock_text("linux-64", PKGS)) == "linux-64"
    with pytest.raises(SystemExit, match="platform"):
        mr.lock_platform("@EXPLICIT\nhttps://x/osx-arm64/a-1-0.conda\n")


def test_earlier_releases_are_this_platforms_complete_ones_newest_first(
    mr: ModuleType, releases: Path
) -> None:
    assert [r.name for r in mr.earlier_releases(releases, "osx-arm64")] == ["bbb", "aaa"]
    assert [r.name for r in mr.earlier_releases(releases, "linux-64")] == ["ccc"]


def test_same_environment_yml_replays_the_newest_lock_on_this_platform(
    mr: ModuleType, releases: Path
) -> None:
    choice = mr.choose_lock(releases, b"e1", "osx-arm64", resolve=False)
    assert (choice.replay.name, choice.previous.name) == ("bbb", "bbb")
    assert "replayed the lock of bbb (osx-arm64)" in choice.reason


def test_a_lock_is_never_replayed_on_another_platform(mr: ModuleType, releases: Path) -> None:
    """ccc (linux-64) is the newest release with this environment.yml; osx must not take it,
    and the first build on a new platform solves afresh and says so."""
    assert mr.choose_lock(releases, b"e1", "osx-arm64", resolve=False).replay.name == "bbb"
    first = mr.choose_lock(releases, b"e1", "linux-aarch64", resolve=False)
    assert (first.replay, first.previous) == (None, None)
    assert "first release on linux-aarch64" in first.reason


def test_changed_environment_yml_stops_unless_resolve_solves_afresh(
    mr: ModuleType, releases: Path
) -> None:
    """A change that is not an addition would move packages: only --resolve may do that."""
    with pytest.raises(SystemExit, match="since bbb other than by adding.*--resolve"):
        mr.choose_lock(releases, b"e2", "osx-arm64", resolve=False)
    forced = mr.choose_lock(releases, b"e2", "osx-arm64", resolve=True)
    assert forced.replay is None and forced.previous.name == "bbb" and "--resolve" in forced.reason
    forced = mr.choose_lock(releases, b"e1", "osx-arm64", resolve=True)
    assert forced.replay is None and forced.previous.name == "bbb" and "--resolve" in forced.reason


# environment.yml in the shape the repo's has: channels, then dependencies with comments.
ENV_YML = """# a comment
name: af-test
channels:
  - conda-forge
  - bioconda
  - nodefaults
dependencies:
  - python >=3.11
  - numpy >=2      # arrays
  # a comment line inside the list
  - nextclade >=3.23
"""
ADDED = ENV_YML + "  - pdfminer.six >=20251107  # report compare\n"


@pytest.mark.parametrize(
    ("new", "added"),
    [
        (ADDED, ["pdfminer.six >=20251107"]),
        (ENV_YML.replace("# arrays", "# arrays, reworded").replace("  - numpy", "  -   numpy"), []),
        (ENV_YML.replace("numpy >=2", "numpy >=2.1"), None),  # a changed bound
        (ENV_YML.replace("  - nextclade >=3.23\n", ""), None),  # a removal
        (ADDED.replace("  - bioconda\n", ""), None),  # a channel gone
        (ADDED.replace("name: af-test", "name: other"), None),
        (ADDED + "  - pip:\n    - somepkg\n", None),  # nested: not understood
    ],
)
def test_only_pure_additions_to_environment_yml_are_extensions(
    mr: ModuleType, new: str, added: list[str] | None
) -> None:
    assert mr.added_dependencies(ENV_YML, new)[0] == added


def test_this_commits_environment_yml_is_one_the_reader_understands(mr: ModuleType) -> None:
    real = (REPO_ROOT / "environment.yml").read_text()
    deps = mr.yaml_list(real, "dependencies")
    assert deps and "python >=3.11" in deps
    assert mr.added_dependencies(real, real + "  - extra-pkg >=1\n") == (["extra-pkg >=1"], "")
    assert "nodefaults" in (mr.yaml_list(real, "channels") or [])


@pytest.fixture
def yml_releases(tmp_path: Path) -> Path:
    for name, finished in (
        ("aaa", "2026-10-01T10:00:00+00:00"),
        ("bbb", "2026-10-02T09:00:00+00:00"),
    ):
        make_release(
            tmp_path,
            name,
            platform_name="linux-64",
            env_yml=ENV_YML,
            finished=finished,
            packages=PKGS,
        )
    return tmp_path


def test_an_added_dependency_extends_the_newest_lock(mr: ModuleType, yml_releases: Path) -> None:
    choice = mr.choose_lock(yml_releases, ADDED.encode(), "linux-64", resolve=False)
    assert (choice.replay.name, choice.previous.name) == ("bbb", "bbb")
    assert choice.extend == ("pdfminer.six >=20251107",)
    assert choice.channels == ("conda-forge", "bioconda")  # nodefaults is not a channel
    assert "extended the lock of bbb (linux-64): environment.yml adds pdfminer.six" in choice.reason
    command = mr.extend_command(Path("/mm"), Path("/r/env"), choice)
    assert command[:7] == [
        "/mm",
        "install",
        "--yes",
        "--quiet",
        "--prefix",
        "/r/env",
        "--freeze-installed",
    ]
    assert command[7:] == [
        "--override-channels", "-c", "conda-forge", "-c", "bioconda", "pdfminer.six >=20251107",
    ]  # fmt: skip
    layout = ENV_YML.replace("# arrays", "# arrays!")
    same = mr.choose_lock(yml_releases, layout.encode(), "linux-64", resolve=False)
    assert (same.replay.name, same.extend) == ("bbb", ())
    assert "comments or layout only" in same.reason


def test_an_extension_keeps_every_locked_package_and_adds_only(
    mr: ModuleType, yml_releases: Path
) -> None:
    bbb = yml_releases / "bbb"
    added = {**PKGS, "pdfminer.six": "20260107-pyhd8ed1ab_0", "cffi": "2.1.1-py312h0_0"}
    lock = lock_text("linux-64", added)
    # numbered md5s shift with the sorted order: give the kept packages their old lines back
    lock = "".join(
        line + "\n"
        for line in sorted(
            {*lock_text("linux-64", PKGS).splitlines()}
            | {line for line in lock.splitlines() if "pdfminer" in line or "cffi" in line}
        )
    )
    pip = FREEZE + "pdfminer.six==20260107\n"
    assert mr.check_extension(bbb, lock, pip) == [
        "cffi 2.1.1 py312h0_0", "pdfminer.six 20260107 pyhd8ed1ab_0",
    ]  # fmt: skip
    with pytest.raises(SystemExit, match="moved or removed bbb's packages: nextclade 3.23.0"):
        mr.check_extension(bbb, lock.replace("nextclade-3.23.0", "nextclade-3.24.0"), pip)
    with pytest.raises(SystemExit, match="moved or removed.*- sqlite"):
        mr.check_extension(
            bbb, "".join(line + "\n" for line in lock.splitlines() if "sqlite" not in line), pip
        )
    with pytest.raises(SystemExit, match="added no conda package"):
        mr.check_extension(bbb, lock_text("linux-64", PKGS), FREEZE)
    with pytest.raises(SystemExit, match="pip-freeze.txt lost or changed"):
        mr.check_extension(bbb, lock, pip.replace("ruff==0.16.0", "ruff==0.16.1"))


def fake_distribution(root: Path, name: str, version: str, requires: list[str]) -> Path:
    info = root / f"{name.replace('-', '_')}-{version}.dist-info"
    info.mkdir(parents=True)
    lines = ["Metadata-Version: 2.1", f"Name: {name}", f"Version: {version}"]
    lines += [f"Requires-Dist: {req}" for req in requires]
    (info / "METADATA").write_text("\n".join(lines) + "\n")
    return root


def test_a_requirement_absent_from_the_env_stops_the_release(
    mr: ModuleType, tmp_path: Path
) -> None:
    """00-v36: a dependency in pyproject.toml alone is not installed by a replay (--no-deps)."""
    root = fake_distribution(tmp_path, "made-up-af", "1.0", [
        "pytest>=1",  # installed in the test env
        "made-up-absent>=1",
        "made-up-dev-only>=1; extra == 'dev'",
        "made-up-geo-only>=1; extra == 'geo'",
    ])  # fmt: skip
    fake_distribution(root, "made-up-geo-only", "0.5", [])
    env = dict(os.environ)
    with pytest.raises(SystemExit, match=r"made-up-absent \(not installed\)") as stop:
        mr.verify_requirements(sys.executable, "", env, dist="made-up-af", search=[str(root)])
    assert "made-up-dev-only" not in str(stop.value)  # not asked for: dev not installed
    with pytest.raises(SystemExit, match=r"made-up-geo-only 0.5 \(wants >=1\)") as stop:
        mr.verify_requirements(sys.executable, "geo", env, dist="made-up-af", search=[str(root)])
    assert "made-up-dev-only" not in str(stop.value)


def test_the_installed_afs_own_requirements_pass(mr: ModuleType) -> None:
    """The check run on this test env's af: every core requirement is there."""
    mr.verify_requirements(sys.executable, "", dict(os.environ))


def test_package_section_is_generated_from_the_two_locks(mr: ModuleType) -> None:
    old = lock_text("osx-arm64", PKGS)
    new = lock_text(
        "osx-arm64",
        {**PKGS, "nextclade": "3.24.0-h1_0", "sqlite": "3.53.4-h2_102", "zlib": "1.3-h3_0"},
    )
    choice = mr.LockChoice(
        None, Path("/r/bbb"), "osx-arm64", "solved afresh (osx-arm64): --resolve"
    )
    section = mr.package_section(
        choice, (old, FREEZE), new, FREEZE.replace("ruff==0.16.0", "ruff==0.16.1")
    )
    assert section.splitlines() == [
        "# packages: solved afresh (osx-arm64): --resolve",
        "# packages vs bbb: conda 3 changed/added/removed of 4; pip pins 1 changed/added/removed",
        "#   conda nextclade 3.23.0 h1_0 -> 3.24.0 h1_0",
        "#   conda sqlite 3.53.4 h2_1 -> 3.53.4 h2_102",
        "#   conda + zlib 1.3 h3_0",
        "#   pip ruff 0.16.0 -> 0.16.1",
    ]
    first = mr.LockChoice(
        None, None, "linux-64", "solved afresh: the first release on linux-64 in /r"
    )
    assert "no earlier release on linux-64" in mr.package_section(first, None, new, FREEZE)


def test_contents_pr_lines_still_grep_cleanly_under_the_package_header(mr: ModuleType) -> None:
    """Consumers grep '^#182' in CONTENTS.txt: package lines start '# ', never '#<digit>'."""
    choice = mr.LockChoice(None, Path("/r/bbb"), "osx-arm64", "x")
    new = lock_text("osx-arm64", {**PKGS, "python": "3.12.2-h0_0"})
    section = mr.package_section(choice, (lock_text("osx-arm64", PKGS), FREEZE), new, FREEZE)
    assert all(line.startswith("# ") for line in section.splitlines())


def test_pip_pins_skip_url_lines_and_names_normalise(mr: ModuleType) -> None:
    pins = mr.pip_pins("acmacs-f @ file:///s\nPygments==2.21.0\nast_serialize==0.12.1\n")
    assert pins == {"pygments": "Pygments==2.21.0", "ast-serialize": "ast_serialize==0.12.1"}


def test_replay_check_ignores_where_af_came_from_but_nothing_else(
    mr: ModuleType, releases: Path
) -> None:
    bbb = releases / "bbb"
    lock = (bbb / "conda-explicit.txt").read_text()
    editable = "# Editable install with no version control (acmacs-f==0.1)\n-e /w/acmacs-f-x\n"
    mr.check_replay(bbb, lock, editable + FREEZE.replace("acmacs-f @ file:///r/src\n", ""))
    with pytest.raises(SystemExit, match="conda-explicit.txt differs"):
        mr.check_replay(bbb, lock.replace("3.24.0", "3.25.0"), FREEZE)
    with pytest.raises(SystemExit, match="pip-freeze.txt differs"):
        mr.check_replay(bbb, lock, FREEZE.replace("ruff==0.16.0", "ruff==0.16.1"))


def test_dev_env_refuses_a_lock_for_another_platform(mr: ModuleType, releases: Path) -> None:
    """Checked before anything is created, so no micromamba is needed to see the refusal."""
    import subprocess

    other = "ccc" if mr.conda_platform() != "linux-64" else "bbb"
    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "dev-env.py"),
            "--release",
            str(releases / other),
            "--prefix",
            str(releases / "env"),
            "--worktree",
            str(REPO_ROOT),
            "--micromamba",
            "/nonexistent/micromamba",
            "--mamba-root",
            str(releases / "m"),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and "this machine is" in result.stderr
    assert not (releases / "env").exists()


# The optimiser's arithmetic. A release's compiler is outside its package locks, so the build
# itself is tested; the stand-in test files and tools here are run for real, by a real python.
PASSING = "def test_a():\n    assert True\n\n\ndef test_b():\n    assert True\n"
SKIPPING = PASSING + "\n\nimport pytest\n\n\ndef test_c():\n    pytest.skip('not here')\n"
EXPECTED_TO_FAIL = (
    PASSING + "\n\nimport pytest\n\n\n@pytest.mark.xfail\ndef test_c():\n    assert False\n"
)
FAILING = PASSING + "\n\ndef test_c():\n    assert False\n"
BOTH = ("invented-fp-9", "original")


def commit_with(
    tmp_path: Path, numerics_tests: str | None, original_tool: str | None = None
) -> tuple[Path, Path]:
    """A commit's files (``src``) and the build's scratch directory, arranged as build() does."""
    src, scratch = tmp_path / "src", tmp_path / "scratch"
    (src / "tests" / "map").mkdir(parents=True)
    (src / "tools").mkdir()
    scratch.mkdir()
    if numerics_tests is not None:
        (src / "tests" / "map" / "test_numerics.py").write_text(numerics_tests)
    if original_tool is not None:
        (src / "tools" / "check-original-arithmetic.py").write_text(original_tool)
    (scratch / "tests").symlink_to(src / "tests")
    return src, scratch


def declaring(
    mr: ModuleType, monkeypatch: pytest.MonkeyPatch, default: str, offered: tuple[str, ...]
) -> None:
    declared = mr.Numerics(default, offered)
    monkeypatch.setattr(mr, "declared_numerics", lambda python, env: declared)


def test_a_build_that_keeps_its_arithmetic_is_released_under_its_names(
    mr: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    declaring(mr, monkeypatch, "invented-fp-9", BOTH)
    src, scratch = commit_with(tmp_path, PASSING)
    found = mr.verify_numerics(sys.executable, src, dict(os.environ), scratch)
    assert (found.default, found.offered) == ("invented-fp-9", BOTH)
    log = capfd.readouterr().out
    assert "invented-fp-9 (offered: invented-fp-9, original): 2 tests passed, none skipped" in log


@pytest.mark.parametrize(
    ("tests", "message"),
    [
        (SKIPPING, "'skipped': 1"),  # pytest itself exits 0 on a skip: only the count shows it
        (EXPECTED_TO_FAIL, "'skipped': 1"),  # an expected failure is a check that did not pass
        (FAILING, r"failed \(1\)"),
        ("", r"failed \(5\)"),  # a file with no test in it: nothing ran
    ],
)
def test_a_skipped_failed_or_absent_arithmetic_test_stops_the_release(
    mr: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tests: str, message: str
) -> None:
    declaring(mr, monkeypatch, "invented-fp-9", BOTH)
    src, scratch = commit_with(tmp_path, tests)
    with pytest.raises(SystemExit, match=message):
        mr.verify_numerics(sys.executable, src, dict(os.environ), scratch)


@pytest.mark.parametrize(
    "offered", [(), ("invented-fp-9",), ("original",), ("invented-fp-9", "invented-fp-9")]
)
def test_a_build_under_the_contract_must_offer_its_default_and_another(
    mr: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offered: tuple[str, ...]
) -> None:
    declaring(mr, monkeypatch, "invented-fp-9", offered)
    src, scratch = commit_with(tmp_path, PASSING)
    with pytest.raises(SystemExit, match="must offer its default and the original"):
        mr.verify_numerics(sys.executable, src, dict(os.environ), scratch)


def test_a_commit_from_before_the_contract_is_released_with_no_name_and_says_so(
    mr: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    declaring(mr, monkeypatch, "", ())
    src, scratch = commit_with(tmp_path, None)
    found = mr.verify_numerics(sys.executable, src, dict(os.environ), scratch)
    assert (found.default, found.offered) == ("", ())
    assert "predates the arithmetic contract" in capsys.readouterr().out


def test_a_declared_arithmetic_and_its_tests_come_together_or_not_at_all(
    mr: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    declaring(mr, monkeypatch, "invented-fp-9", BOTH)
    src, scratch = commit_with(tmp_path / "declared", None)
    with pytest.raises(SystemExit, match="has no tests/map/test_numerics.py to check it with"):
        mr.verify_numerics(sys.executable, src, dict(os.environ), scratch)
    for offered in ((), BOTH):  # no default, with the tests or with names offered
        declaring(mr, monkeypatch, "", offered)
        src, scratch = commit_with(tmp_path / f"undeclared-{len(offered)}", PASSING)
        with pytest.raises(SystemExit, match="declares no default arithmetic"):
            mr.verify_numerics(sys.executable, src, dict(os.environ), scratch)


def test_a_report_with_no_suite_in_it_is_not_read_as_nothing_wrong(mr: ModuleType) -> None:
    with pytest.raises(SystemExit, match="no test suite"):
        mr.junit_counts("<testsuites></testsuites>")


def test_this_commits_own_arithmetic_tests_pass_the_gate_as_a_release_build_runs_them(
    mr: ModuleType, tmp_path: Path
) -> None:
    """The real file, the real conftest and pyproject, and the af this test run imports."""
    from af.map import optimise

    (tmp_path / "tests").symlink_to(REPO_ROOT / "tests")
    shutil.copy2(REPO_ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    found = mr.verify_numerics(sys.executable, REPO_ROOT, dict(os.environ), tmp_path)
    assert (found.default, found.offered) == (optimise.NUMERICS, optimise.NUMERICS_OFFERED)
    assert found.default and len(found.offered) == 2


# The original arithmetic against the release before. Stand-ins for the commit's tool: what
# it prints last, and its exit status.
def tool_saying(summary: str, status: int) -> str:
    return f"import sys\nprint('one problem: details')\nprint({summary!r})\nsys.exit({status})\n"


SAME = tool_saying("original arithmetic: the same bits on 1 problem(s) (here against there)", 0)
DIFFERENT = tool_saying("original arithmetic: DIFFERENT bits on one problem (here, there)", 1)
BEFORE = Path("/releases/0123456789ab")  # the release before; the stand-ins never run its python


def compare(
    mr: ModuleType,
    tmp_path: Path,
    tool: str | None,
    *,
    previous: Path | None = BEFORE,
    accept_change: bool = False,
) -> tuple[str, str]:
    src, scratch = commit_with(tmp_path, None, tool)
    found = mr.Tool(src / mr.ORIGINAL_TOOL, "c" * 40)
    answer = mr.compare_original(
        sys.executable, found, dict(os.environ), scratch, previous, accept_change=accept_change
    )
    assert answer.tool_commit == ("c" * 40 if previous else "")
    return answer.reference, answer.result


def test_the_same_original_bits_as_the_release_before_are_recorded_with_its_name(
    mr: ModuleType, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    assert compare(mr, tmp_path, SAME) == ("0123456789ab", "same")
    assert "   original arithmetic: the same bits" in capfd.readouterr().out  # shown in the log


def test_different_original_bits_stop_the_release_unless_accepted_and_then_it_is_recorded(
    mr: ModuleType, tmp_path: Path
) -> None:
    with pytest.raises(SystemExit, match="--accept-original-change"):
        compare(mr, tmp_path / "refused", DIFFERENT)
    reference, result = compare(mr, tmp_path / "accepted", DIFFERENT, accept_change=True)
    assert reference == "0123456789ab" and result.startswith("different: accepted")


@pytest.mark.parametrize(
    "tool",
    [
        tool_saying("original arithmetic: COULD NOT COMPARE: the reference would not run", 2),
        "raise RuntimeError('died before comparing')\n",  # python exits 1 here too
        tool_saying("original arithmetic: the same bits on 1 problem(s)", 1),  # they disagree
        tool_saying("original arithmetic: DIFFERENT bits on one problem", 0),
        "",  # says nothing, exits 0
    ],
)
def test_a_comparison_that_was_not_made_stops_the_release_even_when_a_change_is_accepted(
    mr: ModuleType, tmp_path: Path, tool: str
) -> None:
    with pytest.raises(SystemExit, match="could not compare the original arithmetic"):
        compare(mr, tmp_path, tool, accept_change=True)


def test_the_first_release_on_a_platform_says_the_original_was_not_compared(
    mr: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reference, result = compare(mr, tmp_path, SAME, previous=None)
    assert reference == "" and result == mr.NOT_COMPARED
    assert "not compared: no earlier release" in capsys.readouterr().out


def test_a_commit_without_the_tool_cannot_have_its_original_compared(
    mr: ModuleType, tmp_path: Path
) -> None:
    with pytest.raises(SystemExit, match=r"no tools/check-original-arithmetic\.py"):
        compare(mr, tmp_path, None)


def test_this_commits_own_tool_answers_the_gate_in_the_words_it_reads(
    mr: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real tool, with this python as the release before: the original against itself.

    The gate reads the tool's summary line as well as its exit status, so a reworded summary
    must fail here, in CI, not in the next release build.
    """
    monkeypatch.setattr(mr, "python_of", lambda release: sys.executable)
    tool = mr.Tool(REPO_ROOT / mr.ORIGINAL_TOOL, "c" * 40)
    result = mr.compare_original(
        sys.executable, tool, dict(os.environ), tmp_path, BEFORE, accept_change=False
    )
    assert result == mr.Original("0123456789ab", "same", "c" * 40)


def tools_repo(repo: Path, files: dict[str, str]) -> str:
    """A clone whose one commit holds ``files``; its sha."""
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    git_in(repo, "init", "-q")
    git_in(repo, "add", ".")
    git_in(repo, "commit", "-q", "-m", "tools")
    return git_in(repo, "rev-parse", "HEAD")


def test_a_commit_under_the_contract_is_compared_by_its_own_tool(
    mr: ModuleType, tmp_path: Path
) -> None:
    src = tmp_path / "src"
    tool = mr.original_tool(src, "a" * 40, mr.Numerics("invented-fp-9", BOTH), tmp_path, "x", src)
    assert tool == mr.Tool(src / mr.ORIGINAL_TOOL, "a" * 40)  # no git asked: "x" is no rev


def test_a_commit_from_before_the_contract_is_compared_by_the_tools_revs_tool_and_table(
    mr: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Both files, beside each other as in a checkout: the tool finds its table by its own path."""
    repo, scratch = tmp_path / "clone", tmp_path / "scratch"
    repo.mkdir()
    scratch.mkdir()
    tools_sha = tools_repo(repo, {mr.ORIGINAL_TOOL: SAME, mr.NUMERICS_TESTS: "TABLE = 1\n"})
    tool = mr.original_tool(tmp_path / "src", "a" * 40, mr.Numerics("", ()), repo, "HEAD", scratch)
    assert tool.commit == tools_sha
    assert tool.path.read_text() == SAME
    assert (tool.path.parents[1] / mr.NUMERICS_TESTS).read_text() == "TABLE = 1\n"
    assert f"compared by {mr.ORIGINAL_TOOL} from HEAD ({tools_sha[:12]})" in capsys.readouterr().out
    answer = mr.compare_original(
        sys.executable, tool, dict(os.environ), scratch, BEFORE, accept_change=False
    )
    assert answer == mr.Original("0123456789ab", "same", tools_sha)


def test_a_tools_rev_without_the_tool_and_table_stops_the_release(
    mr: ModuleType, tmp_path: Path
) -> None:
    for name, files in [
        ("neither", {"README": "x\n"}),
        ("no-table", {"tools/check-original-arithmetic.py": SAME}),
    ]:
        repo = tmp_path / name
        repo.mkdir()
        tools_repo(repo, files)
        scratch = tmp_path / f"scratch-{name}"
        scratch.mkdir()
        with pytest.raises(SystemExit, match=r"--tools-rev HEAD .* has no tools/check-original"):
            mr.original_tool(tmp_path / "src", "a" * 40, mr.Numerics("", ()), repo, "HEAD", scratch)


def test_the_real_tool_and_table_answer_the_gate_when_taken_from_a_tools_rev(
    mr: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This commit's tool and table, archived from a clone as a release build takes them."""
    repo, scratch = tmp_path / "clone", tmp_path / "scratch"
    repo.mkdir()
    scratch.mkdir()
    files = {name: (REPO_ROOT / name).read_text() for name in (mr.ORIGINAL_TOOL, mr.NUMERICS_TESTS)}
    tools_sha = tools_repo(repo, files)
    tool = mr.original_tool(tmp_path / "src", "a" * 40, mr.Numerics("", ()), repo, "HEAD", scratch)
    monkeypatch.setattr(mr, "python_of", lambda release: sys.executable)
    answer = mr.compare_original(
        sys.executable, tool, dict(os.environ), scratch, BEFORE, accept_change=False
    )
    assert answer == mr.Original("0123456789ab", "same", tools_sha)


def test_the_release_file_names_the_arithmetics_and_the_comparison(
    mr: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mr, "capture", lambda command, env: "something 1.0\n")
    monkeypatch.setattr(mr, "_stages", [("record", mr.time.monotonic())])  # as within a build
    args = argparse.Namespace(
        rev="a-branch", micromamba=Path("micromamba"), extras="dev", versions_from=None
    )
    cases = [
        (mr.Numerics("invented-fp-9", BOTH), mr.Original("0123456789ab", "same", "0" * 40)),
        # a commit from before the contract, compared by a later commit's tool
        (mr.Numerics("", ()), mr.Original("0123456789ab", "same", "f" * 40)),
        (mr.Numerics("", ()), mr.Original("", mr.NOT_COMPARED, "")),
    ]
    fonts = mr.Fonts(
        "https://example.org/fonts-9.zip", "e" * 64, "9.1", "https://x/m.ttf", "d" * 64, "3.0"
    )
    for numerics, original in cases:
        mr.write_release_file(
            args, tmp_path, "0" * 40, "then", {"CXX": "c++"}, numerics, original, fonts
        )
        written = tomllib.loads((tmp_path / "RELEASE.toml").read_text())
        assert (
            written["fonts_archive_url"],
            written["fonts_archive_sha256"],
            written["fonts_version"],
        ) == ("https://example.org/fonts-9.zip", "e" * 64, "9.1")
        assert (
            written["fonts_courier_prime_url"],
            written["fonts_courier_prime_sha256"],
            written["fonts_courier_prime_version"],
        ) == ("https://x/m.ttf", "d" * 64, "3.0")
        assert written["numerics_default"] == numerics.default
        assert written["numerics_offered"] == list(numerics.offered)
        assert (
            written["original_reference"],
            written["original_result"],
            written["original_tool_commit"],
        ) == (original.reference, original.result, original.tool_commit)
        assert written["commit"] == "0" * 40 and mr.finished_at(
            tmp_path
        )  # the old lines still read


def test_the_imports_check_wants_every_core_the_install_has_inside_the_release(
    mr: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = tmp_path / "0123456789ab"
    inside = [str(release / "env" / name) for name in ("af/x.py", "af/map/a.so", "af/map/b.so")]
    for lines in (inside[:2], inside):  # before the contract: one core; after: two
        monkeypatch.setattr(mr, "capture", lambda command, env, lines=lines: "\n".join(lines))
        mr.verify_imports(release)
    for lines in (inside[:1], [*inside[:2], "/elsewhere/af/map/b.so"]):
        monkeypatch.setattr(mr, "capture", lambda command, env, lines=lines: "\n".join(lines))
        with pytest.raises(SystemExit, match="does not import from inside"):
            mr.verify_imports(release)


# The figure fonts: fetched by the build, outside the package locks, so checked in the release.
def probe_answering(
    mr: ModuleType, monkeypatch: pytest.MonkeyPatch, stdout: str, returncode: int = 0
) -> None:
    done = subprocess.CompletedProcess([], returncode, stdout=stdout, stderr="Boom: no fonts\n")
    monkeypatch.setattr(mr.subprocess, "run", lambda *args, **kwargs: done)


def test_a_release_records_the_fonts_installed_inside_it(
    mr: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    inside = {"url": "u", "sha256": "e" * 64, "version": "9.1", "directory": str(RELEASE / "f")}
    probe_answering(mr, monkeypatch, json.dumps(inside))  # a commit with the archive only
    assert mr.verify_fonts(RELEASE) == mr.Fonts("u", "e" * 64, "9.1")
    mono = {"url": "m", "sha256": "d" * 64, "version": "3.0"}
    probe_answering(mr, monkeypatch, json.dumps({**inside, "courier_prime": mono}))
    assert mr.verify_fonts(RELEASE) == mr.Fonts("u", "e" * 64, "9.1", "m", "d" * 64, "3.0")


def test_a_commit_from_before_the_fonts_records_none(
    mr: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    probe_answering(mr, monkeypatch, "{}")
    assert mr.verify_fonts(RELEASE) == mr.Fonts()
    assert "predates the figure fonts" in capsys.readouterr().out


def test_fonts_missing_or_outside_the_release_stop_it(
    mr: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe_answering(mr, monkeypatch, "", returncode=1)
    with pytest.raises(SystemExit, match="figure fonts are not usable: Boom: no fonts"):
        mr.verify_fonts(RELEASE)
    outside = {"url": "u", "sha256": "e" * 64, "version": "9.1", "directory": "/elsewhere/f"}
    probe_answering(mr, monkeypatch, json.dumps(outside))
    with pytest.raises(SystemExit, match="not inside"):
        mr.verify_fonts(RELEASE)


def test_the_fonts_probe_reads_this_environments_af(mr: ModuleType) -> None:
    """The probe itself, run by this python as a release build runs it (-I): the fonts its af
    was built with. -I drops PYTHONPATH, so under check-committed the probe's af is the
    environment's own install, not the export: hence the archive, not the directory."""
    import af.fonts

    done = subprocess.run(
        [sys.executable, "-I", "-c", mr.FONTS_PROBE], capture_output=True, text=True, check=True
    )
    found = json.loads(done.stdout)
    assert (found["sha256"], found["version"]) == (
        af.fonts.source()["archive_sha256"],
        af.fonts.source()["version"],
    )
    mono = af.fonts.source()["courier_prime"]
    assert found["courier_prime"] == {k: mono[k] for k in ("url", "sha256", "version")}
    assert (Path(found["directory"]) / af.fonts.SOURCE_FILE).is_file()


def test_release_skips_the_tools_ci_skips_on_macos(mr: ModuleType) -> None:
    """A release env, like CI's macOS job, has no system TeX or poppler. If the lists drift, a
    release either fails on a tool it never had (2b2f439, pdftoppm) or skips one it could test."""
    ci = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text()
    lines = [line for line in ci.splitlines() if "RUNNER_OS" in line and "--skip-tool" in line]
    assert len(lines) == 1, lines
    assert sorted(re.findall(r"--skip-tool (\S+?)\"?(?=\s|;|$)", lines[0])) == sorted(
        mr.UNPROVIDED_TOOLS
    )


def wheel_dir(tmp_path: Path, wheels: dict[str, bytes], sums: str | None = None) -> Path:
    """A ``--wheels`` directory of invented wheels, with a SHA256SUMS that matches unless given."""
    directory = tmp_path / "wheels"
    directory.mkdir()
    for name, content in wheels.items():
        (directory / name).write_bytes(content)
    if sums is None:
        sums = "".join(
            f"{hashlib.sha256(content).hexdigest()}  {name}\n" for name, content in wheels.items()
        )
    (directory / "SHA256SUMS").write_text(sums)
    return directory


WHEELS = {"pytest-9.0.0-py3-none-any.whl": b"one", "ruff-0.16.0-py3-none-any.whl": b"two"}


def test_checked_wheels_are_recorded_in_the_release_file(
    mr: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wheels = mr.check_wheels(wheel_dir(tmp_path, WHEELS))
    assert wheels == {name: hashlib.sha256(data).hexdigest() for name, data in WHEELS.items()}
    monkeypatch.setattr(mr, "capture", lambda command, env: "something 1.0\n")
    monkeypatch.setattr(mr, "_stages", [("record", mr.time.monotonic())])
    args = argparse.Namespace(
        rev="a-branch", micromamba=Path("micromamba"), extras="dev", versions_from=None
    )
    numerics, original = mr.Numerics("", ()), mr.Original("", mr.NOT_COMPARED, "")
    fonts = mr.Fonts("", "", "", "", "", "")
    for given, expected in (
        (wheels, [f"{wheels[name]}  {name}" for name in sorted(WHEELS)]),
        (None, []),  # from the index: nothing to list
    ):
        mr.write_release_file(
            args, tmp_path, "0" * 40, "then", {}, numerics, original, fonts, wheels=given
        )
        written = tomllib.loads((tmp_path / "RELEASE.toml").read_text())
        assert written["pip_wheels"] == expected


@pytest.mark.parametrize(
    ("wheels", "sums", "says"),
    [
        (WHEELS, f"{'0' * 64}  pytest-9.0.0-py3-none-any.whl\n", "not in SHA256SUMS: ruff"),
        (
            WHEELS,
            "".join(f"{'0' * 64}  {name}\n" for name in WHEELS),
            "has sha256",
        ),
        (
            {"pytest-9.0.0-py3-none-any.whl": b"one"},
            f"{hashlib.sha256(b'one').hexdigest()}  pytest-9.0.0-py3-none-any.whl\n"
            f"{'0' * 64}  ruff-0.16.0-py3-none-any.whl\n",
            "lists ruff-0.16.0-py3-none-any.whl, which is absent",
        ),
        (WHEELS, "not a hash line\n", "not '<sha256>  <file name>'"),
        (WHEELS, f"{'0' * 64}  ../elsewhere.whl\n", "not '<sha256>  <file name>'"),
        ({}, "", "no wheels there"),
    ],
    ids=["unlisted", "mismatch", "absent", "malformed", "path", "empty"],
)
def test_a_wheel_nobody_hashed_or_that_does_not_match_stops_the_release(
    mr: ModuleType, tmp_path: Path, wheels: dict[str, bytes], sums: str, says: str
) -> None:
    with pytest.raises(SystemExit, match=re.escape(says)):
        mr.check_wheels(wheel_dir(tmp_path, wheels, sums))


def test_no_sums_file_stops_the_release(mr: ModuleType, tmp_path: Path) -> None:
    (tmp_path / "a-1.0-py3-none-any.whl").write_bytes(b"one")
    with pytest.raises(SystemExit, match="no SHA256SUMS"):
        mr.check_wheels(tmp_path)


def test_wheels_are_checked_before_anything_is_made(mr: ModuleType, tmp_path: Path) -> None:
    release = tmp_path / "releases" / "0123456789ab"
    args = argparse.Namespace(wheels=wheel_dir(tmp_path, WHEELS, f"{'0' * 64}  x.whl\n"))
    with pytest.raises(SystemExit, match="not in SHA256SUMS"):
        mr.build(args, tmp_path, "0" * 40, release)
    assert not release.exists()


def test_pins_come_from_the_wheels_alone_when_given(
    mr: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(mr, "capture", lambda command, env: "numpy==2.0\n")
    monkeypatch.setattr(mr, "run", lambda command, env, cwd=None: commands.append(command))
    directory = wheel_dir(tmp_path, WHEELS)
    mr.install_pip_pins("python", FREEZE, {}, tmp_path, mr.pip_source(directory))
    mr.install_pip_pins("python", FREEZE, {}, tmp_path)
    from_wheels, from_index = commands
    assert from_wheels[from_wheels.index("--find-links") + 1] == str(directory.resolve())
    assert "--no-index" in from_wheels and from_wheels[-2:] == ["pytest==9.0.0", "ruff==0.16.0"]
    assert "--no-index" not in from_index and "--find-links" not in from_index
    assert mr.pip_source(None) == []


def test_the_build_never_sees_the_users_own_site_packages(mr: ModuleType, tmp_path: Path) -> None:
    args = argparse.Namespace(mamba_root=tmp_path, cxx=None)
    assert mr.clean_environment(args)["PYTHONNOUSERSITE"] == "1"


def _conda_meta(env: Path, name: str, version: str, depends: list[str]) -> None:
    meta = env / "conda-meta"
    meta.mkdir(parents=True, exist_ok=True)
    record = {"name": name, "version": version, "build": "0", "depends": depends}
    (meta / f"{name}-{version}-0.json").write_text(json.dumps(record))


def test_a_conda_package_without_a_dependency_is_found(mr: ModuleType, tmp_path: Path) -> None:
    _conda_meta(tmp_path, "python", "3.12", ["__osx >=11"])  # a virtual package: the machine's
    _conda_meta(tmp_path, "pdfreader", "1.0", ["python >=3.10", "charsetlib >=2", "cryptolib"])
    _conda_meta(tmp_path, "cryptolib", "51", ["python"])
    assert mr.conda_dependency_gaps(tmp_path) == ["pdfreader 1.0 needs charsetlib >=2"]
    with pytest.raises(SystemExit, match="pdfreader 1.0 needs charsetlib"):
        mr.verify_conda_dependencies(tmp_path)


def test_an_environment_with_every_dependency_passes(mr: ModuleType, tmp_path: Path) -> None:
    _conda_meta(tmp_path, "python", "3.12", ["__glibc >=2.17"])
    _conda_meta(tmp_path, "charsetlib", "3", ["python >=3.9"])
    mr.verify_conda_dependencies(tmp_path)


def _fake_release(tmp_path: Path, script: str) -> Path:
    python = tmp_path / "env" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text(f"#!/bin/sh\n{script}\n")
    python.chmod(0o755)
    return tmp_path


def test_a_module_that_does_not_import_stops_the_release(mr: ModuleType, tmp_path: Path) -> None:
    release = _fake_release(
        tmp_path,
        "echo 'imported 2 of 3 af modules'; echo 'FAILED af.x.y: ModuleNotFoundError'; exit 1",
    )
    with pytest.raises(SystemExit, match="FAILED af.x.y"):
        mr.verify_every_module(release, str(tmp_path))


def test_every_module_probe_imports_this_environments_af(mr: ModuleType) -> None:
    """The probe itself, on the af under test: every module imports here, isolated."""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", mr.EVERY_MODULE_PROBE],
        capture_output=True, text=True, env={**os.environ, "PYTHONNOUSERSITE": "1"},
    )  # fmt: skip
    assert result.returncode == 0, result.stdout + result.stderr
    assert re.match(r"imported (\d+) of \1 af modules", result.stdout)


def test_every_module_probe_runs_with_the_builds_home(mr: ModuleType, tmp_path: Path) -> None:
    """matplotlib, imported by many af modules, needs a HOME where the passwd entry cannot be
    read (o's i18, 7 Dec 2026): the probe gets the build's own, and nothing else of its env."""
    python = tmp_path / "release" / "env" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text(
        "#!/bin/sh\n"
        'test -n "$HOME" || { echo "imported 0 of 1 af modules"; echo "FAILED af.x: no HOME"; '
        "exit 1; }\n"
        'echo "imported 1 of 1 af modules"; echo "HOME=$HOME PATH=$PATH"\n'
    )
    python.chmod(0o755)
    mr.verify_every_module(tmp_path / "release", str(tmp_path / "build-home"))
    python.write_text(python.read_text().replace('test -n "$HOME"', "false"))
    with pytest.raises(SystemExit, match="FAILED af.x"):
        mr.verify_every_module(tmp_path / "release", str(tmp_path / "build-home"))


# --versions-from: the first release on a new platform (an Intel Mac) takes another platform's
# package versions (the laptop's osx-arm64 release), each built for its own platform.


def test_versions_from_is_for_the_first_release_on_another_platform(
    mr: ModuleType, releases: Path
) -> None:
    lock = releases / "bbb" / "conda-explicit.txt"
    choice = mr.choose_lock(releases, b"e1", "osx-64", resolve=False, versions_from=lock)
    assert (choice.replay, choice.previous, choice.versions_from) == (None, None, lock)
    assert "every package pinned to its version" in choice.reason and "(osx-arm64)" in choice.reason
    with pytest.raises(SystemExit, match="this platform's own"):  # its own platform: replay it
        mr.choose_lock(releases, b"e1", "osx-arm64", resolve=False, versions_from=lock)
    with pytest.raises(SystemExit, match="first release on osx-arm64; bbb"):  # not the first
        mr.choose_lock(
            releases,
            b"e1",
            "osx-arm64",
            False,
            versions_from=releases / "ccc" / "conda-explicit.txt",
        )
    with pytest.raises(SystemExit, match="not both"):
        mr.choose_lock(releases, b"e1", "osx-64", resolve=True, versions_from=lock)
    (releases / "bbb" / "pip-freeze.txt").unlink()
    with pytest.raises(SystemExit, match="pip-freeze.txt beside it"):
        mr.choose_lock(releases, b"e1", "osx-64", resolve=False, versions_from=lock)


def test_versions_spec_pins_every_locked_package_and_keeps_the_channels(mr: ModuleType) -> None:
    spec = mr.versions_spec(lock_text("osx-arm64", PKGS), ENV_YML)
    lines = spec.splitlines()
    assert lines[:5] == ["name: versions-from", "channels:", "  - conda-forge", "  - bioconda",
                         "  - nodefaults"]  # fmt: skip
    deps = lines[lines.index("dependencies:") + 1 :]
    # every locked package at its version; environment.yml's own bound only where the lock
    # has no such package (numpy here); never both for one name
    assert deps == ["  - nextclade==3.23.0", "  - python==3.12.1", "  - sqlite==3.53.4",
                    "  - numpy >=2"]  # fmt: skip


def test_a_versions_from_release_must_hold_every_version_with_its_own_builds(
    mr: ModuleType, tmp_path: Path
) -> None:
    source = make_release(tmp_path, "arm", platform_name="osx-arm64", env_yml=ENV_YML,
                          finished="2026-12-07T09:00:00+00:00", packages=PKGS)  # fmt: skip
    lock = source / "conda-explicit.txt"
    other_builds = {name: vb.split("-")[0] + "-hX64_0" for name, vb in PKGS.items()}
    with_extra = lock_text("osx-64", {**other_builds, "libpsl": "0.21.5-h1_0"})
    pip = "acmacs-f @ file:///o/src\nnumpy @ file:///b/numpy\npytest==9.0.0\nruff==0.16.0\n"
    assert mr.check_versions(lock, with_extra, pip) == ["libpsl"]
    moved = lock_text("osx-64", {**other_builds, "python": "3.12.2-hX64_0"})
    with pytest.raises(SystemExit, match=r"python 3\.12\.1 -> 3\.12\.2"):
        mr.check_versions(lock, moved, pip)
    without = lock_text("osx-64", {k: v for k, v in other_builds.items() if k != "sqlite"})
    with pytest.raises(SystemExit, match="sqlite 3.53.4 -> absent"):
        mr.check_versions(lock, without, pip)
    with pytest.raises(SystemExit, match="ruff==0.16.0 -> ruff==0.16.1"):
        mr.check_versions(lock, with_extra, pip.replace("ruff==0.16.0", "ruff==0.16.1"))


def test_the_release_records_its_versions_from_lock_by_sha256(
    mr: ModuleType, tmp_path: Path
) -> None:
    assert mr.versions_record(None) == ""
    lock = tmp_path / "conda-explicit.txt"
    lock.write_text(lock_text("osx-arm64", PKGS))
    digest = hashlib.sha256(lock.read_bytes()).hexdigest()
    assert mr.versions_record(lock) == f"{digest}  {lock.resolve()}"
