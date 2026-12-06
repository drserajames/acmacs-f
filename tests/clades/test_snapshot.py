"""Clade-tables snapshots of one acmacs-data commit (Q435): made from git, checked, read.

A synthetic acmacs-data repository stands in for the real one: invented file contents, two
commits, so a snapshot can be shown to hold the commit it names and not the working tree.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from af.clades import snapshot as S

FIRST = b"# synthetic semantic_clades, first commit\n"
SECOND = b"# synthetic semantic_clades, second commit\n"
CLADES = b'{"A(H3N2)": []}\n'
VACCINES = b"# synthetic vaccine list\n"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def acmacs_data(tmp_path: Path) -> tuple[Path, str, str]:
    """A synthetic acmacs-data with two commits; returns it and both commits."""
    repo = tmp_path / "acmacs-data"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "test")
    (repo / S.SEMANTIC_CLADES).write_bytes(FIRST)
    (repo / S.CLADES_JSON).write_bytes(CLADES)
    (repo / S.VACCINES).write_bytes(VACCINES)
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "first")
    first = _git(repo, "rev-parse", "HEAD")
    (repo / S.SEMANTIC_CLADES).write_bytes(SECOND)
    _git(repo, "commit", "-q", "-am", "second")
    return repo, first, _git(repo, "rev-parse", "HEAD")


def test_a_snapshot_holds_the_commit_it_names_not_the_working_tree(tmp_path: Path) -> None:
    repo, first, _ = acmacs_data(tmp_path)
    (repo / S.SEMANTIC_CLADES).write_bytes(b"# an uncommitted edit\n")
    tables = S.make(repo, first, tmp_path / "clade-tables")
    assert tables.directory == tmp_path / "clade-tables" / first[:12]
    assert (tables.directory / S.SEMANTIC_CLADES).read_bytes() == FIRST
    assert tables.label == f"acmacs-data@{first}"
    record = json.loads((tables.directory / S.SOURCE).read_text())
    assert record["commit"] == first and set(record["files"]) == set(S.REQUIRED)
    assert "uncommitted" not in record  # a commit's snapshot: git show only
    assert S.check(tables.directory, repo) == []
    item = tables.input(S.CLADES_JSON)
    assert item.version == tables.label and item.path == tables.directory / S.CLADES_JSON


def test_making_one_twice_is_a_no_op_and_the_bytes_are_the_same(tmp_path: Path) -> None:
    repo, first, _ = acmacs_data(tmp_path)
    one = S.make(repo, first, tmp_path / "a")
    two = S.make(repo, first[:9], tmp_path / "b")  # an abbreviated commit names the same one
    for name in (*S.REQUIRED, S.SOURCE):
        assert (one.directory / name).read_bytes() == (two.directory / name).read_bytes()
    assert S.make(repo, first, tmp_path / "a") == one


def test_an_edited_snapshot_is_refused(tmp_path: Path) -> None:
    repo, first, _ = acmacs_data(tmp_path)
    tables = S.make(repo, first, tmp_path / "clade-tables")
    (tables.directory / S.CLADES_JSON).write_bytes(b"{}\n")
    with pytest.raises(S.CladeTablesError, match="clades.json no longer match"):
        S.load(tables.directory)
    with pytest.raises(S.CladeTablesError, match="no longer match"):
        tables.verify()


def test_a_directory_without_a_record_is_not_a_snapshot(tmp_path: Path) -> None:
    """What stops a round reading acmacs-data's working tree: it has no SOURCE.json."""
    repo, _, _ = acmacs_data(tmp_path)
    with pytest.raises(S.CladeTablesError, match="is not a clade-tables snapshot"):
        S.load(repo)


def test_a_snapshot_that_differs_from_its_commit_fails_the_check(tmp_path: Path) -> None:
    repo, first, second = acmacs_data(tmp_path)
    # a snapshot written by hand under the first commit's name, holding the second's bytes
    contents = {S.SEMANTIC_CLADES: SECOND, S.CLADES_JSON: CLADES, S.VACCINES: VACCINES}
    bad = S.write(tmp_path / "clade-tables" / first[:12], contents, first, "2026-01-02")
    assert S.check(bad.directory, repo) == [
        f"{S.SEMANTIC_CLADES}: differs from acmacs-data {first}:{S.SEMANTIC_CLADES}"
    ]
    assert S.check(S.make(repo, second, tmp_path / "good").directory, repo) == []


def test_another_snapshot_in_the_same_directory_is_refused(tmp_path: Path) -> None:
    repo, first, second = acmacs_data(tmp_path)
    S.make(repo, first, tmp_path / "clade-tables")
    contents = {S.SEMANTIC_CLADES: SECOND, S.CLADES_JSON: CLADES, S.VACCINES: VACCINES}
    with pytest.raises(S.CladeTablesError, match="already holds a different snapshot"):
        S.write(tmp_path / "clade-tables" / first[:12], contents, second, "2026-01-02")


def test_an_unknown_commit_is_fatal(tmp_path: Path) -> None:
    repo, _, _ = acmacs_data(tmp_path)
    with pytest.raises(S.CladeTablesError, match="rev-parse"):
        S.make(repo, "0" * 40, tmp_path / "clade-tables")


def test_the_live_round_reads_head_and_records_it(tmp_path: Path) -> None:
    repo, _, second = acmacs_data(tmp_path)
    source = S.CladeTablesSource(live=repo, into=tmp_path / "round-tables")
    tables = source.resolve()
    assert tables.commit == second and (tables.directory / S.SEMANTIC_CLADES).read_bytes() == SECOND
    assert source.resolve() == tables  # one read per run: every figure names one commit


def test_the_live_round_records_uncommitted_edits(tmp_path: Path) -> None:
    """Sarah, Q438 b: build with the edits, and say so: HEAD, the edited files, their hash."""
    repo, _, second = acmacs_data(tmp_path)
    edited = b'{"A(H3N2)": [{"N": "edited"}]}\n'
    (repo / S.CLADES_JSON).write_bytes(edited)
    tables = S.live(repo, tmp_path / "round-tables")
    assert tables.commit == second and tables.uncommitted == (S.CLADES_JSON,)
    assert tables.path(S.CLADES_JSON).read_bytes() == edited
    assert tables.path(S.SEMANTIC_CLADES).read_bytes() == SECOND  # unedited: the commit's
    assert tables.label == f"acmacs-data@{second}+uncommitted.{tables.edits[:12]}"
    assert tables.directory.name == f"{second[:12]}+{tables.edits[:12]}"
    assert S.check(tables.directory, repo) == []
    assert S.load(tables.directory) == tables
    # other edits: another snapshot beside it, with another label; the clean one is separate
    (repo / S.CLADES_JSON).write_bytes(b"{}\n")
    other = S.live(repo, tmp_path / "round-tables")
    assert other.directory != tables.directory and other.label != tables.label
    (repo / S.CLADES_JSON).write_bytes(CLADES)
    assert S.live(repo, tmp_path / "round-tables").label == f"acmacs-data@{second}"


def test_a_file_deleted_from_the_working_tree_is_refused(tmp_path: Path) -> None:
    repo, _, _ = acmacs_data(tmp_path)
    (repo / S.VACCINES).unlink()
    with pytest.raises(S.CladeTablesError, match="missing from the working tree"):
        S.live(repo, tmp_path / "round-tables")


def test_every_snapshot_carries_the_vaccine_list(tmp_path: Path) -> None:
    """Sarah, Q439."""
    repo, first, _ = acmacs_data(tmp_path)
    tables = S.make(repo, first, tmp_path / "clade-tables")
    assert tables.path(S.VACCINES).read_bytes() == VACCINES
    with pytest.raises(S.CladeTablesError, match="a snapshot holds"):
        S.write(tmp_path / "x", {S.SEMANTIC_CLADES: FIRST, S.CLADES_JSON: CLADES}, first, "d")


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ({}, "exactly one of snapshot or live"),
        ({"snapshot": "a", "live": "b"}, "exactly one of snapshot or live"),
        ({"live": "b"}, "live needs into"),
        ({"snapshot": "a", "into": "c"}, "goes with live only"),
        ({"live": "b", "into": "c", "vaccines": True}, "unknown keys vaccines"),
        ({"snapshot": "a", "colour": "red"}, "unknown keys colour"),
        ("a/path", "is a table"),
    ],
)
def test_the_config_form_is_checked(tmp_path: Path, value: object, message: str) -> None:
    with pytest.raises(S.CladeTablesError, match=message):
        S.source_from_toml(value, tmp_path, "colouring")


def test_the_command_makes_and_checks(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo, first, _ = acmacs_data(tmp_path)
    into = tmp_path / "clade-tables"
    assert S.main(["make", "--acmacs-data", str(repo), "--commit", first, "--into", str(into)]) == 0
    assert capsys.readouterr().out.strip() == f"{into / first[:12]}\tacmacs-data@{first}"
    assert S.main(["check", str(into / first[:12]), "--acmacs-data", str(repo)]) == 0


def test_two_processes_making_one_snapshot_at_once_agree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """02's review: the other process wins the rename; ours is then a no-op, not an OSError."""
    repo, first, _ = acmacs_data(tmp_path)
    other = S.make(repo, first, tmp_path / "elsewhere")
    target = tmp_path / "clade-tables" / first[:12]
    rename = Path.rename

    def racing(self: Path, to: Path) -> Path:
        if Path(to) == target and not target.exists():
            import shutil

            shutil.copytree(other.directory, target)  # the other process's snapshot lands first
        return rename(self, to)

    monkeypatch.setattr(Path, "rename", racing)
    tables = S.make(repo, first, tmp_path / "clade-tables")
    assert tables.directory == target and tables.files == other.files
    assert [p.name for p in target.parent.iterdir()] == [first[:12]]  # no staging left behind


def test_a_record_naming_a_non_hex_commit_is_refused(tmp_path: Path) -> None:
    repo, first, _ = acmacs_data(tmp_path)
    tables = S.make(repo, first, tmp_path / "clade-tables")
    source = tables.directory / S.SOURCE
    record = json.loads(source.read_text())
    record["commit"] = "z" * 40
    source.write_text(json.dumps(record))
    with pytest.raises(S.CladeTablesError, match="40 hex digits"):
        S.load(tables.directory)
