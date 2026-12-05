"""af.store.merge: versions copied byte for byte, history merged as a set, forks kept."""

import json
import shutil
from pathlib import Path

import pytest

from af.store import Store, StoreError, StoreRef
from af.store import busy as store_busy
from af.store.__main__ import main as store_main
from af.store.merge import PUBLISHED, PUBLISHED_ELSEWHERE, merge, merge_dataset

from .test_store import publish

KIND, DS = "trees", "h3/weekly"


def clone(store: Store, root: Path) -> Store:
    """A full copy of a store, as the per-batch stores were made (cp -a / cp -cR)."""
    shutil.copytree(store.root, root, symlinks=True)
    return Store.open(root)


def events(store: Store, event: str = PUBLISHED) -> list[str]:
    return [h["version"] for h in store.history(KIND, DS) if h["event"] == event]


def first_file(store: Store, ref: StoreRef) -> Path:
    return next(p for p in store.version_dir(ref).rglob("*") if p.name == "tree.nwk")


@pytest.fixture
def series(tmp_path: Path) -> tuple[Store, Store, list[StoreRef]]:
    """Batch store A holds v1, v2; B is a clone of A that went on to v3, v4."""
    a = Store.create(tmp_path / "a")
    refs = [publish(a, KIND, DS, {"tree.nwk": "(a,b);"})]
    refs.append(publish(a, KIND, DS, {"tree.nwk": "(a,b,c);"}))
    b = clone(a, tmp_path / "b")
    refs.append(publish(b, KIND, DS, {"tree.nwk": "(a,b,c,d);"}))
    refs.append(publish(b, KIND, DS, {"tree.nwk": "(a,b,c,d,e);"}))
    return a, b, refs


def test_linear_batches_merge_into_one_series(tmp_path: Path, series) -> None:
    a, b, refs = series
    dest = Store.create(tmp_path / "dest")
    (report,) = merge(dest, [a, b], kinds=[KIND])
    assert sorted(report.versions_linked) == sorted(r.version for r in refs)
    assert events(dest) == [r.version for r in refs]  # one published event each, in order
    assert report.published_events == 4 and report.published_elsewhere == 0
    assert report.roots == [refs[0].version] and report.forks == {}
    assert dest.current(KIND, DS).version == refs[-1].version
    for ref in refs:
        dest.verify(ref)
        assert dest.resolve(ref) == dest.version_dir(ref)
    # hard links: no new bytes, and the source file is the same inode
    linked = first_file(dest, refs[0])
    assert linked.samefile(first_file(a, refs[0]))
    assert linked.stat().st_nlink >= 2  # a and dest share it (b is a copy, its own inode)


def test_a_fork_is_kept_and_reported(tmp_path: Path) -> None:
    a = Store.create(tmp_path / "a")
    v1 = publish(a, KIND, DS, {"tree.nwk": "(a,b);"})
    b = clone(a, tmp_path / "b")
    v2 = publish(a, KIND, DS, {"tree.nwk": "(a,b,c);"})
    side = publish(b, KIND, DS, {"tree.nwk": "(a,b,x);"})
    v3 = publish(a, KIND, DS, {"tree.nwk": "(a,b,c,d);"})
    dest = Store.create(tmp_path / "dest")
    (report,) = merge(dest, [a, b], kinds=[KIND], current_from=a)
    assert report.forks == {v1.version: [v2.version, side.version]}
    assert set(events(dest)) == {v1.version, v2.version, side.version, v3.version}
    side_line = next(h for h in dest.history(KIND, DS) if h["version"] == side.version)
    assert side_line["parent"] == v1.version  # recorded, not rewritten
    assert dest.current(KIND, DS).version == v3.version


def test_the_same_version_published_twice_keeps_one_published_event(tmp_path: Path) -> None:
    a = Store.create(tmp_path / "a")
    b = Store.create(tmp_path / "b")
    ra = publish(a, KIND, DS, {"tree.nwk": "(a,b);"})
    rb = publish(b, KIND, DS, {"tree.nwk": "(a,b);"})
    assert ra == rb
    dest = Store.create(tmp_path / "dest")
    (report,) = merge(dest, [a, b], kinds=[KIND])
    assert events(dest) == [ra.version]
    assert len(events(dest, PUBLISHED_ELSEWHERE)) == 1
    assert report.published_elsewhere == 1
    # merging again changes nothing: the rewritten line is recognised, not duplicated
    before = (dest.dataset_dir(KIND, DS) / "HISTORY.jsonl").read_text()
    (again,) = merge(dest, [a, b], kinds=[KIND])
    assert (dest.dataset_dir(KIND, DS) / "HISTORY.jsonl").read_text() == before
    assert again.versions_linked == [] and again.versions_present == [ra.version]


def test_a_merged_store_merges_again_unchanged(tmp_path: Path, series) -> None:
    a, b, refs = series
    first = Store.create(tmp_path / "first")
    merge(first, [a, b], kinds=[KIND])
    second = Store.create(tmp_path / "second")
    merge(second, [first], kinds=[KIND])
    path = Path("trees/h3/weekly/HISTORY.jsonl")
    assert (second.root / path).read_text() == (first.root / path).read_text()


def test_copy_makes_independent_files(tmp_path: Path, series) -> None:
    a, b, refs = series
    dest = Store.create(tmp_path / "dest")
    merge(dest, [a, b], kinds=[KIND], copy=True)
    assert not first_file(dest, refs[0]).samefile(first_file(a, refs[0]))
    dest.verify(refs[0])


def test_a_corrupt_version_is_refused(tmp_path: Path, series) -> None:
    a, b, refs = series
    manifest = b.version_dir(refs[0]) / "MANIFEST.json"
    manifest.chmod(0o644)
    manifest.write_text(manifest.read_text().replace('"size"', ' "size"'))
    with pytest.raises(StoreError, match="does not hash to its version id"):
        merge(Store.create(tmp_path / "dest"), [a, b], kinds=[KIND])


def test_a_changed_file_fails_the_verify(tmp_path: Path, series) -> None:
    a, b, refs = series
    path = first_file(b, refs[2])
    path.chmod(0o644)
    path.write_text("(changed);")
    dest = Store.create(tmp_path / "dest")
    with pytest.raises(StoreError, match="does not match its manifest"):
        merge(dest, [a, b], kinds=[KIND])
    assert not (dest.dataset_dir(KIND, DS) / "versions").exists()


def test_history_naming_a_missing_version_is_refused(tmp_path: Path, series) -> None:
    a, b, refs = series
    shutil.rmtree(b.version_dir(refs[3]))
    dest = Store.create(tmp_path / "dest")
    with pytest.raises(StoreError, match="no store holds"):
        merge(dest, [a, b], kinds=[KIND])
    assert not dest.dataset_dir(KIND, DS).exists()  # refused before any write, lock dir removed


def test_nothing_matched_is_an_error(tmp_path: Path, series) -> None:
    a, b, _ = series
    dest = Store.create(tmp_path / "dest")
    with pytest.raises(StoreError, match="no source has dataset"):
        merge(dest, [a, b], kinds=[KIND], datasets=["h1/weekly"])
    with pytest.raises(StoreError, match="no source has any dataset"):
        merge(dest, [a, b], kinds=["chains"])


def test_a_busy_source_is_refused(tmp_path: Path, series) -> None:
    a, b, _ = series
    with b.batch("sweep", [f"{KIND}/{DS}"]), pytest.raises(StoreError, match="merge later"):
        merge(Store.create(tmp_path / "dest"), [a, b], kinds=[KIND])
    assert store_busy.read_markers(b.root) == []


def _cache_entry(store: Store, key: str, text: str) -> None:
    """A cache entry made by hand: merge still carries cache/ directories, though the store's
    own cache API is DORMANT since 5 Dec 2026."""
    entry = store.dataset_dir("chains", "lab/g/main") / "cache" / key
    entry.mkdir(parents=True)
    (entry / "map.ace").write_text(text)


def test_cache_entries_are_merged_and_must_agree(tmp_path: Path) -> None:
    a = Store.create(tmp_path / "a")
    b = Store.create(tmp_path / "b")
    for store, text in ((a, "1"), (b, "1")):
        _cache_entry(store, "step-001", text)
        publish(store, "chains", "lab/g/main", {"chain.json": "{}"})
    _cache_entry(b, "step-002", "2")
    dest = Store.create(tmp_path / "dest")
    (report,) = merge(dest, [a, b], kinds=["chains"])
    assert report.cache_entries_linked == 2
    assert (dest.dataset_dir("chains", "lab/g/main") / "cache" / "step-002").is_dir()
    conflict = Store.create(tmp_path / "c")
    _cache_entry(conflict, "step-001", "different")
    publish(conflict, "chains", "lab/g/main", {"chain.json": "{}"})
    with pytest.raises(StoreError, match="cache entries differ"):
        merge_dataset(dest, [conflict], "chains", "lab/g/main")


def test_command_line(tmp_path: Path, series, capsys) -> None:
    a, b, refs = series
    report = tmp_path / "report.json"
    argv = ["merge", str(tmp_path / "dest"), str(a.root), str(b.root), "--kind", KIND]
    assert store_main([*argv, "--create", "--report", str(report)]) == 0
    assert f"current {refs[-1].version}" in capsys.readouterr().out
    assert json.loads(report.read_text())[0]["published_events"] == 4
    with pytest.raises(SystemExit):
        store_main(["merge", str(a.root), str(a.root), "--kind", KIND])


def test_dot_directories_in_versions_are_ignored_and_reported(tmp_path: Path, series) -> None:
    a, b, refs = series
    stray = b.dataset_dir(KIND, DS) / "versions" / ".claude"
    stray.mkdir()
    (stray / "settings.json").write_text("{}")
    dest = Store.create(tmp_path / "dest")
    (report,) = merge(dest, [a, b], kinds=[KIND])
    assert report.ignored == [str(stray)]
    assert not (dest.dataset_dir(KIND, DS) / "versions" / ".claude").exists()
