"""Retiring a dataset (af.store.retire): refused by current(), kept on disk, carried by merges."""

import logging
from pathlib import Path

import pytest

from af.chain.publish import _current_version_dir
from af.store import DatasetRetired, NoSuchDataset, Store, StoreError
from af.store.__main__ import main as store_main
from af.store.merge import merge

from .test_store import publish

KIND = "chains"
DS = "labx/h3-hi/main"
DECIDED = 'Q464: "Retire (can be re-run later)" (the maintainer, a test)'


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return Store.create(tmp_path / "store")


def snapshot(store: Store) -> dict[str, bytes]:
    """Every file of the dataset but HISTORY, by path: what a retirement must not touch."""
    base = store.dataset_dir(KIND, DS)
    return {
        str(p.relative_to(base)): p.read_bytes()
        for p in sorted(base.rglob("*"))
        if p.is_file() and p.name != "HISTORY.jsonl"
    }


def test_retired_refuses_current_but_resolves_by_version(store: Store) -> None:
    """00-v36's condition 3, first half; and nothing but one HISTORY line is written."""
    first = publish(store, KIND, DS, {"chain.json": "1"})
    second = publish(store, KIND, DS, {"chain.json": "2"})
    before = snapshot(store)
    record = store.retire(KIND, DS, DECIDED)
    assert record["version"] == second.version and record["decided"] == DECIDED
    with pytest.raises(DatasetRetired, match="is retired") as caught:
        store.current(KIND, DS)
    assert caught.value.record == record
    assert isinstance(caught.value, StoreError)  # callers that catch StoreError still do
    for ref in (first, second):  # provenance and report manifests name versions: still fine
        assert store.resolve(ref).is_dir()
        store.verify(ref)
    assert snapshot(store) == before  # CURRENT, versions, every file: untouched
    assert store.history(KIND, DS)[-1]["event"] == "retired"
    assert store.retirement(KIND, DS) == record


def test_a_publish_ends_the_retirement(store: Store) -> None:
    """00-v36's condition 3, second half: "can be re-run later"."""
    publish(store, KIND, DS, {"chain.json": "1"})
    record = store.retire(KIND, DS, DECIDED)
    again = publish(store, KIND, DS, {"chain.json": "rerun"})
    assert store.current(KIND, DS) == again
    assert store.retirement(KIND, DS) is None
    unretired = [h for h in store.history(KIND, DS) if h["event"] == "unretired"]
    assert [(h["version"], h["retirement"]) for h in unretired] == [(again.version, record)]


def test_republishing_the_same_version_also_ends_it(store: Store) -> None:
    ref = publish(store, KIND, DS, {"chain.json": "1"})
    store.retire(KIND, DS, DECIDED)
    assert publish(store, KIND, DS, {"chain.json": "1"}) == store.current(KIND, DS) == ref


def test_listing_skips_a_retired_dataset_by_name_and_count(
    store: Store, caplog: pytest.LogCaptureFixture
) -> None:
    """00-v36's condition 2: an enumeration never crashes on it, never drops it silently."""
    publish(store, KIND, DS, {"chain.json": "1"})
    kept = publish(store, KIND, "labx/h3-hi/other", {"chain.json": "1"})
    store.retire(KIND, DS, DECIDED)
    with caplog.at_level(logging.WARNING, logger="af.store.store"):
        assert store.list_datasets(KIND) == [kept]
    assert f"skipping retired dataset {KIND}/{DS}" in caplog.text
    assert f"1 retired {KIND} dataset(s) skipped" in caplog.text
    assert store.retired_datasets(KIND) == [DS]


def test_refusals(store: Store) -> None:
    with pytest.raises(NoSuchDataset):
        store.retire(KIND, DS, DECIDED)
    publish(store, KIND, DS, {"chain.json": "1"})
    with pytest.raises(StoreError, match="needs --decided"):
        store.retire(KIND, DS, "  ")
    store.retire(KIND, DS, DECIDED)
    with pytest.raises(StoreError, match="already retired"):
        store.retire(KIND, DS, DECIDED)


def test_a_merge_carries_the_retirement_and_its_end(tmp_path: Path, store: Store) -> None:
    """HISTORY is its only record, so a fetch (a merge) from a store that retired it retires
    it here too, and a later re-run publish there ends it here."""
    publish(store, KIND, DS, {"chain.json": "1"})
    elsewhere = Store.create(tmp_path / "elsewhere")
    merge(elsewhere, [store], kinds=[KIND])
    store.retire(KIND, DS, DECIDED)
    merge(elsewhere, [store], kinds=[KIND])
    with pytest.raises(DatasetRetired):
        elsewhere.current(KIND, DS)
    rerun = publish(store, KIND, DS, {"chain.json": "rerun"})
    merge(elsewhere, [store], kinds=[KIND])
    assert elsewhere.current(KIND, DS) == rerun


def test_a_chain_rerun_links_nothing_from_the_retired_version(store: Store) -> None:
    publish(store, KIND, DS, {"chain.json": "1"})
    assert _current_version_dir(store, DS) is not None
    store.retire(KIND, DS, DECIDED)
    assert _current_version_dir(store, DS) is None  # not an error: the re-run is a new start
    assert _current_version_dir(store, "labx/h3-hi/never") is None


def test_the_command_dry_run_writes_nothing(
    store: Store, capsys: pytest.CaptureFixture[str]
) -> None:
    """00-v36's condition 4: the dry run is shown before the real run."""
    ref = publish(store, KIND, DS, {"chain.json": "1"})
    history = (store.dataset_dir(KIND, DS) / "HISTORY.jsonl").read_bytes()
    argv = ["retire", str(store.root), KIND, DS, "--decided", DECIDED]
    assert store_main([*argv, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert f"CURRENT  {ref.version}" in out and "DRY RUN" in out and DECIDED in out
    assert (store.dataset_dir(KIND, DS) / "HISTORY.jsonl").read_bytes() == history
    assert store.current(KIND, DS) == ref
    assert store_main(argv) == 0
    assert f"RETIRED {KIND}/{DS} (was {ref.version})" in capsys.readouterr().out
    assert store_main(argv) == 1  # again: already retired
    assert "STOP: already retired" in capsys.readouterr().out
