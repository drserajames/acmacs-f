"""Step keys hold files by content, never by where they were read (Q694).

A path in a step's key made a chain run from a renamed folder remake every published step. Today's
keys name the `[seed_chart] source_dates_from` chart by file name and sha256, and the non-ferret
markers by sha256 alone. Versions published before kept paths: they still carry, the markers by
their recorded sha256 and the dates chart (no hash recorded) by file name.
"""

from pathlib import Path

from af.chain.carry import as_compared, changed_keys
from af.chain.config import SeedChart
from af.chain.select import SeraPolicy
from af.util.artefacts import sha256_path

SEED = {"bridge": True, "projection": 0, "stress_tolerance": 0.01}


def _seed(dates: object) -> dict:
    return {"options": {"a": 1}, "seed_chart": {**SEED, "source_dates_from": dates}}


def test_key_json_names_the_dates_chart_by_content(tmp_path: Path) -> None:
    raw = tmp_path / "somewhere" / "downloaded.raw.ace"
    raw.parent.mkdir()
    raw.write_bytes(b"a chart")
    sc = SeedChart(bridge=True, source_dates_from=raw)
    assert sc.to_json()["source_dates_from"] == str(raw)  # the record still says where
    assert sc.key_json()["source_dates_from"] == {
        "file": "downloaded.raw.ace",
        "sha256": sha256_path(raw),
    }
    assert SeedChart(bridge=True).key_json()["source_dates_from"] is None


def test_key_json_keeps_the_markers_by_sha_only() -> None:
    policy = SeraPolicy(markers_path="/a/b/markers.tsv", markers_sha256="abc")
    assert policy.to_json()["markers"] == {"path": "/a/b/markers.tsv", "sha256": "abc"}
    assert policy.key_json()["markers"] == {"sha256": "abc"}
    assert "markers" not in SeraPolicy().key_json()


def test_the_same_chart_from_another_folder_is_the_same_key() -> None:
    new = {"file": "x.raw.ace", "sha256": "s1"}
    assert changed_keys(_seed(new), _seed(dict(new))) == []
    assert changed_keys(_seed(new), _seed({**new, "sha256": "s2"})) == ["seed_chart"]
    assert changed_keys(_seed(new), _seed({**new, "file": "y.raw.ace"})) == ["seed_chart"]


def test_a_published_path_compares_by_file_name() -> None:
    """Versions published before Q694 recorded the path alone: carried by file name, as
    af.chain.individual compares it, wherever that folder now is."""
    legacy = _seed("/site/ops/v-old-name/seeds/x.raw.ace")
    assert changed_keys(legacy, _seed({"file": "x.raw.ace", "sha256": "s1"})) == []
    assert changed_keys(legacy, _seed({"file": "other.raw.ace", "sha256": "s1"})) == ["seed_chart"]
    assert changed_keys(legacy, _seed(None)) == ["seed_chart"]
    # the rest of [seed_chart] still counts
    dates = {"file": "x.raw.ace", "sha256": "s1"}
    moved = {
        "options": {"a": 1},
        "seed_chart": {**SEED, "projection": 1, "source_dates_from": dates},
    }
    assert changed_keys(legacy, moved) == ["seed_chart"]


def test_a_round_merges_previous_chart_compares_the_same_way() -> None:
    legacy = {"previous_chart": {**SEED, "source_dates_from": "/a/x.raw.ace"}}
    today = {"previous_chart": {**SEED, "source_dates_from": {"file": "x.raw.ace", "sha256": "s"}}}
    assert changed_keys(legacy, today) == []


def test_published_markers_compare_by_their_sha() -> None:
    def sera(markers: dict) -> dict:
        return {"non_ferret_sera": {"mode": "exclude", "policy": "p", "markers": markers}}

    legacy = sera({"path": "/site/extract-a/rules/sera/non_ferret_markers.tsv", "sha256": "m1"})
    assert changed_keys(legacy, sera({"sha256": "m1"})) == []
    assert changed_keys(legacy, sera({"sha256": "m2"})) == ["non_ferret_sera"]
    assert changed_keys(sera({"sha256": "m1"}), sera({"sha256": "m1"})) == []


def test_as_compared_leaves_other_keys_alone() -> None:
    built = {"chain": "c", "options": {"b": [1, 2]}, "index": 3}
    assert as_compared(built, dict(built)) == (built, built)
    assert changed_keys(built, {**built, "index": 4}) == ["index"]
