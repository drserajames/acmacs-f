"""af.util.atomic: the one way af replaces a file."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from af.util.atomic import atomic_path, temporary_path, write_atomic, write_json_atomic


def _left(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir() if p.name.startswith("."))


def test_bytes_and_text_are_written_as_given(tmp_path: Path) -> None:
    write_atomic(tmp_path / "b", b"\x00\xffbytes")
    write_atomic(tmp_path / "t", "text, non-ASCII é 中\n")
    plain = tmp_path / "plain"
    plain.write_text("text, non-ASCII é 中\n")
    assert (tmp_path / "b").read_bytes() == b"\x00\xffbytes"
    assert (tmp_path / "t").read_bytes() == plain.read_bytes()
    assert _left(tmp_path) == []


@pytest.mark.parametrize(
    ("indent", "sort_keys", "newline"), [(1, False, False), (2, True, True), (2, False, True)]
)
def test_json_layout_is_the_callers(
    tmp_path: Path, indent: int, sort_keys: bool, newline: bool
) -> None:
    document = {"b": [1, 2.5, None], "a": {"z": "é", "y": True}}
    write_json_atomic(
        tmp_path / "d.json", document, indent=indent, sort_keys=sort_keys, newline=newline
    )
    expected = json.dumps(document, indent=indent, sort_keys=sort_keys) + ("\n" if newline else "")
    assert (tmp_path / "d.json").read_text() == expected


def test_replaces_an_existing_file_with_the_usual_mode(tmp_path: Path) -> None:
    target = tmp_path / "f"
    target.write_text("old")
    plain = tmp_path / "plain"
    plain.write_text("x")
    write_atomic(target, "new")
    assert target.read_text() == "new"
    # Not mkstemp's 0600: other accounts on a shared filesystem must still read it.
    assert target.stat().st_mode == plain.stat().st_mode


def test_a_failed_write_leaves_the_target_and_no_temporary(tmp_path: Path) -> None:
    target = tmp_path / "f"
    target.write_text("old")
    with pytest.raises(RuntimeError), atomic_path(target) as temporary:
        temporary.write_text("half")
        raise RuntimeError("writer died")
    assert target.read_text() == "old"
    assert _left(tmp_path) == []


def test_a_bad_value_leaves_no_temporary(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        write_json_atomic(tmp_path / "d.json", {"x": object()}, indent=1)
    assert not (tmp_path / "d.json").exists()
    assert _left(tmp_path) == []


def test_temporaries_are_beside_the_target_and_never_shared(tmp_path: Path) -> None:
    target = tmp_path / "sub" / "chain.json"
    names = {temporary_path(target) for _ in range(1000)}
    assert len(names) == 1000
    assert all(n.parent == target.parent and n.name.startswith(".chain.json.") for n in names)
    assert all(n.name.endswith(".tmp") for n in names)
    assert temporary_path(target, ".tmp.npz").name.endswith(".tmp.npz")


def test_a_path_writer_with_its_own_extension(tmp_path: Path) -> None:
    """np.savez appends .npz to a name without it: the suffix keeps it on the temporary."""
    with atomic_path(tmp_path / "s.npz", suffix=".tmp.npz") as temporary:
        assert temporary.exists() and temporary.stat().st_size == 0
        temporary.write_bytes(b"payload")
    assert (tmp_path / "s.npz").read_bytes() == b"payload"
    assert _left(tmp_path) == []


def test_concurrent_writers_never_leave_a_mixed_file(tmp_path: Path) -> None:
    """Eight writers, one target: every read sees one writer's whole payload."""
    target = tmp_path / "shared.json"
    payloads = [json.dumps({"writer": w, "fill": "x" * 200_000}) for w in range(8)]
    seen: list[str] = []
    stop = threading.Event()

    def write(payload: str) -> None:
        for _ in range(20):
            write_atomic(target, payload)

    def read() -> None:
        while not stop.is_set():
            if target.exists():
                seen.append(target.read_text())

    reader = threading.Thread(target=read)
    reader.start()
    writers = [threading.Thread(target=write, args=(p,)) for p in payloads]
    for thread in writers:
        thread.start()
    for thread in writers:
        thread.join()
    stop.set()
    reader.join()
    assert target.read_text() in payloads
    assert seen and all(text in payloads for text in seen)
    assert _left(tmp_path) == []
