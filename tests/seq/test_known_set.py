"""The known-set writer. Every name and id here is invented."""

from __future__ import annotations

import json
import lzma
from pathlib import Path

import pytest

from af.seq import known_set as K
from af.seq import select as S
from af.util.artefacts import sha256_path


def seqdb(path: Path, entries: list[dict[str, object]], *, version: str = K.SEQDB_VERSION) -> Path:
    data = {"  version": version, "  date": "2026-01-02 03:04 CET", "subtype": "A(H3N2)",
            "data": entries}  # fmt: skip
    with lzma.open(path, "wt") as out:
        json.dump(data, out)
    return path


def entry(name: str, *sequences: tuple[list[str], list[str]]) -> dict[str, object]:
    return {"N": name, "s": [{"H": "0", "G": {"i": i, "D": d}} for i, d in sequences]}


ENTRIES = [
    entry("A/EXAMPLETOWN/1/2025", (["EPI_ISL_1"], ["EPI1"])),
    entry("A/EXAMPLETOWN/2/2025", (["EPI_ISL_2"], ["EPI2"]), (["EPI_ISL_2"], ["EPI22"])),
    entry("A/EXAMPLETOWN/3/2025", (["EPI_ISL_3", "EPI_ISL_4"], ["EPI3"])),  # not one to one
    entry("A/EXAMPLETOWN/5/2025", ([], [])),  # no GISAID ids at all
]


def test_pairs_ids_with_accessions_and_keeps_unpaired_ids(tmp_path: Path) -> None:
    known = K.known_set(K.read_seqdb(seqdb(tmp_path / "db.json.xz", ENTRIES)))
    assert known.pairs == {("EPI_ISL_1", "EPI1"), ("EPI_ISL_2", "EPI2"), ("EPI_ISL_2", "EPI22"),
                           ("EPI_ISL_3", ""), ("EPI_ISL_4", "")}  # fmt: skip
    assert (known.isolates, known.unpaired_entries) == (4, 1)
    assert (known.source_date, known.subtype) == ("2026-01-02 03:04 CET", "A(H3N2)")


def test_the_written_file_records_its_source_and_pins_a_selection(tmp_path: Path) -> None:
    db = seqdb(tmp_path / "db.json.xz", ENTRIES)
    out = K.write(K.known_set(K.read_seqdb(db)), db, tmp_path / "round" / "known.tsv")
    text = out.read_text()
    assert f"# source_sha256: {sha256_path(db)}\n" in text
    assert "# source_date: 2026-01-02 03:04 CET\n" in text
    rule = S.Rule("had", "known", "round database", file=out)
    assert S.known_epi_isls(rule) == {"EPI_ISL_1", "EPI_ISL_2", "EPI_ISL_3", "EPI_ISL_4"}


def test_never_overwrites(tmp_path: Path) -> None:
    db = seqdb(tmp_path / "db.json.xz", ENTRIES)
    out = K.write(K.known_set(K.read_seqdb(db)), db, tmp_path / "known.tsv")
    with pytest.raises(K.KnownSetError, match="exists"):
        K.write(K.known_set(K.read_seqdb(db)), db, out)


def test_reads_an_uncompressed_database(tmp_path: Path) -> None:
    plain = tmp_path / "db.json"
    plain.write_text(json.dumps({"  version": K.SEQDB_VERSION, "data": ENTRIES[:1]}))
    assert K.known_set(K.read_seqdb(plain)).pairs == {("EPI_ISL_1", "EPI1")}


def test_refuses_another_format(tmp_path: Path) -> None:
    with pytest.raises(K.KnownSetError, match="not a sequence-database-v4"):
        K.read_seqdb(seqdb(tmp_path / "db.json.xz", ENTRIES, version="sequence-database-v3"))


def test_refuses_a_database_with_no_ids(tmp_path: Path) -> None:
    with pytest.raises(K.KnownSetError, match="names no EPI_ISL"):
        K.known_set(K.read_seqdb(seqdb(tmp_path / "db.json.xz", ENTRIES[3:])))


def test_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = seqdb(tmp_path / "db.json.xz", ENTRIES)
    assert K.main([str(db), "--out", str(tmp_path / "k.tsv")]) == 0
    assert "4 isolates, 5 (EPI_ISL, accession) rows" in capsys.readouterr().out
    assert K.main([str(db), "--out", str(tmp_path / "k.tsv")]) == 1  # exists
    assert K.main([str(tmp_path / "absent.json.xz"), "--out", str(tmp_path / "x.tsv")]) == 1
