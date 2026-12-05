"""A round's sequence pin (af.seq.round_pin): only the records the round held are candidates."""

from __future__ import annotations

import datetime
from pathlib import Path

import duckdb
import pytest

from af.seq import matching as M
from af.seq.ae_hash import ae_hash
from af.seq.matching_rules import matching_rules
from af.seq.round_pin import name_key, read_dataset_pin, read_round_pin
from af.store import Provenance, Store

from .test_matching import ANTIGEN, RULES
from .test_matching_rules import write_af_data

NAME = "A/EXAMPLETOWN/7/2024"
SEQ_ROUND = "ACGTACGTACGTACGTACGT"  # the sequence the round held
SEQ_LATER = "ACGTACGTACGTACGTACGA"  # a later deposit of the same virus


def build(tmp_path: Path, records: list[tuple[str, str, str, str]], aligned: bool = True) -> Store:
    """An h3 sequences version of invented records (epi_isl, accession, name, nuc_aligned)."""
    store = Store.create(tmp_path / "store")
    isolates, sequences = tmp_path / "i.parquet", tmp_path / "s.parquet"
    con = duckdb.connect()
    con.execute("create table i (epi_isl text, accession text, name text, passage text)")
    con.executemany("insert into i values (?, ?, ?, 'SIAT1')", [r[:3] for r in records])
    con.execute(f"COPY i TO '{isolates.as_posix()}' (FORMAT parquet)")
    if aligned:
        con.execute(
            "create table s (epi_isl text, accession text, seq_hash text, covers_mature bool,"
            " nuc_aligned text, inserted_aa int, frameshifts int)"
        )
        con.executemany(
            "insert into s values (?, ?, ?, true, ?, 0, 0)",
            [(e, a, f"raw{n}", nuc) for n, (e, a, _, nuc) in enumerate(records)],
        )
    else:
        con.execute("create table s (epi_isl text, accession text, seq_hash text)")
        con.executemany(
            "insert into s values (?, ?, ?)",
            [(e, a, f"raw{n}") for n, (e, a, _, _) in enumerate(records)],
        )
    con.execute(f"COPY s TO '{sequences.as_posix()}' (FORMAT parquet)")
    now = datetime.datetime(2026, 12, 4, tzinfo=datetime.UTC)
    with store.build("sequences", "h3") as builder:
        builder.copy(isolates, "isolates/pull=test/part-0.parquet")
        builder.copy(sequences, "sequences/pull=test/part-0.parquet")
        builder.publish(Provenance("test", (), {}, now, now))
    return store


def write_pin(tmp_path: Path, rows: str, datasets: tuple[str, ...] = ("h3",)) -> Path:
    """A manifest naming one pin file (the same rows) for each dataset."""
    (tmp_path / "pin-h3.tsv").write_text("# invented\nepi_isl\tname\tae_hash\tsource\n" + rows)
    manifest = tmp_path / "pin.toml"
    lines = ['round = "test"', "[datasets]"] + [f'{d} = "pin-h3.tsv"' for d in datasets]
    manifest.write_text("\n".join(lines) + "\n")
    return manifest


class TestNameKey:
    def test_padding_case_prefix_and_punctuation_fold(self) -> None:
        assert name_key("A(H3N2)/Exampletown/25-0901/2025") == name_key("EXAMPLETOWN/25-901/2025")

    def test_other_numbers_stay_apart(self) -> None:
        assert name_key("EXAMPLETOWN/19/2025") != name_key("EXAMPLETOWN/9/2025")
        assert name_key("EXAMPLETOWN/0/2025") == "EXAMPLETOWN02025"  # a lone 0 is kept

    def test_letters_of_other_scripts_are_kept(self) -> None:
        assert name_key("例/1/2025") != name_key("别/1/2025")


class TestPinFiles:
    def test_columns_are_checked(self, tmp_path: Path) -> None:
        path = tmp_path / "p.tsv"
        path.write_text("epi_isl\tname\n" + "EPI_ISL_1\tX\n")
        with pytest.raises(ValueError, match="columns"):
            read_dataset_pin("h3", path)

    @pytest.mark.parametrize(
        ("row", "message"),
        [
            ("\tEXAMPLETOWN/7/2024\tabc\tdb\n", "8 upper-case hex"),
            ("\tEXAMPLETOWN/7/2024\t\tdb\n", "needs its ae_hash"),
            ("\t\t\tdb\n", "neither"),
        ],
    )
    def test_bad_rows_are_refused(self, tmp_path: Path, row: str, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            read_round_pin(write_pin(tmp_path, row))

    def test_a_file_without_rows_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="no rows"):
            read_round_pin(write_pin(tmp_path, ""))

    def test_a_dataset_the_manifest_does_not_name_is_an_error(self, tmp_path: Path) -> None:
        pin = read_round_pin(write_pin(tmp_path, "EPI_ISL_1\t\t\tdb\n"))
        with pytest.raises(ValueError, match="no pin file for dataset 'h1'"):
            pin.for_dataset("h1")

    def test_a_missing_file_is_fatal(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            read_round_pin(tmp_path / "pin.toml")


class TestPinnedIndex:
    """The pin drops records BEFORE matching: the antigen falls to the record the round held."""

    def records(self) -> list[tuple[str, str, str, str]]:
        return [("EPI_ISL_1", "A1", NAME, SEQ_ROUND), ("EPI_ISL_2", "A2", NAME, SEQ_LATER)]

    def test_admitted_by_epi_isl_the_later_deposit_is_no_candidate(self, tmp_path: Path) -> None:
        store = build(tmp_path, self.records())
        pin = read_round_pin(write_pin(tmp_path, "EPI_ISL_1\t\t\tdb\n"))
        idx = M.index_from_store(store, ["h3"], RULES, pin=pin)
        match = idx.match(ANTIGEN, M.CELL, passage="SIAT1")
        assert match.chosen is not None and match.chosen.epi_isl == "EPI_ISL_1"
        assert "EPI_ISL_2" not in idx.by_epi
        assert idx.counts["pin.admitted.epi_isl"] == 1 and idx.counts["pin.not-admitted"] == 1

    def test_a_twin_id_is_admitted_by_name_and_hash(self, tmp_path: Path) -> None:
        """The round held this virus without an id (or under another one): the store's record
        with the same name, zero-padded otherwise, and the same sequence is admitted."""
        store = build(tmp_path, self.records())
        row = f"\tEXAMPLETOWN/07/2024\t{ae_hash(SEQ_ROUND)}\tlate\n"
        idx = M.index_from_store(store, ["h3"], RULES, pin=read_round_pin(write_pin(tmp_path, row)))
        match = idx.match(ANTIGEN, M.CELL, passage="SIAT1")
        assert match.chosen is not None and match.chosen.epi_isl == "EPI_ISL_1"
        assert idx.counts["pin.admitted.name+hash"] == 1

    def test_the_hash_alone_admits_no_other_virus(self, tmp_path: Path) -> None:
        records = [*self.records(), ("EPI_ISL_3", "A3", "A/EXAMPLEOTHER/1/2024", SEQ_ROUND)]
        store = build(tmp_path, records)
        row = f"EPI_ISL_1\tEXAMPLETOWN/7/2024\t{ae_hash(SEQ_ROUND)}\tdb\n"
        idx = M.index_from_store(store, ["h3"], RULES, pin=read_round_pin(write_pin(tmp_path, row)))
        assert set(idx.by_epi) == {"EPI_ISL_1"}

    def test_a_pin_that_admits_nothing_is_an_error(self, tmp_path: Path) -> None:
        store = build(tmp_path, self.records())
        pin = read_round_pin(write_pin(tmp_path, "EPI_ISL_9\t\t\tdb\n"))
        with pytest.raises(ValueError, match="admits none of its 2 records"):
            M.index_from_store(store, ["h3"], RULES, pin=pin)

    def test_name_and_hash_need_the_alignment(self, tmp_path: Path) -> None:
        store = build(tmp_path, self.records(), aligned=False)
        row = f"\tEXAMPLETOWN/7/2024\t{ae_hash(SEQ_ROUND)}\tdb\n"
        with pytest.raises(ValueError, match="aligned sequences"):
            M.index_from_store(store, ["h3"], RULES, pin=read_round_pin(write_pin(tmp_path, row)))

    def test_without_a_pin_nothing_changes(self, tmp_path: Path) -> None:
        idx = M.index_from_store(build(tmp_path, self.records()), ["h3"], RULES)
        assert set(idx.by_epi) == {"EPI_ISL_1", "EPI_ISL_2"}
        assert not any(k.startswith("pin.") for k in idx.counts)


def test_matching_rules_carry_the_pin_into_provenance_and_counts(tmp_path: Path) -> None:
    (tmp_path / "pin-dir").mkdir()
    manifest = write_pin(tmp_path / "pin-dir", "EPI_ISL_1\t\t\tdb\n")
    rules = matching_rules(write_af_data(tmp_path / "af-data"), manifest)
    assert rules.pin is not None and rules.counts()["pin.h3"] == 1
    provenance = rules.provenance()
    assert str(manifest) in provenance and str(manifest.parent / "pin-h3.tsv") in provenance
    unpinned = matching_rules(write_af_data(tmp_path / "af-data-2"))
    assert unpinned.pin is None and not any(k.startswith("pin.") for k in unpinned.counts())
