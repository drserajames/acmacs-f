"""The membership file a ``known`` selection pin reads: which isolates an earlier toolchain had.

To rebuild a past round's tree faithfully, af must start from the sequences that round had, not
from today's store. A GISAID submission-date cut-off does not do that. GISAID shows records weeks
after their submission date, and the earlier toolchain's database never held many records that af
later pulled. So af would admit sequences the round never saw. The record of what the round had is
the sequence database it read, an acmacs ``seqdb`` v4 JSON. Its entries carry GISAID's isolate id
(``G.i``, EPI_ISL) and DNA accession (``G.D``), and both are af's own keys, so no name matching is
involved.

This module reads only those two fields, plus the database's header for provenance. It writes::

    # known set: isolates a sequence database held, for af.seq.select's "known" pin
    # source: <path given>
    # source_sha256: <hash of the file as read>
    # source_version: sequence-database-v4
    # source_date: <the database's own date stamp>
    # source_subtype: <its subtype>
    epi_isl	accession
    ...

one row per distinct (EPI_ISL, accession), sorted. When an entry's ids and accessions are not
paired one to one, its isolates are written with an empty accession. The pin matches by EPI_ISL
alone (Q281 a), so nothing is lost.

The output says where it came from, and the selection's export record hashes it (``export.json``
FORMAT 3), so a tree built under the pin names the database by hash.

    python -m af.seq.known_set SEQDB.json.xz --out known.tsv
"""

from __future__ import annotations

import argparse
import json
import lzma
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from af.util.artefacts import sha256_path

SEQDB_VERSION = "sequence-database-v4"
COLUMNS = ("epi_isl", "accession")


class KnownSetError(RuntimeError):
    """The database cannot be read as a known set, or the output would be wrong."""


@dataclass(frozen=True)
class KnownSet:
    pairs: frozenset[tuple[str, str]]
    source_date: str
    subtype: str
    unpaired_entries: int  # sequences whose ids and accessions are not one to one

    @property
    def isolates(self) -> int:
        return len({epi for epi, _ in self.pairs})


def read_seqdb(path: Path) -> dict[str, Any]:
    """A seqdb JSON file, xz-compressed or plain. A missing or foreign file is fatal."""
    path = Path(path)
    if not path.is_file():
        raise KnownSetError(f"{path}: no such file")
    with path.open("rb") as raw:
        compressed = raw.read(6) == b"\xfd7zXZ\x00"
    opener = lzma.open if compressed else open
    with opener(path, "rt", encoding="utf-8") as text:
        data = json.load(text)
    if not isinstance(data, dict) or data.get("  version") != SEQDB_VERSION:
        version = data.get("  version") if isinstance(data, dict) else None
        raise KnownSetError(f"{path}: not a {SEQDB_VERSION} database (version {version!r})")
    return data


def known_set(data: dict[str, Any]) -> KnownSet:
    """Every (EPI_ISL, accession) the database holds. A database with none is an error."""
    pairs: set[tuple[str, str]] = set()
    unpaired = 0
    for entry in data.get("data", []):
        for sequence in entry.get("s", []):
            gisaid = sequence.get("G") or {}
            ids, accessions = _strings(gisaid.get("i")), _strings(gisaid.get("D"))
            if len(ids) == len(accessions):
                pairs.update(zip(ids, accessions, strict=True))
            else:
                unpaired += bool(ids)
                pairs.update((epi, "") for epi in ids)
    if not pairs:
        raise KnownSetError("the database names no EPI_ISL; it cannot pin a selection")
    return KnownSet(
        frozenset(pairs), str(data.get("  date", "")), str(data.get("subtype", "")), unpaired
    )


def _strings(values: Iterable[Any] | None) -> list[str]:
    return [str(v) for v in values or () if str(v).strip()]


def write(known: KnownSet, source: Path, out: Path) -> Path:
    """Write ``out`` (which must not exist), then read it back and check the rows."""
    out = Path(out)
    if out.exists():
        raise KnownSetError(f"{out}: exists; a known set is written once, next to its round")
    header = [
        'known set: isolates a sequence database held, for af.seq.select\'s "known" pin',
        f"source: {source}",
        f"source_sha256: {sha256_path(Path(source))}",
        f"source_version: {SEQDB_VERSION}",
        f"source_date: {known.source_date}",
        f"source_subtype: {known.subtype}",
    ]
    rows = ["\t".join(COLUMNS), *("\t".join(pair) for pair in sorted(known.pairs))]
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(f".{out.name}.tmp")
    temporary.write_text("".join(f"# {line}\n" for line in header) + "\n".join(rows) + "\n")
    temporary.replace(out)
    if (written := len(out.read_text().splitlines()) - len(header) - 1) != len(known.pairs):
        raise KnownSetError(f"{out}: {written} rows written, {len(known.pairs)} expected")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("seqdb", type=Path, help="seqdb v4 JSON, xz or plain")
    parser.add_argument("--out", type=Path, required=True, help="the TSV to write (must not exist)")
    args = parser.parse_args(argv)
    try:
        known = known_set(read_seqdb(args.seqdb))
        write(known, args.seqdb, args.out)
    except KnownSetError as error:
        print(f"af.seq.known_set: {error}", file=sys.stderr)
        return 1
    print(
        f"{args.out}: {known.isolates} isolates, {len(known.pairs)} (EPI_ISL, accession) rows, "
        f"{known.unpaired_entries} entries written without an accession; "
        f"source dated {known.source_date!r}, subtype {known.subtype!r}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
