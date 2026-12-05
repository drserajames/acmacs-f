"""A round's sequence pin: the matcher may use only the sequence records the round itself held.

A report rebuilt later must colour its figures as the round could, for the reports to be
comparable (Sarah, 4 Dec 2026). af's store keeps growing: records GISAID made visible after the
round, re-deposits, records under ids the round never saw. Matched to a table antigen, any of
them colours a virus the round drew uncoloured, or another way. The pin removes them from the
candidates BEFORE matching, like a withheld record (:func:`af.seq.matching.index_from_store`):
an antigen then falls to the record the round held, or stays unmatched, as it did then. A filter
after matching would leave the antigen matched to the later record and merely hide it.

What the round held is named data, one file per dataset, written from the round's own sequence
database (and any records it is known to have added before the report): columns
``epi_isl``, ``name``, ``ae_hash``, ``source``. A record is admitted when

- its EPI_ISL is listed, or
- its name and the ae hash of its aligned sequence (:mod:`af.seq.ae_hash`) are listed together.

Both keys are needed. A database records some sequences with no EPI_ISL, which only the name and
hash can hold. The same virus may be held under one EPI_ISL by the round and under another
(a twin id) by the store, and the EPI_ISL key keeps neither twin alone; the name and hash key
admits the store's record when its sequence is the one the round held. The hash alone is not a
key: identical HA sequences belong to different viruses, so it would admit viruses the round
did not hold.

Names are compared by :func:`name_key`: subtype prefix, case, punctuation and the leading zeros
of each number dropped, so ``X/25-0901/2025`` and ``x/25-901/2025`` are one name. The
database and GISAID pad lab numbers differently; nothing else is folded.

The pin is described by one manifest (TOML): ``[datasets]`` maps each dataset the matcher reads
to its file, relative to the manifest. A dataset the matcher reads with no file is an error
(design rule 4), and so is a file that admits nothing (design rule 1).
"""

from __future__ import annotations

import csv
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from af.seq.ae_hash import ae_hash
from af.store import ExternalInput

COLUMNS = ("epi_isl", "name", "ae_hash", "source")
AE_HASH = re.compile(r"^[0-9A-F]{8}$")
_SUBTYPE_PREFIX = re.compile(r"^(?:A\([^)]*\)|A|B)/")
_LEADING_ZEROS = re.compile(r"(?<![0-9])0+(?=[0-9])")
_NOT_WORD = re.compile(r"[\W_]+")


def name_key(name: str) -> str:
    """A virus name as the pin compares it (see the module docstring). Letters and digits of
    any script are kept, so names written in two scripts stay apart."""
    upper = _SUBTYPE_PREFIX.sub("", name.strip().upper())
    return _NOT_WORD.sub("", _LEADING_ZEROS.sub("", upper))


@dataclass(frozen=True)
class DatasetPin:
    """What one dataset's pin file admits."""

    dataset: str
    path: Path
    epi_isls: frozenset[str]
    name_hashes: frozenset[tuple[str, str]]  # (name_key, ae hash)
    rows: int

    def admits(self, epi_isl: str, name: str | None, nuc_aligned: str | None) -> str | None:
        """Which key admits this record, ``"epi_isl"`` or ``"name+hash"``, or None.

        The hash is computed only when the EPI_ISL is not listed: most records are admitted by
        it, and hashing is the slow part."""
        if epi_isl in self.epi_isls:
            return "epi_isl"
        if (
            name
            and nuc_aligned
            and self.name_hashes
            and (name_key(name), ae_hash(nuc_aligned)) in self.name_hashes
        ):
            return "name+hash"
        return None


@dataclass(frozen=True)
class RoundPin:
    """A round's pin: one :class:`DatasetPin` per dataset, from the manifest at ``manifest``."""

    manifest: Path
    datasets: Mapping[str, DatasetPin]

    def for_dataset(self, dataset: str) -> DatasetPin:
        """The dataset's pin. A dataset the manifest does not name is an error: the matcher
        would read it unpinned, a different join, not a smaller one."""
        if dataset not in self.datasets:
            raise ValueError(
                f"{self.manifest}: no pin file for dataset {dataset!r} "
                f"(pinned: {', '.join(sorted(self.datasets))})"
            )
        return self.datasets[dataset]

    def inputs(self) -> tuple[ExternalInput, ...]:
        """The manifest and every file it names, for provenance."""
        files = [self.manifest, *(p.path for _, p in sorted(self.datasets.items()))]
        return tuple(ExternalInput.of(path) for path in files)

    def counts(self) -> dict[str, int]:
        """Rows per dataset file."""
        return {f"pin.{d}": p.rows for d, p in sorted(self.datasets.items())}


def read_dataset_pin(dataset: str, path: Path) -> DatasetPin:
    """One pin file. Every row must give an EPI_ISL, or a name with an ae hash, or both."""
    if not path.is_file():
        raise FileNotFoundError(f"pin file for {dataset!r} missing: {path}")
    lines = [line for line in path.read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.startswith("#")]  # fmt: skip
    reader = csv.DictReader(lines, delimiter="\t")
    if tuple(reader.fieldnames or ()) != COLUMNS:
        raise ValueError(f"{path}: columns {reader.fieldnames}, expected {list(COLUMNS)}")
    epi_isls: set[str] = set()
    name_hashes: set[tuple[str, str]] = set()
    rows = 0
    for n, row in enumerate(reader, start=2):
        epi, name, hash_ = (row[c].strip() for c in ("epi_isl", "name", "ae_hash"))
        if hash_ and not AE_HASH.match(hash_):
            raise ValueError(f"{path}:{n}: ae_hash {hash_!r} is not 8 upper-case hex digits")
        if bool(name) != bool(hash_):
            raise ValueError(f"{path}:{n}: a name needs its ae_hash and an ae_hash its name")
        if not (epi or name):
            raise ValueError(f"{path}:{n}: neither an EPI_ISL nor a name and ae_hash")
        if epi:
            epi_isls.add(epi)
        if name:
            name_hashes.add((name_key(name), hash_))
        rows += 1
    if not rows:
        raise ValueError(f"{path}: pin file for {dataset!r} has no rows")
    return DatasetPin(dataset, path, frozenset(epi_isls), frozenset(name_hashes), rows)


def read_round_pin(manifest: Path) -> RoundPin:
    """The manifest and every dataset file it names; any missing file is fatal."""
    if not manifest.is_file():
        raise FileNotFoundError(f"sequence pin manifest missing: {manifest}")
    data = tomllib.loads(manifest.read_text(encoding="utf-8"))
    files = data.get("datasets")
    if not isinstance(files, dict) or not files:
        raise ValueError(f"{manifest}: [datasets] must map each dataset to its pin file")
    if unknown := sorted(set(data) - {"datasets", "round", "reason"}):
        raise ValueError(f"{manifest}: unknown keys {unknown}")
    return RoundPin(
        manifest,
        {d: read_dataset_pin(d, manifest.parent / str(f)) for d, f in sorted(files.items())},
    )
