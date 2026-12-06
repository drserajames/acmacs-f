"""Read one GISAID pull: the metadata workbook and the sequences, joined.

A pull is a download of one subtype over one submission-date window, as
gisaid-extractor leaves it: a FASTA of sequences and a metadata workbook. Those two
files say different things, and af needs both.

**The workbook is authoritative for metadata, the FASTA for sequence.** This is not a
preference. GISAID expands a partial collection date to 1 January *in the defline it
serves*, so a virus whose submitter stated only a year arrives in the FASTA as
1 January and is then indistinguishable from one genuinely collected that day. The
workbook keeps what was stated. Anything built from deflines — including the old
pipeline — inherits the expansion, which is where the false 1-January cluster on a
tree's time axis comes from. The workbook also carries the host, the structured
location and the embargo column, none of which are in the defline at all.

The workbook has one row per **isolate**; the FASTA has one record per **sequence**.
An isolate can carry more than one HA sequence, so the join is one-to-many and the
key is (EPI_ISL, segment accession) — EPI_ISL alone is not unique.
"""

from __future__ import annotations

import datetime
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from af.seq import names
from af.seq.dates import CollectionDate, DateProblem, Precision
from af.seq.dates import parse as parse_date

#: Defline key for the segment accession, which is the per-sequence half of the key.
ACCESSION_KEY = "o"
#: Defline key for the isolate id.
ISOLATE_KEY = "a"
#: Defline key for the collection date. Read only to *check* the workbook, never to use.
DEFLINE_DATE_KEY = "e"
#: Defline keys for the labs. The workbook has no lab columns at all (measured on all 60
#: workbooks of the definitive set, 25 Sep 2026), so these are the only source.
ORIGINATING_LAB_KEY = "j"
SUBMITTING_LAB_KEY = "k"

#: Workbook columns af reads. A workbook without one of them is refused: reading it with a
#: default would give every record an empty host, location or date, silently.
REQUIRED_COLUMNS = (
    "Isolate_Id",
    "Collection_Date",
    "Subtype",
    "Lineage",
    "Host",
    "Passage_History",
    "Location",
    "Submission_Date",
)
#: Present only in workbooks whose window holds embargoed records, so its absence means
#: "none embargoed": all 202 embargoed isolates of the definitive set are in the 10 of 60
#: workbooks that have it, each with a date, and no other row has a value (25 Sep 2026).
EMBARGO_COLUMN = "Publishing_Embargo_Until"
#: In every one of the 63 workbooks under gisaid-extractor/out (25 Sep 2026), but not
#: required: it is not needed to place, date or align a record.
UPDATE_COLUMN = "Update_Date"

#: No influenza virus was sampled before this (the oldest sequenced are from 1918), and a
#: bare year read as an Excel serial day lands before it for any year below 3652.
EXCEL_SERIAL_BEFORE = datetime.date(1910, 1, 1)

#: A name's year may legitimately be one ahead of the collection year: a virus collected late in a
#: season is named for the season it belongs to. Counted apart from the rest, because most
#: disagreements are this (measured: 1,977 of 3,016) and mixing them buries the real ones
#: (DECISIONS 25 Sep: report, bucketed by category and submitting lab).
SEASON_NAMING_MONTHS = (11, 12)
NAME_YEAR_SEASON = "date.name-year-season"  # name a year ahead, collected November or December
NAME_YEAR_DIFFERS = "date.name-year-differs"  # any other disagreement: the ones worth reading
# the name was written with a two-digit year, given its century by the collection year
NAME_YEAR_TWO_DIGIT = "date.name-year-two-digit"
#: The name came with a leading part before a complete name of the record's own type (a
#: submitter's sample id, ``<id>/A/<location>/<isolate>/<year>``), and that part was dropped.
#: A flag, not a name.* problem: the name that is kept parses cleanly (OWED 62 a).
NAME_PREFIX_DROPPED = "curation.name-prefix-dropped"
#: Flags for what reading a deposited sequence changed (Q434, Sarah 5 Dec 2026; see
#: :func:`clean_nucleotides`). Flags, not problems: the sequence that is kept is a sequence.
LABEL_DROPPED = "sequence.label-dropped"
X_READ_AS_N = "sequence.x-read-as-n"
STRAY_READ_AS_N = "sequence.stray-letter-read-as-n"
#: IUPAC nucleotide codes (a base, a stated ambiguity, N for not known) and a gap.
NUCLEOTIDE_CODES = frozenset("ACGTRYKMSWBDHVN-")
#: Where a sequence proper starts: the first run of this many unambiguous bases.
_SEQUENCE_START = re.compile(r"[ACGT]{20}")

_XL_DATE = 3  # xlrd.XL_CELL_DATE
_FIELD = re.compile(r"_\|_|\|")
_UNKNOWN = re.compile(r"N")
_AMBIGUOUS = re.compile(r"[^ACGTN]")  # R, Y, W … : a stated ambiguity, unlike N


class PullError(RuntimeError):
    """A pull that cannot be read as a consistent pair of files."""


@dataclass(frozen=True)
class SequenceRecord:
    """One sequence and the isolate metadata that belongs with it."""

    epi_isl: str
    accession: str
    gisaid_name: str
    name: str
    nucleotides: str
    collection_date: CollectionDate | None
    subtype: str
    lineage: str
    host: str
    passage: str
    location: str
    originating_lab: str
    submitting_lab: str
    submission_date: str
    embargoed_until: str
    update_date: str = ""  # GISAID leaves it blank on records never updated
    problems: tuple[str, ...] = ()

    @property
    def key(self) -> tuple[str, str]:
        return (self.epi_isl, self.accession)


def name_year_category(name: str, collection: datetime.date, precision: str) -> str | None:
    """Which bucket a name-year/collection-year disagreement falls in, or None if they agree.

    ``name`` is the normalised name; its year is the last part. Only the year is compared: a
    day-precision date is not needed, and a year-precision date has nothing finer to compare.
    """
    parts = name.split("/")
    if len(parts) != 4 or not parts[3].isdigit():
        return None  # a name whose shape is already a problem: name.* covers it
    stated = int(parts[3])
    if stated == collection.year:
        return None
    if stated == collection.year + 1 and (
        precision != "year" and collection.month in SEASON_NAMING_MONTHS
    ):
        return NAME_YEAR_SEASON
    return NAME_YEAR_DIFFERS


@dataclass
class PullCounts:
    """What a read of one pull did, so a step can report it (design rule 1 and 3)."""

    sequences: int = 0
    isolates: int = 0
    uracil_converted: int = 0
    date_precision: Counter[str] = field(default_factory=Counter)
    defline_date_differs: int = 0
    defline_date_conflicts: int = 0
    unreadable_date: int = 0
    excel_serial_date: int = 0
    #: (category, submitting lab) -> records, so a one-lab one-month batch shows as a batch.
    name_year: Counter[tuple[str, str]] = field(default_factory=Counter)
    name_problems: Counter[str] = field(default_factory=Counter)
    name_two_digit_year: int = 0  # names whose two-digit year was given its century
    name_prefix_dropped: int = 0  # names kept without a leading part (NAME_PREFIX_DROPPED)
    #: N, i.e. "not known". Counted apart from R/Y/W…, which state a real ambiguity;
    #: Nextclade's QC treats the two differently and so must any threshold of ours.
    unknown_bases: int = 0
    ambiguous_bases: int = 0
    #: records changed by clean_nucleotides' rules (Q434), each also flagged on the record
    label_dropped: int = 0
    x_read_as_n: int = 0
    stray_read_as_n: int = 0

    def to_json(self) -> dict[str, object]:
        return {
            "sequences": self.sequences,
            "isolates": self.isolates,
            "uracil_converted": self.uracil_converted,
            "date_precision": dict(self.date_precision),
            "defline_date_differs": self.defline_date_differs,
            "defline_date_conflicts": self.defline_date_conflicts,
            "unreadable_date": self.unreadable_date,
            "excel_serial_date": self.excel_serial_date,
            "name_year": {f"{c}\t{lab}": n for (c, lab), n in sorted(self.name_year.items())},
            "name_problems": dict(self.name_problems),
            "name_two_digit_year": self.name_two_digit_year,
            "unknown_bases": self.unknown_bases,
            "ambiguous_bases": self.ambiguous_bases,
            # only when it happened, so a pull without such names reports what it did before
            **(
                {"name_prefix_dropped": self.name_prefix_dropped}
                if self.name_prefix_dropped
                else {}
            ),
            **{
                key: value
                for key, value in (
                    ("label_dropped", self.label_dropped),
                    ("x_read_as_n", self.x_read_as_n),
                    ("stray_read_as_n", self.stray_read_as_n),
                )
                if value
            },
        }


@dataclass
class Workbook:
    """The rows of one metadata workbook, as text, and what reading them changed."""

    rows: list[dict[str, str]]
    #: Cells whose value held a line break, per column. Older records carry them inside
    #: field values (e.g. a passage history over two lines); they are joined with a space.
    line_breaks: Counter[str] = field(default_factory=Counter)


def read_workbook(path: Path) -> Workbook:
    """Read GISAID's metadata workbook (legacy ``.xls``): first sheet, first row the header.

    Every value is returned as text. GISAID writes dates as text, never as Excel date
    cells (none in the 315,267 rows of the definitive set), and a date cell is refused
    here rather than converted: an Excel serial is exactly how a bare year becomes 1905.
    """
    import xlrd  # the only xls reader; imported here so af imports without it

    sheet = xlrd.open_workbook(str(path), on_demand=True).sheet_by_index(0)
    header = [str(cell.value).strip() for cell in sheet.row(0)]
    return rows_from_cells(header, (sheet.row(index) for index in range(1, sheet.nrows)), path)


def rows_from_cells(header: Sequence[str], rows: Iterable[Sequence[Any]], source: Path) -> Workbook:
    """Turn ``xlrd`` cells into text rows; separated from :func:`read_workbook` for testing."""
    if len(set(header)) != len(header):
        raise PullError(f"{source}: repeated column names in the header")
    out = Workbook(rows=[])
    for number, cells in enumerate(rows, start=2):
        row: dict[str, str] = {}
        for column, cell in zip(header, cells, strict=False):
            row[column] = _cell_text(cell, column, number, source, out.line_breaks)
        out.rows.append(row)
    return out


def _cell_text(cell: Any, column: str, row: int, source: Path, line_breaks: Counter[str]) -> str:
    if cell.ctype == _XL_DATE:
        raise PullError(f"{source} row {row}, {column}: an Excel date cell; GISAID writes text")
    value = cell.value
    if isinstance(value, float):
        text = str(int(value)) if value.is_integer() else str(value)
    else:
        text = str(value)
    if "\n" in text or "\r" in text:
        line_breaks[column] += 1
        text = " ".join(part.strip() for part in text.splitlines() if part.strip())
    return text.strip()


def parse_defline(defline: str) -> tuple[str, dict[str, str]]:
    """Split a defline into its name and its ``key=value`` fields.

    GISAID is asked for ``_|_`` and sometimes returns ``|``, so both are accepted.
    """
    parts = _FIELD.split(defline.lstrip(">"))
    fields: dict[str, str] = {}
    for part in parts[1:]:
        if "=" in part:
            key, _, value = part.partition("=")
            fields[key.strip()] = value.strip()
    return parts[0].strip(), fields


def read_fasta(path: Path) -> Iterator[tuple[str, str]]:
    """Yield ``(defline, sequence)`` for a plain FASTA, or a brotli one (``.br``).

    gisaid-extractor keeps each pull's FASTA as ``.fas.br``, and the store keeps that file
    as delivered, so it is read without writing a decompressed copy anywhere.
    """
    if path.suffix == ".br":
        import brotli

        lines: Iterable[str] = brotli.decompress(path.read_bytes()).decode().splitlines()
    else:
        lines = path.read_text().splitlines()
    yield from _fasta_records(lines)


def _fasta_records(lines: Iterable[str]) -> Iterator[tuple[str, str]]:
    defline: str | None = None
    chunks: list[str] = []
    for line in lines:
        line = line.rstrip("\r\n")
        if line.startswith(">"):
            if defline is not None:
                yield defline, "".join(chunks)
            defline, chunks = line[1:], []
        elif defline is not None:
            chunks.append(line.strip())
    if defline is not None:
        yield defline, "".join(chunks)


def join(
    records: Iterable[tuple[str, str]],
    workbook_rows: Sequence[dict[str, str]],
    *,
    subtype: str | None = None,
) -> tuple[list[SequenceRecord], PullCounts]:
    """Join FASTA records to workbook rows on the isolate id.

    Every sequence must have a workbook row: without one af has no host, no structured
    location and no stated date precision, and silently keeping such a record would
    reintroduce exactly the defline-only metadata this module exists to avoid. Missing
    rows raise rather than being dropped (design rule 3).
    """
    _check_columns(workbook_rows)
    by_isolate = {row["Isolate_Id"].strip(): row for row in workbook_rows if row.get("Isolate_Id")}
    counts = PullCounts(isolates=len(by_isolate))
    out: list[SequenceRecord] = []
    missing: list[str] = []
    no_accession: list[str] = []

    for defline, sequence in records:
        gisaid_name, fields = parse_defline(defline)
        epi_isl = fields.get(ISOLATE_KEY, "")
        if not fields.get(ACCESSION_KEY, "").strip():
            # The accession is half the key. A header split across lines (older records)
            # loses its later fields, and an empty accession would still make a valid-looking
            # key, so this is fatal rather than defaulted.
            no_accession.append(epi_isl or gisaid_name)
            continue
        row = by_isolate.get(epi_isl)
        if row is None:
            missing.append(epi_isl or gisaid_name)
            continue

        counts.sequences += 1
        cleaned = clean_nucleotides(sequence)
        nucleotides = cleaned.nucleotides
        counts.uracil_converted += cleaned.uracil_converted
        counts.unknown_bases += len(_UNKNOWN.findall(nucleotides))
        counts.ambiguous_bases += len(_AMBIGUOUS.findall(nucleotides))

        problems: list[str] = []
        for changed, flag, counter in (
            (cleaned.label, LABEL_DROPPED, "label_dropped"),
            (cleaned.x_as_n, X_READ_AS_N, "x_read_as_n"),
            (cleaned.stray_as_n, STRAY_READ_AS_N, "stray_read_as_n"),
        ):
            if changed:
                problems.append(flag)
                setattr(counts, counter, getattr(counts, counter) + 1)
        collection_date = None
        stated = row.get("Collection_Date", "").strip()
        try:
            collection_date = parse_date(stated)
        except DateProblem:
            counts.unreadable_date += 1
            problems.append("date.unreadable")
        else:
            counts.date_precision[collection_date.precision.value] += 1
            if collection_date.first < EXCEL_SERIAL_BEFORE:
                # A bare year typed into an Excel date cell and shown as a date: 2024 is
                # serial day 2024, 1905-07-16. Flagged and kept as stated until the
                # reading rule is decided (QUESTIONS Q22); never silently reinterpreted.
                counts.excel_serial_date += 1
                problems.append("date.excel-serial")
            if fields.get(DEFLINE_DATE_KEY, "").strip() != str(collection_date):
                # Expected for every partial date: the defline says 1 January where the
                # workbook says a month or a year. Counted, not a problem.
                counts.defline_date_differs += 1
                if collection_date.precision is Precision.DAY:
                    # Not a precision difference: GISAID's two files state different days
                    # (1 of 288,183 in the definitive set). The workbook is still used.
                    counts.defline_date_conflicts += 1
                    problems.append("date.defline-conflict")

        # The collection year chooses a two-digit name year's century; an Excel-serial date
        # is not a collection year, so such a name keeps its two digits and its name.year.
        collected = (
            collection_date.first.year
            if collection_date is not None and "date.excel-serial" not in problems
            else None
        )
        name, dropped = _name(gisaid_name, subtype, collected)
        if dropped:
            counts.name_prefix_dropped += 1
            problems.append(NAME_PREFIX_DROPPED)
        for problem in name.problems:
            counts.name_problems[problem] += 1
        problems.extend(name.problems)
        if name.two_digit_year:
            # A flag, not a name problem: the name parses, and records with a name.* problem
            # are kept out of the new-locations review (af.seq.build).
            counts.name_two_digit_year += 1
            problems.append(NAME_YEAR_TWO_DIGIT)

        if collection_date is not None:
            # The name's year against the collection year (task 2.8; DECISIONS 25 Sep: report,
            # bucketed, never exclude). Both buckets are flags, so a consumer can tell the
            # ordinary season convention from a date worth reading.
            category = name_year_category(
                name.name, collection_date.first, collection_date.precision.value
            )
            if category is not None:
                counts.name_year[(category, row.get("Submitting_Lab", "").strip())] += 1
                problems.append(category)

        out.append(
            SequenceRecord(
                epi_isl=epi_isl,
                accession=fields.get(ACCESSION_KEY, "").strip(),
                gisaid_name=gisaid_name,
                name=name.name,
                nucleotides=nucleotides,
                collection_date=collection_date,
                subtype=row["Subtype"].strip(),
                lineage=row["Lineage"].strip(),
                host=row["Host"].strip(),
                passage=row["Passage_History"].strip(),
                location=row["Location"].strip(),
                originating_lab=fields.get(ORIGINATING_LAB_KEY, "").strip(),
                submitting_lab=fields.get(SUBMITTING_LAB_KEY, "").strip(),
                submission_date=row["Submission_Date"].strip(),
                embargoed_until=row.get(EMBARGO_COLUMN, "").strip(),
                update_date=row.get(UPDATE_COLUMN, "").strip(),
                problems=tuple(problems),
            )
        )

    if no_accession:
        shown = ", ".join(sorted(no_accession)[:5])
        raise PullError(
            f"{len(no_accession)} defline(s) have no segment accession ({ACCESSION_KEY}=), so"
            f" they have no store key; a header broken across lines? {shown}"
            f"{' …' if len(no_accession) > 5 else ''}"
        )
    if missing:
        shown = ", ".join(sorted(missing)[:5])
        raise PullError(
            f"{len(missing)} sequence(s) have no metadata row, so their host, location and"
            f" date precision are unknowable: {shown}"
            f"{' …' if len(missing) > 5 else ''}"
        )
    _check_keys_unique(out)
    return out, counts


def _check_columns(workbook_rows: Sequence[Mapping[str, str]]) -> None:
    present: set[str] = set().union(*workbook_rows) if workbook_rows else set()
    missing = [column for column in REQUIRED_COLUMNS if column not in present]
    if workbook_rows and missing:
        raise PullError(f"workbook has no column(s) {missing}; af reads them for every record")


def _check_keys_unique(records: Sequence[SequenceRecord]) -> None:
    """(EPI_ISL, accession) must identify one sequence: it is the store's key."""
    seen = Counter(record.key for record in records)
    repeated = [key for key, n in seen.items() if n > 1]
    if repeated:
        shown = ", ".join(f"{epi}/{acc}" for epi, acc in sorted(repeated)[:5])
        raise PullError(
            f"{len(repeated)} (isolate, accession) key(s) appear more than once: {shown}"
        )


def _name(gisaid_name: str, subtype: str | None, collected: int | None) -> tuple[names.Name, bool]:
    """The record's normalised name, and whether a leading part was dropped to get it.

    A name whose first part is not a type is kept as it came, with its problems, unless what
    follows that part is a complete name with no problem at all, of the record's own type: then
    the first part is someone's prefix (a sample id before the strain name) and the strain name
    is unambiguous. Anything less stays flagged; nothing is guessed (af.seq.names). Without the
    pull's subtype the type cannot be checked, so nothing is dropped.
    """
    name = names.normalise(gisaid_name, subtype, collected=collected)
    if subtype is None or names.TYPE_UNKNOWN not in name.problems or "/" not in gisaid_name:
        return name, False
    rest = names.normalise(gisaid_name.split("/", 1)[1], subtype, collected=collected)
    if rest.problems:
        return name, False
    return rest, True


@dataclass(frozen=True)
class Cleaned:
    """A deposited sequence as af reads it, and what reading it changed."""

    nucleotides: str
    uracil_converted: bool = False
    #: the text dropped from the front ("" when none), kept for the record's report
    label: str = ""
    x_as_n: int = 0
    stray_as_n: int = 0


def clean_nucleotides(sequence: str) -> Cleaned:
    """Upper-case, write U as T, and read what is not a nucleotide (Q434, Sarah 5 Dec 2026).

    U as T: Nextclade refuses a sequence containing U and — worse — leaves it out of every
    output file while exiting 0, so an unconverted record would vanish silently.

    GISAID holds some sequences with text that is not a nucleotide, in its own copy
    (re-fetched 5 Dec 2026: every one still has it). Nextclade refuses them whole, so without
    these rules the record has no alignment. Each rule depends only on the characters, so a
    count can grow with new deposits but a rule never turns the other way:

    - Label: a deposit can begin with a label (a place name with its punctuation dropped)
      before the sequence. The lead is what comes before the first run of 20 unambiguous
      bases; if it holds a character that is not a nucleotide code (X aside, which is the next
      rule), the lead up to and including the last such character is dropped. Never past the
      lead, and not at all where there is no such run (that is not a sequence to rescue).
    - X: an X is an unknown base written the protein way, and is read as N.
    - Stray letters: any other character that is not a nucleotide code is read as N. A
      record with many is still caught by R3's unknown-aa limit, so there is no cap here.
    Each changed record is flagged (:data:`LABEL_DROPPED`, :data:`X_READ_AS_N`,
    :data:`STRAY_READ_AS_N`) and counted in the pull's report.
    """
    upper = sequence.upper().replace(" ", "")
    converted = "U" in upper
    if converted:
        upper = upper.replace("U", "T")
    label = ""
    if start := _SEQUENCE_START.search(upper):
        lead = upper[: start.start()]
        not_codes = [i for i, c in enumerate(lead) if c not in NUCLEOTIDE_CODES and c != "X"]
        if not_codes:
            cut = not_codes[-1] + 1
            label, upper = upper[:cut], upper[cut:]
    x_as_n = upper.count("X")
    if x_as_n:
        upper = upper.replace("X", "N")
    stray = sum(1 for c in upper if c not in NUCLEOTIDE_CODES)
    if stray:
        upper = "".join(c if c in NUCLEOTIDE_CODES else "N" for c in upper)
    return Cleaned(upper, converted, label, x_as_n, stray)
