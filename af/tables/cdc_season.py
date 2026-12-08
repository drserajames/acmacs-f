"""Read CDC's older per-season titre exports (fludata ``HITest_<season>_titers.tsv``).

Used only where the main TSV does not reach: Sarah (25 Sep 2026) chose this file for CDC's
Aug 2019 H1 tests, just before the main TSV starts. What is read is set by
``season_files.tsv`` rules (file, subtype, date range); rows outside every rule are skipped
and counted, and a rule that selects nothing is an error.

These files differ from the main TSV, and the differences are stated, not papered over:

- **No test_id.** A table is one (assay_date, subtype, assay-type); the rule row's
  ``table_key`` column names this. Two tests on one day with the same subtype and assay
  cannot be told apart and become one table.
- **No not-for-use flags.** Every row is read as reportable; each table's ``meta`` says
  ``"not_for_use_flags": "absent in source"`` and the run reports the count.
- **No row positions.** The main TSV's ``ag_position`` lets its reader keep repeat rows of
  one antigen apart (Sarah, 8 Dec 2026); these files have no such column, so several readings
  of one antigen and serum cannot be placed in rows and stay pooled in one cell. Each table
  that pools any says so in a warning, with the count: it is never silent.
- **No harvest dates**, so ``passage_date`` is empty. Antigens therefore do not match the
  same virus in main-TSV tables (whose passages carry a harvest date) under ae's identity.
  A rule row with ``harvest_dates`` = ``from-tsv`` joins them (Sarah, Q83 (a); see
  ``join_harvest_dates``): a season antigen takes the harvest date the main TSV gives the
  same name and passage, a serum the one it gives the same name, passage and lot.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
from collections import Counter
from pathlib import Path

from af.util.subtypes import subtypes

from . import aliases
from .cdc import LAB, SUBTYPES, CDCFormatError, ReadResult, _titre_order, named, token_titre
from .model import Antigen, Serum, Table
from .passage import PassageParser
from .rules import Rule, Rules

COLUMNS = [
    "virus_cdc_id",
    "virus_strain",
    "virus_collection_date",
    "virus_strain_passage",
    "serum_strain",
    "ferret_id",
    "lot #",
    "serum_antigen_passage",
    "assay_date",
    "subtype",
    "titer",
    "assay-type",
    "reported_by_fra",
    "tested_by_fra",
]
# CDC's 2015-16 file has no lot column: its sera carry only ferret ids, and get the lot of the
# same serum (name + passage) in the main tables by join_lots
COLUMNS_NO_LOT = [c for c in COLUMNS if c != "lot #"]
ASSAYS = {"HI": "HI", "FRA": "FRA"}
KEY = "assay_date+subtype+assay-type"  # the only table_key this reader implements
# the only harvest_dates value: see join_harvest_dates. It predates the workbooks, which the
# join now reads too (the 2013-19 B/Vic tables); the name is kept so the rules need no change
JOIN = "from-tsv"


def read(path: Path, rules: Rules) -> ReadResult:
    data = path.read_bytes()
    lines, rejoined = _records(data.decode("utf-8").splitlines(), path)
    reader = csv.DictReader(lines, delimiter="\t", quoting=csv.QUOTE_NONE)
    header = reader.fieldnames or []
    if sorted(header) not in (sorted(COLUMNS), sorted(COLUMNS_NO_LOT)):
        raise CDCFormatError(f"{path}: columns {header} are not the season-file columns")
    selected = [r for r in rules.season_files.rules if r["file"] == path.name]
    if not selected:
        raise CDCFormatError(f"{path.name}: no season_files rule names this file")
    for rule in selected:
        if rule["table_key"] != KEY:
            raise CDCFormatError(f"{rule.where}: table_key {rule['table_key']!r}; only {KEY!r}")
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    result = ReadResult(tables=[], rows=0)
    if rejoined:
        result.dropped["records rejoined (a line break inside a field)"] = rejoined
    for no, row in enumerate(reader, start=2):
        row = {k: (v or "").strip() for k, v in row.items()}
        row.setdefault("lot #", "")
        row["_line"] = str(no)
        matched = _rule_for(row, selected)
        if matched is None:
            result.dropped["rows: outside season_files scope"] += 1
            continue
        matched.hits += 1
        result.rows += 1
        groups.setdefault((row["assay_date"], row["subtype"], row["assay-type"]), []).append(row)
    result.dropped["rows: read with no not-for-use flags (absent in source)"] = result.rows
    provenance = {
        "file": str(path),
        "sha256": hashlib.sha256(data).hexdigest(),
        "reader": "af.tables.cdc_season",
    }
    for key in sorted(groups):
        try:
            table = _make_table(path.name, key, groups[key], rules)
        except CDCFormatError as err:
            result.errors.append(f"{path.name} {key}: {err}")
            continue
        scope = _rule_for(groups[key][0], selected)
        if scope is not None and (join := scope.values.get("harvest_dates", "")):
            if join != JOIN:
                result.errors.append(f"{scope.where}: harvest_dates {join!r}; only {JOIN!r}")
            table.meta["harvest_dates"] = join
        table.provenance = dict(provenance)
        if problems := table.check() or aliases.check_titres(table, rules):
            result.errors.extend(f"{path.name} {key}: {p}" for p in problems)
        result.tables.append(table)
    return result


def _records(lines: list[str], path: Path) -> tuple[list[str], int]:
    """Physical lines -> records. Some records in these exports have a line break inside a
    strain name; such a record arrives as two lines whose tab-separated fields add up to the
    header's count. They are rejoined (without the break) and counted; anything else that
    does not have the header's field count is an error."""
    width = len(lines[0].split("\t"))
    out, rejoined, pending = [lines[0]], 0, ""
    for no, line in enumerate(lines[1:], start=2):
        record = pending + line
        fields = len(record.split("\t"))
        if fields < width:
            pending = record
            continue
        if fields > width:
            raise CDCFormatError(f"{path}:{no}: {fields} fields, expected {width}")
        rejoined += bool(pending)
        pending = ""
        out.append(record)
    if pending:
        raise CDCFormatError(f"{path}: the file ends inside a record")
    return out, rejoined


def _rule_for(row: dict[str, str], rules: list[Rule]) -> Rule | None:
    try:
        day = dt.date.fromisoformat(row["assay_date"])
    except ValueError:
        raise CDCFormatError(f"line {row['_line']}: assay_date {row['assay_date']!r}") from None
    for rule in rules:
        low, high = dt.date.fromisoformat(rule["date_from"]), dt.date.fromisoformat(rule["date_to"])
        if row["subtype"] == rule["subtype"] and low <= day <= high:
            return rule
    return None


#: the warning for readings pooled because the file has no row positions (af.tables.warnings)
POOLED_NO_ROWS = "cells hold several readings this file cannot place in rows (no row positions)"


def _make_table(
    file: str, key: tuple[str, str, str], rows: list[dict[str, str]], rules: Rules
) -> Table:
    date, test_subtype, assay_raw = key
    if test_subtype not in SUBTYPES or assay_raw not in ASSAYS:
        raise CDCFormatError(f"unknown subtype/assay {test_subtype!r}/{assay_raw!r}")
    subtype, lineage = SUBTYPES[test_subtype]
    prefix = subtypes().group_prefix(subtype, lineage)
    assay = ASSAYS[assay_raw]
    default = rules.table_defaults.lookup(lab=LAB, subtype=subtype, assay=assay)
    if default is None:
        raise CDCFormatError(f"no table_defaults rule for {LAB} {subtype} {assay}")
    rbc = "" if default["rbc"] == "-" else default["rbc"]
    group = "-".join(p for p in (prefix, assay.lower(), rbc, LAB.lower()) if p)
    passages = PassageParser(rules.passage_tokens, LAB)
    warnings: list[str] = []
    dropped: Counter[str] = Counter()
    antigens: dict[tuple[str, ...], Antigen] = {}
    sera: dict[tuple[str, ...], Serum] = {}
    cells: dict[tuple[tuple[str, ...], tuple[str, ...]], list[str]] = {}
    for row in rows:
        lot = row["lot #"].replace(";", ",").replace(", ", ",")
        rule = rules.control_sera.find(row["lot #"], lab=LAB)
        if rule is not None and rule["action"] == "drop":
            dropped["rows: control serum"] += 1
            continue
        ag_key = (row["virus_strain"], row["virus_strain_passage"], row["virus_cdc_id"])
        sr_key = (row["serum_strain"], lot or "ferret " + row["ferret_id"])
        if ag_key not in antigens:
            antigens[ag_key] = _antigen(row, subtype, lineage, rules, passages, warnings)
        if sr_key not in sera:
            sera[sr_key] = _serum(row, subtype, lineage, lot, rules, passages, warnings)
            if rule is not None and rule["action"] == "species":
                sera[sr_key].species = rule["value"]
        titre = _titre(row, assay, rules)
        if titre is not None:
            cells.setdefault((ag_key, sr_key), []).append(titre)
    if pooled := sum(1 for readings in cells.values() if len(readings) > 1):
        warnings.append(f"{pooled} {POOLED_NO_ROWS}")
    ag_keys = [k for k in antigens if any((k, s) in cells for s in sera)]
    sr_keys = [s for s in sera if any((a, s) in cells for a in antigens)]
    return Table(
        table_id="",
        group=group,
        lab=LAB,
        subtype=subtype,
        lineage=lineage,
        assay=assay,
        rbc=rbc,
        date=dt.date.fromisoformat(date).isoformat(),
        date_suffix=0,
        source_key=f"CDC season file {file} {date} {test_subtype} {assay_raw}",
        antigens=[antigens[k] for k in ag_keys],
        sera=[sera[k] for k in sr_keys],
        titres=[
            [sorted(cells.get((a, s), []), key=_titre_order) for s in sr_keys] for a in ag_keys
        ],
        meta={"file": file, "not_for_use_flags": "absent in source", "test_id": "absent in source"},
        dropped=dict(sorted((k, v) for k, v in dropped.items() if v)),
        warnings=sorted(set(warnings)),
    )


def _antigen(
    row: dict[str, str],
    subtype: str,
    lineage: str,
    rules: Rules,
    passages: PassageParser,
    warnings: list[str],
) -> Antigen:
    name, renamed, passage = named(
        rules,
        row["virus_strain"],
        row["virus_strain_passage"],
        subtype=subtype,
        applies_to="antigen",
        passages=passages,
        warnings=warnings,
    )
    antigen = Antigen(
        name=name.name,
        raw_name=row["virus_strain"],
        passage=passage,
        passage_class=passages.passage_class(passage),
        date=dt.date.fromisoformat(row["virus_collection_date"]).isoformat()
        if row["virus_collection_date"]
        else None,
        lab_ids=[f"CDC#{row['virus_cdc_id']}"],
        reassortant=name.reassortant,
        annotations=name.annotations,
        lineage=lineage,
        source={"virus_strain_passage": row["virus_strain_passage"]},
    )
    if renamed:
        antigen.source[aliases.SOURCE_KEY] = renamed
    return antigen


def _serum(
    row: dict[str, str],
    subtype: str,
    lineage: str,
    lot: str,
    rules: Rules,
    passages: PassageParser,
    warnings: list[str],
) -> Serum:
    name, renamed, passage = named(
        rules,
        row["serum_strain"],
        row["serum_antigen_passage"],
        subtype=subtype,
        applies_to="serum",
        passages=passages,
        warnings=warnings,
    )
    serum = Serum(
        name=name.name,
        raw_name=row["serum_strain"],
        serum_id=f"CDC {lot}" if lot else "",  # no lot column: join_lots
        passage=passage,
        passage_class=passages.passage_class(passage),
        reassortant=name.reassortant,
        annotations=name.annotations,
        lineage=lineage,
        source={"ferret_id": row["ferret_id"], "lot": row["lot #"]},
    )
    if renamed:
        serum.source[aliases.SOURCE_KEY] = renamed
    return serum


def _titre(row: dict[str, str], assay: str, rules: Rules) -> str | None:
    raw = row["titer"]
    found, titre = token_titre(raw, assay, rules)
    if found:
        return titre
    if raw.isdigit() and int(raw) >= 10:
        return raw
    raise CDCFormatError(f"line {row['_line']}: titre {raw!r} matches no titre_tokens rule")


def join_lots(season: list[Table], main: list[Table]) -> Counter[str]:
    """A serum from a file with no lot column (CDC's 2015-16 season file) takes the lot of
    the same serum, name and passage, in the main tables: the lot in use in the latest main
    table on or before the season test. A serum the main tables never have, or have under two
    lots in that table, keeps no id."""
    used: dict[tuple[str, str], list[tuple[str, set[str]]]] = {}
    for table in main:
        lots: dict[tuple[str, str], set[str]] = {}
        for sr in table.sera:
            if sr.serum_id:
                lots.setdefault((sr.name, sr.passage), set()).add(sr.serum_id)
        for key, ids in lots.items():
            used.setdefault(key, []).append((table.date, ids))
    counts: Counter[str] = Counter()
    for table in season:
        for sr in table.sera:
            if sr.serum_id:
                continue
            earlier = sorted(e for e in used.get((sr.name, sr.passage), []) if e[0] <= table.date)
            if not earlier or len(earlier[-1][1]) != 1:
                counts["sera: no lot (none, or two, in the main tables)"] += 1
                continue
            date, (serum_id,) = earlier[-1][0], earlier[-1][1]
            sr.serum_id = serum_id
            sr.source["lot_from"] = f"main table {date}, name+passage"
            counts["sera: lot from the main tables"] += 1
    return counts


def join_harvest_dates(season: list[Table], main: list[Table]) -> Counter[str]:
    """Give the season tables that ask for it (``meta["harvest_dates"]``) the harvest dates
    of the main tables, CDC's TSV and its workbooks, so that their reference antigens and
    sera are the same points as in the main tables around them (Sarah, Q83 (a)). An antigen
    matches on name and passage, a serum on name, passage and lot (serum id). When the main
    tables have several harvest dates for a point, the latest on or before the season test
    is the stock in use then; a point they do not have, or have only harvested later, keeps
    no date. Each joined point records it, and where the date came from, in its ``source``;
    the counts are returned for the run's report."""
    Dates = dict[str, str]  # harvest date -> "CDC TSV" or "CDC workbook"
    antigen_dates: dict[tuple[str, str], Dates] = {}
    serum_dates: dict[tuple[str, str, str], Dates] = {}
    for table in main:
        origin = "CDC workbook" if " xlsx " in table.source_key else "CDC TSV"
        for a in table.antigens:
            if a.passage_date:
                antigen_dates.setdefault((a.name, a.passage), {}).setdefault(a.passage_date, origin)
        for sr in table.sera:
            if sr.passage_date:
                key = (sr.name, sr.passage, sr.serum_id)
                serum_dates.setdefault(key, {}).setdefault(sr.passage_date, origin)
    counts: Counter[str] = Counter()
    for table in season:
        if table.meta.get("harvest_dates") != JOIN:
            continue
        points: list[tuple[Antigen | Serum, Dates]] = [
            (a, antigen_dates.get((a.name, a.passage), {})) for a in table.antigens
        ]
        points += [
            (sr, serum_dates.get((sr.name, sr.passage, sr.serum_id), {})) for sr in table.sera
        ]
        for point, dates in points:
            kind = "antigens" if isinstance(point, Antigen) else "sera"
            earlier = sorted(d for d in dates if d <= table.date)
            if point.passage_date or not earlier:
                counts[f"{kind}: no harvest date in the main tables"] += 1
                continue
            point.passage_date = earlier[-1]
            point.source["passage_date_from"] = (
                dates[earlier[-1]]
                + ", "
                + ("name+passage" if kind == "antigens" else "name+passage+lot")
                + ("" if len(dates) == 1 else f", latest of {len(dates)} on or before the test")
            )
            counts[f"{kind}: harvest date from the {dates[earlier[-1]]}"] += 1
    return counts
