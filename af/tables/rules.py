"""Curation rules as data: TSV tables in acmacs-f-data, one row per rule, each with evidence.

Why a table and not code: ae kept these rules as regexes in per-directory Python scripts,
applied unanchored and in chain, so duplicated keys never fired and rules could hit inside
longer strings (D-ingestion §0.4). Here:

- matching is whole-field: ``exact`` compares case-folded strings, ``regex`` must match the
  entire field (``re.fullmatch``, case-insensitive);
- the first matching row wins (rows are tried in file order);
- every row counts its hits, and a row with no hits after a full read is reported unless
  its ``optional`` column says ``yes``: a rule that matches nothing is either dead or
  pointing at data that has changed, and both need a person to look.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

REQUIRED = ("evidence", "added_by", "added_on")
WILDCARD = "*"


@dataclass
class Rule:
    table: str  # file stem, e.g. "titre_tokens"
    line: int  # 1-based line in the TSV, for messages
    values: dict[str, str]
    hits: int = 0
    #: set when a rule cannot apply to the corpus being read at all, rather than failing to match
    #: within it (af.tables.antigen_tags): a dated rule whose window lies entirely after the last
    #: table its scope could cover. Reported and counted, but not an unmatched-rule error.
    not_applicable: bool = False
    _regex: re.Pattern[str] | None = field(default=None, repr=False)

    def __getitem__(self, key: str) -> str:
        return self.values[key]

    @property
    def optional(self) -> bool:
        return self.values.get("optional", "").lower() in ("yes", "true", "1")

    def matches(self, text: str) -> bool:
        kind = self.values["kind"]
        if kind == "exact":
            return text.casefold() == self.values["pattern"].casefold()
        if kind == "regex":
            if self._regex is None:
                self._regex = re.compile(self.values["pattern"], re.IGNORECASE)
            return self._regex.fullmatch(text) is not None
        raise ValueError(f"{self.where}: unknown kind {kind!r}")

    @property
    def where(self) -> str:
        return f"{self.table}.tsv:{self.line}"


class RuleTable:
    """One TSV of rules. ``scope`` columns (lab, assay, ...) accept ``*`` as a wildcard."""

    def __init__(self, path: Path, scope: tuple[str, ...], required: tuple[str, ...]):
        self.name = path.stem
        self.path = path
        self.scope = scope
        self.rules: list[Rule] = []
        with path.open(newline="", encoding="utf-8") as f:
            numbered = [
                (no, ln)
                for no, ln in enumerate(f, start=1)
                if ln.strip() and not ln.startswith("#")
            ]
        lines = [ln for _, ln in numbered]
        file_line = [no for no, _ in numbered]  # rule messages name the real line in the file
        reader = csv.DictReader(lines, delimiter="\t")
        missing = [c for c in (*scope, *required, *REQUIRED) if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        for index, row in enumerate(reader, start=1):
            no = file_line[index]
            values = {k: (v or "").strip() for k, v in row.items() if k is not None}
            if None in row:
                raise ValueError(f"{path}:{no}: more cells than columns")
            empty = [c for c in (*scope, *REQUIRED) if not values[c]]
            if empty:
                raise ValueError(f"{path}:{no}: empty {empty}")
            rule = Rule(table=self.name, line=no, values=values)
            if "kind" in values and values["kind"] == "regex":
                re.compile(values["pattern"])  # fail at load, not at first use
            self.rules.append(rule)

    @classmethod
    def empty(cls, path: Path, scope: tuple[str, ...]) -> RuleTable:
        """A table with no rules, for a rule file a data checkout does not have yet."""
        table = cls.__new__(cls)
        table.name, table.path, table.scope, table.rules = path.stem, path, scope, []
        return table

    def in_scope(self, rule: Rule, **scope: str) -> bool:
        return all(
            rule[k] == WILDCARD or rule[k].casefold() == v.casefold() for k, v in scope.items()
        )

    def find(self, text: str, **scope: str) -> Rule | None:
        """First rule in scope whose pattern matches ``text``; counts the hit."""
        for rule in self.rules:
            if self.in_scope(rule, **scope) and rule.matches(text):
                rule.hits += 1
                return rule
        return None

    def lookup(self, **scope: str) -> Rule | None:
        """First rule whose scope columns match (no pattern); counts the hit."""
        for rule in self.rules:
            if self.in_scope(rule, **scope):
                rule.hits += 1
                return rule
        return None

    def unmatched(self) -> list[Rule]:
        """Rules that matched nothing and should have (design rule 1). A rule marked
        ``not_applicable`` is left out: it could not have matched this corpus at all."""
        return [r for r in self.rules if r.hits == 0 and not r.optional and not r.not_applicable]


class Rules:
    """All rule tables for table ingestion, loaded from ``<data>/rules/tables/``."""

    def __init__(self, directory: Path):
        if not directory.is_dir():
            raise FileNotFoundError(f"rules directory not found: {directory}")
        self.directory = directory
        self.titre_tokens = RuleTable(
            directory / "titre_tokens.tsv",
            scope=("lab", "assay"),
            required=("kind", "pattern", "titre"),
        )
        self.control_sera = RuleTable(
            directory / "control_sera.tsv",
            scope=("lab",),
            required=("field", "kind", "pattern", "action", "value"),
        )
        self.table_defaults = RuleTable(
            directory / "table_defaults.tsv", scope=("lab", "subtype", "assay"), required=("rbc",)
        )
        self.reassortants = RuleTable(
            directory / "reassortants.tsv",
            scope=("lab",),
            required=("kind", "pattern", "canonical"),
        )
        self.passage_tokens = RuleTable(
            directory / "passage_tokens.tsv",
            scope=("lab",),
            required=("kind", "pattern", "canonical", "class"),
        )

        self.control_antigens = RuleTable(
            directory / "control_antigens.tsv",
            scope=("lab",),
            required=("kind", "pattern", "action"),
        )
        self.lab_conventions = RuleTable(
            directory / "lab_conventions.tsv",
            scope=("lab",),
            required=("date_order", "passage_plus"),
        )
        self.strain_aliases = RuleTable(
            directory / "strain_aliases.tsv",
            scope=("lab", "subtype", "applies_to"),
            required=("kind", "pattern", "canonical", "min_titre", "min_fraction"),
        )
        for rule in self.strain_aliases.rules:
            if rule["applies_to"] == "antigen" or rule["min_titre"] or rule["min_fraction"]:
                try:  # the titre check needs both (af.tables.aliases._check)
                    int(rule["min_titre"]), float(rule["min_fraction"])
                except ValueError:
                    raise ValueError(
                        f"{rule.where}: min_titre {rule['min_titre']!r} and min_fraction "
                        f"{rule['min_fraction']!r} must be numbers"
                    ) from None
            # canonical is the name as written: a regex row matches, it does not substitute,
            # so "B/\1" would become the name itself (it once did, 1 Oct 2026)
            if re.search(r"\\\d|\\g<", rule["canonical"]):
                raise ValueError(
                    f"{rule.where}: canonical {rule['canonical']!r} has a group reference; "
                    "strain_aliases canonicals are taken literally"
                )
        self.name_rewrites = RuleTable(
            directory / "name_rewrites.tsv",
            scope=("lab",),
            required=("kind", "pattern", "replacement"),
        )
        self.flu_types = RuleTable(
            directory / "flu_types.tsv",
            scope=("lab",),
            required=("kind", "pattern", "subtype", "lineage"),
        )
        self.serum_ids = RuleTable(
            directory / "serum_ids.tsv",
            scope=("lab",),
            required=("kind", "pattern", "ferret", "canonical", "min_titre", "min_fraction"),
        )
        for rule in self.serum_ids.rules:
            # the restored lot is written as is; it cannot be checked against the tables (the
            # lab lost it everywhere), so at least it must be a plain value
            if not rule["canonical"].strip() or re.search(r"\\\d|\\g<", rule["canonical"]):
                raise ValueError(
                    f"{rule.where}: canonical {rule['canonical']!r} is not a plain lot"
                )
        self.season_files = RuleTable(
            directory / "season_files.tsv",
            scope=("lab",),
            required=("file", "subtype", "date_from", "date_to", "table_key"),
        )

        # Hand repairs to single workbook cells, as named data (af.tables.sheet.apply_cell_fixes).
        # Absent in data checkouts that predate it: then there are none.
        fixes = directory / "cell_fixes.tsv"
        cell_scope, cell_required = ("lab",), ("file", "sheet", "cell", "raw", "value")
        self.cell_fixes = (
            RuleTable(fixes, scope=cell_scope, required=cell_required)
            if fixes.exists()
            else RuleTable.empty(fixes, cell_scope)
        )

        # Where a sheet numbers every antigen, the highest index that marks a reference antigen
        # (af.tables.vidrl): the sheet itself does not show where the panel ends. Absent: none.
        panels = directory / "reference_panels.tsv"
        self.reference_panels = (
            RuleTable(panels, scope=("lab",), required=("file", "sheet", "panel"))
            if panels.exists()
            else RuleTable.empty(panels, ("lab",))
        )
        # Workbook rows not read, each checked against its strain cell as written
        # (af.tables.vidrl): a repeated or unnamed row a curator removed. Absent: none.
        dropped = directory / "dropped_rows.tsv"
        self.dropped_rows = (
            RuleTable(dropped, scope=("lab",), required=("file", "sheet", "row", "name"))
            if dropped.exists()
            else RuleTable.empty(dropped, ("lab",))
        )
        # A lab's original workbooks and the names they are read under (af.tables.update), in
        # named sets, one per root a folder entry reads (fludata's tree, one delivery): the
        # names carry the test date and same-day order, which the labs' own names do not
        # reliably. Absent: no folder entry may ask for them.
        names = directory / "source_names.tsv"
        self.source_names = (
            RuleTable(names, scope=("lab",), required=("set", "file", "read_as"))
            if names.exists()
            else RuleTable.empty(names, ("lab",))
        )
        self._check_source_names()
        for table, column in ((self.reference_panels, "panel"), (self.dropped_rows, "row")):
            for rule in table.rules:
                if not rule[column].isdigit() or int(rule[column]) < 1:
                    raise ValueError(f"{rule.where}: {column} {rule[column]!r} is not a number")

        # Allowed shapes of lab ids, by lab, field and test-date range (af.tables.ids).
        shapes = directory / "id_shapes.tsv"
        shape_required = ("field", "kind", "pattern", "date_from", "date_to")
        self.id_shapes = (
            RuleTable(shapes, scope=("lab",), required=shape_required)
            if shapes.exists()
            else RuleTable.empty(shapes, ("lab",))
        )

        # Which variant tags and clone numbers are part of an antigen's identity (af.tables.crick):
        # a tag no row names is description, kept in the antigen's source. Absent: none are.
        tags = directory / "identity_tags.tsv"
        tag_scope, tag_required = ("lab", "subtype"), ("kind", "pattern", "annotation")
        self.identity_tags = (
            RuleTable(tags, scope=tag_scope, required=tag_required)
            if tags.exists()
            else RuleTable.empty(tags, tag_scope)
        )
        # Tags a person adds to an antigen's identity that the lab never wrote
        # (af.tables.antigen_tags): one preparation of a strain told apart from another the lab
        # writes identically. Absent: none are added.
        anns = directory / "antigen_annotations.tsv"
        ann_scope = ("lab", "subtype")
        ann_required = ("kind", "pattern", "passage", "rows", "date_from", "date_to", "annotation")
        self.antigen_annotations = (
            RuleTable(anns, scope=ann_scope, required=ann_required)
            if anns.exists()
            else RuleTable.empty(anns, ann_scope)
        )
        # Workbooks not read, each with its decision (af.tables.update): a held exclusion is
        # listed with its evidence in every run, never silent. Absent: none are.
        held = directory / "excluded_tables.tsv"
        self.excluded_tables = (
            RuleTable(held, scope=("lab",), required=("kind", "pattern"))
            if held.exists()
            else RuleTable.empty(held, ("lab",))
        )
        # Tables read from ae's .ace: no workbook exists (af.tables.ace_import). Absent: none.
        imports = directory / "ace_imports.tsv"
        self.ace_imports = (
            RuleTable(imports, scope=("lab",), required=("kind", "pattern"))
            if imports.exists()
            else RuleTable.empty(imports, ("lab",))
        )
        self._check_alias_canonicals()
        from . import antigen_tags

        if problems := antigen_tags.check(self.antigen_annotations):
            raise ValueError("; ".join(problems))

    def _check_source_names(self) -> None:
        """A source path stays inside its folder entry's root, and a read name is a plain,
        dated workbook name, once per set: two originals under one name would be one test."""
        seen: dict[tuple[str, str, str], str] = {}
        for rule in self.source_names.rules:
            file = Path(rule["file"])
            if file.is_absolute() or ".." in file.parts:
                raise ValueError(f"{rule.where}: file {rule['file']!r} must be inside the root")
            if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", rule["set"]):
                raise ValueError(f"{rule.where}: set {rule['set']!r} is not a set name")
            if not re.fullmatch(r"[^/\\]*\d{8}[^/\\]*\.xlsx?", rule["read_as"]):
                raise ValueError(f"{rule.where}: read_as {rule['read_as']!r} is not a dated name")
            key = (rule["lab"].casefold(), rule["set"], rule["read_as"])
            if key in seen:
                raise ValueError(f"{rule.where}: read_as {rule['read_as']!r} repeats {seen[key]}")
            seen[key] = rule.where

    def _check_alias_canonicals(self) -> None:
        """A strain_aliases canonical is a curated name, so it must parse cleanly. A name
        the parser cannot read is only a warning in a table (1,700 CDC sample ids are), so
        a malformed canonical would pass unseen. The titre check passes it too, since it
        checks the readings, not the label: a bad name published that way on 1 Oct 2026."""
        from .names import parse  # names imports this module

        for rule in self.strain_aliases.rules:
            canonical = rule["canonical"]
            subtype = rule["subtype"]
            if subtype == "*":
                subtype = "B" if canonical.upper().startswith("B/") else "A(H3N2)"
            name = parse(canonical, subtype, self.reassortants, rule["lab"])
            if name.problems:
                raise ValueError(
                    f"{rule.where}: canonical {canonical!r} does not parse: "
                    + "; ".join(name.problems)
                )

    def tables(self) -> list[RuleTable]:
        return [
            self.cell_fixes,
            self.reference_panels,
            self.dropped_rows,
            self.source_names,
            self.id_shapes,
            self.identity_tags,
            self.antigen_annotations,
            self.excluded_tables,
            self.ace_imports,
            self.titre_tokens,
            self.control_sera,
            self.table_defaults,
            self.reassortants,
            self.passage_tokens,
            self.control_antigens,
            self.lab_conventions,
            self.strain_aliases,
            self.season_files,
            self.name_rewrites,
            self.flu_types,
            self.serum_ids,
        ]

    def usage_report(self) -> list[str]:
        """One line per rule table, then one line per rule that never matched."""
        lines = []
        for table in self.tables():
            hit = sum(1 for r in table.rules if r.hits)
            lines.append(f"{table.name}: {hit}/{len(table.rules)} rules matched")
            for rule in table.unmatched():
                shown = {k: v for k, v in rule.values.items() if k not in REQUIRED}
                lines.append(f"  UNMATCHED {rule.where} {shown}")
        return lines
