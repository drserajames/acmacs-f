"""Hand-added antigen annotations: a named override that puts a tag into an antigen's identity.

Why this exists. A lab sometimes changes the preparation of a strain without changing anything
it writes down: same name, same passage, same everything on the sheet. The old and the new
preparation then share a chart identity and merge into one point, which silently averages two
different antigens. Where a person knows the two apart — because the lab said so, or because the
old one reads low against the correct antigen — the fix is to put a tag in the identity of the
affected rows, exactly as a lab-written variant tag already does (``af.tables.crick``,
``identity_tags.tsv``).

The difference from ``identity_tags``: that rule only KEEPS a tag the lab itself wrote, and only
in one reader. This one ADDS a tag the lab never wrote, and it runs in
:func:`af.tables.update.update` over the tables of every reader, so no lab is special (design
rule 10).

It is a hand override, so it obeys design rule 9: the rows live in ``antigen_annotations.tsv`` in
acmacs-f-data with their evidence, every application is counted, and the counts go in the run
report. A row that matches nothing is an error (design rule 1) unless it says ``optional``.

Scope of a row: ``lab`` and ``subtype`` (``*`` for any), a ``pattern`` over the antigen's name,
an optional ``passage`` regex, a ``rows`` column (``reference`` or ``any``) and a date window
over the TABLE's test date. The window is half-open at the end — ``date_to`` empty means "still
open", which is the normal state while a lab has announced a change but not yet delivered it.

The tag is appended to ``Antigen.annotations``, which ``af.chart.merge.antigen_key`` reads, so
tagged and untagged rows of one name never merge.
"""

from __future__ import annotations

import re
from collections import Counter

from .model import Table
from .rules import Rule, RuleTable

#: which rows of a table a rule may apply to
ROWS = ("reference", "any")


def not_applicable(tables: list[Table], rule: Rule) -> bool:
    """Could this rule's window have covered anything in this corpus?

    Two ways a window can miss a corpus entirely, and neither is "matched nothing" in the sense of
    design rule 1 (00-v47, 9 Dec 2026):

    - it starts AFTER the last table its lab and subtype could cover — the normal state of a tag
      written for recent tables when an older cut is read (a validation round, a historical
      rebuild);
    - it is CLOSED and ends BEFORE the first such table — the normal state once a window has been
      closed and a later cut is read, which is where a tag goes after the lab switches back.

    Either is reported and counted, not an error.

    A scope that matches NO table of the corpus is deliberately NOT treated this way: a lab or
    subtype naming nothing is much more likely to be a mistyped rule than a cut, and design rule 1
    should still catch it.
    """
    dates = [t.date for t in tables if table_rules_in_scope_ignoring_dates(rule, t)]
    if not dates:
        return False
    too_late = rule["date_from"] > max(dates)
    too_early = bool(rule["date_to"]) and rule["date_to"] < min(dates)
    return too_late or too_early


def apply(tables: list[Table], table_rules: RuleTable) -> tuple[Counter[str], list[str]]:
    """Add each rule's annotation to the antigen rows it names. Returns the per-rule counts and
    the report lines (applied rules, then any rule this corpus is too early for)."""
    counts: Counter[str] = Counter()
    for table in tables:
        for antigen in table.antigens:
            for rule in table_rules.rules:
                if _applies(rule, table, antigen.name, antigen.passage, antigen.reference):
                    tag = rule["annotation"]
                    if tag not in antigen.annotations:
                        antigen.annotations.append(tag)
                    rule.hits += 1
                    counts[rule.where] += 1
                    break  # first matching row wins, as everywhere else in af.tables.rules
    lines = [
        f"  {r.where}: {r['annotation']} on {counts[r.where]} antigen rows"
        f" ({r['pattern']}, {r['rows']} rows, {r['date_from']}..{r['date_to'] or 'open'}):"
        f" {r['evidence']}"
        for r in table_rules.rules
        if counts[r.where]
    ]
    for rule in table_rules.rules:
        if not counts[rule.where] and not_applicable(tables, rule):
            rule.not_applicable = True
            lines.append(
                f"  {rule.where}: not applicable to this corpus"
                f" (window {rule['date_from']}..{rule['date_to'] or 'open'} does not meet"
                f" any table in its scope)"
            )
    return counts, lines


def _applies(rule: Rule, table: Table, name: str, passage: str, reference: bool) -> bool:
    """Does this rule name this antigen row of this table? Scope, then window, then the row."""
    if not table_rules_in_scope(rule, table):
        return False
    if rule["rows"] == "reference" and not reference:
        return False
    if not rule.matches(name):
        return False
    return _passage_matches(rule, passage)


def table_rules_in_scope_ignoring_dates(rule: Rule, table: Table) -> bool:
    """Lab and subtype only: which tables a rule's scope COULD cover, whatever its window."""
    if rule["lab"] != "*" and rule["lab"].casefold() != table.lab.casefold():
        return False
    return rule["subtype"] == "*" or rule["subtype"].casefold() == table.subtype.casefold()


def table_rules_in_scope(rule: Rule, table: Table) -> bool:
    """Lab, subtype and the date window. Dates are ISO, so they compare as strings (design
    rule 7: no arithmetic on dates, and nothing depends on today)."""
    if not table_rules_in_scope_ignoring_dates(rule, table):
        return False
    if table.date < rule["date_from"]:
        return False
    return not (rule["date_to"] and table.date > rule["date_to"])


def _passage_matches(rule: Rule, passage: str) -> bool:
    """An empty ``passage`` column means any passage; otherwise a full-field, case-insensitive
    match, as ``kind = regex`` matches a name."""
    want = rule["passage"]
    return not want or re.fullmatch(want, passage, re.IGNORECASE) is not None


def check(table_rules: RuleTable) -> list[str]:
    """Rows that cannot mean what they say, refused at load rather than at first use."""
    problems = []
    for rule in table_rules.rules:
        if rule["rows"] not in ROWS:
            problems.append(f"{rule.where}: rows {rule['rows']!r} is not one of {ROWS}")
        if not rule["annotation"]:
            problems.append(f"{rule.where}: empty annotation")
        if rule["date_to"] and rule["date_to"] < rule["date_from"]:
            problems.append(
                f"{rule.where}: date_to {rule['date_to']} is before date_from {rule['date_from']}"
            )
    return problems
