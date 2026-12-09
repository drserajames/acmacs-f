"""Design rule 10: no round name, report date or lab list decides behaviour in af.

af rebuilds past rounds to prove it can reproduce them ("fidelity"), and some of what that took
is useful only for reproducing them. That code must be switched on by config or data that names
the round; it must never be a literal in af deciding what happens. This reads every module in af/
(except af/report/compare, which compares an af report with a shipped one and so names rounds by
design) and fails on:

1. a **round** (``2026-0223``), a **date** (``2026-02-23``), a **month or round alias** (``feb``,
   ``tc1``, ``report-b``) or a **year** (``2026``) in a condition or a default;
2. a **lab list**: two or more lab names in one literal (a list, tuple, set or string) anywhere
   outside docstrings: which labs exist is data (rule 10);
3. a **fidelity switch**: the literal ``"fidelity"`` or ``"shipped"`` in a condition or a default.
   These are not rule 10 violations by themselves, but each is a mode that exists to match a
   past report, so each must be on the register (notes: FIDELITY-ONLY.md) and listed here.

A condition is anything inside an ``if``/``while``/ternary/``assert`` test, a comparison, a boolean
operator or a ``match`` pattern. A default is a function argument default, a ``default=`` or
``default_factory=`` keyword, a class-level assignment (dataclass fields) or an UPPER_CASE
module-level constant. Docstrings and comments are allowed to name rounds (they say *why*), and so
is prose: a string with whitespace in it is a message, not a value.

What this catches today is in :data:`KNOWN`, one entry each with why it is there. A new catch
fails; so does a KNOWN entry that no longer matches anything (it was fixed: remove it).
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "af"
EXEMPT = PACKAGE / "report" / "compare"

ROUND_OR_DATE = re.compile(
    r"\b20\d\d-(0[1-9]|1[0-2])(\d\d|-\d\d)\b"  # 2026-0223 (a round), 2026-02-23 (a date)
    r"|(?<![a-z])(jan|feb|february|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)(?![a-z])"
    r"|(?<![a-z])(tc1|tc2|report-?b|ssm)(?![a-z])",
    re.IGNORECASE,
)
FIDELITY = re.compile(r"(?<![a-z])(fidelity|shipped)(?![a-z])", re.IGNORECASE)
LABS = ("cdc", "crick", "niid", "vidrl", "cnic", "nimr", "melb")
LAB_WORD = re.compile(rf"(?<![a-z])({'|'.join(LABS)})(?![a-z])", re.IGNORECASE)
YEARS = range(2015, 2036)

KNOWN: dict[tuple[str, str, str], str] = {
    # (file, enclosing name, rule: literal) -> why it is here. Keyed by name, never by line.
    ("af/tables/niid.py", "_SERUM_LAB", "lab-list: CDC, NIID"): (
        "NIID's table format: a serum name may end with the lab that raised it. Parsing one "
        "lab's spelling in that lab's own reader, not a list of the labs af handles. Allowed."
    ),
    ("af/tree/placement.py", "BANDS", "year: 2019"): "PENDING 00: fixed year bands",
    ("af/tree/placement.py", "BANDS", "year: 2020"): "PENDING 00: fixed year bands",
    ("af/tree/placement.py", "BANDS", "year: 2022"): "PENDING 00: fixed year bands",
    ("af/tree/placement.py", "BANDS", "year: 2023"): "PENDING 00: fixed year bands",
    ("af/tree/placement.py", "BANDS", "year: 2024"): "PENDING 00: fixed year bands",
    ("af/tree/placement.py", "BANDS", "year: 2025"): (
        "PENDING 00: fixed year bands for the placement check's ratio-by-age breakdown. Recorded "
        "and printed only; decides no limit (placement.py _by_band). They age with the calendar."
    ),
    ("af/chain/reference.py", "LABS", "lab-list: CDC, CNIC, CRICK, NIID, VIDRL"): (
        "PENDING 00: a fixed lab list in a regex that strips a lab's serum-id prefix when "
        "matching sera against another map. Rule 10: which labs exist is data."
    ),
    ("af/chain/adopt.py", "SEEDED_CHOOSE", "fidelity: 'fidelity'"): (
        "PENDING 00: adopt always keeps the seeded placement nearer the seed; hardcoded, so an "
        "adopt cannot declare it per run (00-v31's finding, 5 Dec 2026)."
    ),
    ("af/chain/reference.py", "CHOOSE", "fidelity: 'fidelity'"): (
        "the two ways seeded_relax may choose its kept placement; the caller names one."
    ),
    ("af/chain/reference.py", "sentences", "fidelity: 'shipped'"): (
        "reads the as-drawn comparison block of a reference check record, which exists only "
        "when the check was given the reference's own layout."
    ),
    ("af/chain/review.py", "_reference_block", "fidelity: 'shipped'"): (
        "the review page shows the same as-drawn block when the record has one."
    ),
    ("af/map/config.py", "TARGET_SHIPPED", "fidelity: 'shipped'"): (
        "MoveToConfig.target's value naming the reference round's drawn position; on only when "
        "a map config says target = 'shipped'."
    ),
}


def _docstrings(tree: ast.AST) -> set[int]:
    """Ids of every docstring constant: module, class, function, and attribute docstrings."""
    found: set[int] = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        for statement in body:
            if (
                isinstance(statement, ast.Expr)
                and isinstance(statement.value, ast.Constant)
                and isinstance(statement.value.value, str)
            ):
                found.add(id(statement.value))
    return found


def _named(tree: ast.Module) -> Iterator[tuple[ast.AST, str, str]]:
    """(node, where, enclosing name) for every node in a condition or a default."""
    names: dict[int, str] = {}

    def name_all(node: ast.AST, name: str) -> None:
        for child in ast.walk(node):
            names.setdefault(id(child), name)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for statement in node.body:
                name_all(statement, node.name)
    for statement in tree.body:
        if isinstance(statement, (ast.Assign, ast.AnnAssign)):
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    name_all(statement, target.id)

    def marked(node: ast.AST, where: str) -> Iterator[tuple[ast.AST, str, str]]:
        for child in ast.walk(node):
            yield child, where, names.get(id(child), "<module>")

    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.While, ast.IfExp, ast.Assert)):
            yield from marked(node.test, "condition")
        elif isinstance(node, (ast.Compare, ast.BoolOp)):
            yield from marked(node, "condition")
        elif isinstance(node, ast.match_case):
            yield from marked(node.pattern, "condition")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            for default in [*node.args.defaults, *node.args.kw_defaults]:
                if default is not None:
                    yield from marked(default, "default")
        elif isinstance(node, ast.keyword) and node.arg in ("default", "default_factory"):
            yield from marked(node.value, "default")
    scopes: list[ast.AST] = [tree, *(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef))]
    for scope in scopes:
        for statement in getattr(scope, "body", []):
            if not isinstance(statement, (ast.Assign, ast.AnnAssign)) or statement.value is None:
                continue
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            constant = any(isinstance(t, ast.Name) and t.id.isupper() for t in targets)
            if isinstance(scope, ast.ClassDef) or constant:
                yield from marked(statement.value, "default")


def _labs_in(node: ast.AST) -> list[str]:
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        values = [e.value for e in node.elts if isinstance(e, ast.Constant)]
        return sorted({v.upper() for v in values if isinstance(v, str) and v.lower() in LABS})
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return sorted({m.upper() for m in LAB_WORD.findall(node.value)})
    return []


MONTH_NAMES = {"jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"}


def _calendars(tree: ast.AST) -> set[int]:
    """Ids of the strings in a literal holding all twelve month names: a calendar, not a round."""
    found: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.List, ast.Tuple)):
            strings = [e for e in node.elts if isinstance(e, ast.Constant)]
            names = {str(e.value)[:3].lower() for e in strings if isinstance(e.value, str)}
            if names >= MONTH_NAMES:
                found |= {id(e) for e in strings}
    return found


def catches(path: Path, root: Path = ROOT) -> set[tuple[str, str, str]]:
    tree = ast.parse(path.read_text(), filename=str(path))
    docstrings = _docstrings(tree) | _calendars(tree)
    relative = path.relative_to(root).as_posix()
    found: set[tuple[str, str, str]] = set()
    for node, _where, name in _named(tree):
        if id(node) in docstrings or not isinstance(node, ast.Constant):
            continue
        value = node.value
        if isinstance(value, str) and not re.search(r"\s", value):
            if ROUND_OR_DATE.search(value):
                found.add((relative, name, f"round-or-date: {value!r}"))
            if FIDELITY.search(value):
                found.add((relative, name, f"fidelity: {value!r}"))
        elif isinstance(value, int) and not isinstance(value, bool) and value in YEARS:
            found.add((relative, name, f"year: {value}"))
    # lab lists anywhere outside docstrings, conditions and defaults alike
    names = {id(n): name for n, _w, name in _named(tree)}
    for node in ast.walk(tree):
        if id(node) in docstrings:
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and " " in node.value:
            continue  # prose names labs freely
        labs = _labs_in(node)
        if len(labs) >= 2:
            found.add((relative, names.get(id(node), "<module>"), f"lab-list: {', '.join(labs)}"))
    return found


def all_catches() -> set[tuple[str, str, str]]:
    found: set[tuple[str, str, str]] = set()
    for path in sorted(PACKAGE.rglob("*.py")):
        if EXEMPT not in path.parents:
            found |= catches(path)
    return found


def test_no_round_date_or_lab_list_decides_behaviour_outside_compare() -> None:
    new = sorted(all_catches() - KNOWN.keys())
    assert not new, (
        "a round, date, year, lab list or fidelity switch decides behaviour in af/ (design rule "
        "10). Make it config or data; if it must stay, add it to KNOWN with why:\n  "
        + "\n  ".join(" | ".join(c) for c in new)
    )


def test_every_known_entry_still_matches_something() -> None:
    stale = sorted(KNOWN.keys() - all_catches())
    assert not stale, "fixed or moved; remove from KNOWN:\n  " + "\n  ".join(map(str, stale))


def _catches_in(source: str, tmp_path: Path) -> set[str]:
    path = tmp_path / "probe.py"
    path.write_text(source)
    return {rule for _file, _name, rule in catches(path, tmp_path)}


def test_it_catches_what_it_should_and_spares_what_it_should(tmp_path: Path) -> None:
    caught = _catches_in(
        'ROUND = "2026-0223"\n'
        'def f(x, when="2026-02-23"):\n'
        '    if x.round == "feb":\n'
        "        return 1\n"
        "    if x.year >= 2026:\n"
        "        return 2\n"
        '    return x in ("cdc", "niid")\n'
        'MODE = "fidelity"\n',
        tmp_path,
    )
    assert caught == {
        "round-or-date: '2026-0223'",
        "round-or-date: '2026-02-23'",
        "round-or-date: 'feb'",
        "year: 2026",
        "lab-list: CDC, NIID",
        "fidelity: 'fidelity'",
    }
    spared = _catches_in(
        'MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", '
        '"Dec"]\n'
        '"""Rebuilt the 2026-0223 round for cdc and niid (a docstring)."""\n'
        "# the Feb report, 2026 (a comment)\n"
        "def g(x):\n"
        '    """Feb 2026."""\n'
        '    log = "matched the Feb 2026 report from cdc and niid"  # prose\n'
        '    return x.get("round") == x.get("other"), log\n',
        tmp_path,
    )
    assert spared == set()
