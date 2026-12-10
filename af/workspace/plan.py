"""Plans and ``--go``: a workspace verb that writes prints its plan, and runs only when given
that plan's id back.

Why: the workspace writes the long-lived store, and 00 reviews every write before it happens
(Q626). A plan is plain text (what moves, what runs, the release, the input hashes); its id is
the first 12 hex of the text's sha256. ``af <verb>`` prints the plan and keeps it as
``<plans>/<verb>-<id>.txt``; ``af <verb> --go <id>`` builds the plan again and runs only if the
id is the same, so anything that changed in between (a new staged version, an edited config,
another release) stops the run instead of running something nobody read.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

PLAN_ID = re.compile(r"[0-9a-f]{12}")


class PlanError(ValueError):
    """A ``--go`` whose plan is not the one built now."""


def plan_id(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def keep(plans: Path, verb: str, text: str) -> Path:
    """Write the plan once; a file already there must hold the same text."""
    path = Path(plans) / f"{verb}-{plan_id(text)}.txt"
    if path.exists():
        if path.read_text() != text:
            raise PlanError(f"{path} exists with other text")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def check_go(go: str, text: str) -> None:
    if not PLAN_ID.fullmatch(go):
        raise PlanError(f"--go {go!r}: give the 12-character id the plan printed")
    if plan_id(text) != go:
        raise PlanError(
            f"--go {go}: the plan built now is {plan_id(text)}, not {go}; something changed"
            " since it was printed. Nothing run: read the new plan, then --go its id."
        )
