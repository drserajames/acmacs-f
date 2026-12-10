"""``af round pin``: record the store's CURRENT versions as the round's pins.

Why a rewrite of the lines rather than a TOML writer: ``round.toml`` is edited by hand and its
comments say why each pin is what it is (whose re-run, which question); a writer would drop
them. Only the version on a pin's own line changes, or a new line is added at the end of
``[pins]``. The result is read back and must hold exactly the pins intended, or nothing is
written. The file it replaces is kept beside it as ``round.toml.pre-pin-<sha12>``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

from af.round.config import Round, RoundError, load_round

_SECTION = re.compile(r"^\s*\[(?P<name>[^\]]+)\]")
_PIN = re.compile(
    r'^(?P<lead>\s*"?(?P<key>[^"=\s]+)"?\s*=\s*")(?P<version>[0-9a-f]+)(?P<rest>".*)$'
)


def rewrite_pins(text: str, new: Mapping[str, str]) -> str:
    """``text`` with each dataset in ``new`` pinned to its version under ``[pins]``."""
    lines = text.splitlines(keepends=True)
    start = next(
        (i for i, line in enumerate(lines) if (m := _SECTION.match(line)) and m["name"] == "pins"),
        None,
    )
    if start is None:
        raise RoundError("round.toml has no [pins] table")
    end = next((i for i in range(start + 1, len(lines)) if _SECTION.match(lines[i])), len(lines))
    todo = dict(new)
    for i in range(start + 1, end):
        m = _PIN.match(lines[i].rstrip("\n"))
        if m and m["key"] in todo:
            ending = "\n" if lines[i].endswith("\n") else ""
            lines[i] = f"{m['lead']}{todo.pop(m['key'])}{m['rest']}{ending}"
    if todo:
        last = end
        while last > start + 1 and not lines[last - 1].strip():
            last -= 1
        if last > 0 and not lines[last - 1].endswith("\n"):
            lines[last - 1] += "\n"
        lines[last:last] = [f'"{k}" = "{v}"\n' for k, v in todo.items()]
    return "".join(lines)


def write_pins(round_: Round, new: Mapping[str, str]) -> Path | None:
    """Write ``new`` into the round's pins; returns the backup, or None if nothing changed."""
    old = round_.path.read_text()
    text = rewrite_pins(old, new)
    if text == old:
        return None
    temporary = round_.path.with_name(round_.path.name + ".pin-tmp")
    temporary.write_text(text)
    try:
        got = load_round(temporary).config.pins
    except (RoundError, OSError) as error:
        temporary.unlink()
        raise RoundError(f"the rewritten pins do not read back: {error}") from error
    want = {**round_.config.pins, **new}
    if got != want:
        temporary.unlink()
        raise RoundError("the rewritten pins differ from those intended; nothing written")
    backup = round_.path.with_name(f"{round_.path.name}.pre-pin-{round_.sha256[:12]}")
    if not backup.exists():
        backup.write_text(old)
    temporary.replace(round_.path)
    return backup
