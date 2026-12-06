"""``python -m af.store busy <store> [--clear NAME]``: list or clear batch markers.
``python -m af.store merge DEST SRC... --kind K``: merge stores (af.store.merge).
``python -m af.store retire STORE KIND DATASET --decided D [--dry-run]`` (af.store.retire)."""

import sys

from af.store import busy, merge, retire

COMMANDS = {"busy": busy.main, "merge": merge.main, "retire": retire.main}


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in COMMANDS:
        print(f"usage: python -m af.store {{{','.join(COMMANDS)}}} ...", file=sys.stderr)
        return 2
    return COMMANDS[argv[0]](argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
