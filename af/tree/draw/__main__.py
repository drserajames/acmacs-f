"""Render a round's report tree figures with acmacs-f, from tree-store (I6) versions.

usage: python -m af.tree.draw CONFIG OVERRIDES OUT STORE [--cache DIR] [--jobs N]
  CONFIG     config/trees.toml (this round's tree settings; each subtype pins its tree version)
  OVERRIDES  acmacs-f-data config/tree-figure/overrides.toml (named clade overrides)
  OUT        figure root; writes OUT/tree/<subtype>/report/af/figure.{pdf,i7.json,draw.json}
             and the leaf book OUT/tree/<subtype>/book/af/book.{pdf,book.json}, where a subtype's
             leaf_book is on, and the text tree OUT/tree/<subtype>/text/af/tree.txt (always)
  STORE      the af store root; each pinned version is resolved and fully verified there, and
             recorded in the I7 as provenance.store_refs
  --cache    reuse a subtype's figure and book from DIR when its tree version, figure config and
             drawing code are unchanged (af.tree.draw.cache): the same bytes, without a redraw.
             Without it every subtype is drawn.
  --jobs     draw up to N figures and books at once, each in its own process (af.tree.draw.stage);
             the same bytes as one at a time. Default 1: one after another, in this process.

Every input is named on the command line; nothing is read from the environment.
"""

from __future__ import annotations

import sys
from pathlib import Path

from af.store import Store
from af.util.config import load_config

from .roundconfig import RoundTreesError, TreesConfig, job
from .stage import draw_trees


def main(argv: list[str]) -> int:
    options: dict[str, str] = {}
    while len(argv) > 4 and argv[-2] in ("--cache", "--jobs"):
        options[argv[-2]], argv = argv[-1], argv[:-2]
    # Anything else that looks like an option is refused before anything is read or written: in a
    # positional slot it would be taken as a path (an unknown flag in OUT's place would have the
    # figures drawn into a directory named after it, and the run exit 0).
    unknown = [a for a in argv if a.startswith("-")]
    if unknown:
        raise SystemExit(
            f"unknown option(s) {' '.join(unknown)}: only --cache DIR and --jobs N, after STORE"
            f"\n\n{__doc__}"
        )
    if len(argv) != 4 or "=" in argv[3]:
        raise SystemExit(__doc__)
    config = load_config(Path(argv[0]), TreesConfig)
    overrides, out, store = Path(argv[1]), Path(argv[2]), Store.open(Path(argv[3]))
    try:
        jobs = [job(config, overrides, subtype, store, out) for subtype in config.subtypes]
    except RoundTreesError as error:  # the message and exit status the round scripts gave
        raise SystemExit(str(error)) from error
    cache = Path(options["--cache"]) if "--cache" in options else None
    results = draw_trees(jobs, cache=cache, workers=int(options.get("--jobs", "1")))
    for subtype, res in results.items():
        r = res.report
        reuse = ", ".join(f"{part} {'hit' if c.hit else 'miss'}" for part, c in res.cache.items())
        print(
            f"{subtype}: {r['rows']} rows, {len(r['clades_shown'])} clades, "
            f"{r['aa_label_filter']['labels']} labels, hidden {r['hidden']}, "
            f"flagged drawn {r['flagged_drawn']}, leaf names {r.get('leaf_names')}, "
            f"book {r.get('book')}, cache: {reuse}, text {r.get('text')}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
