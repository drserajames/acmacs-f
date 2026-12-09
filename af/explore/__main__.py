"""Try a change to a chain config on one dataset, locally, and get one page back.

    python -m af.explore <base chain.toml> <variant.toml> <run.toml> --name <name> [options]

`base chain.toml` is a production chain config, read where it lives so that it keeps its
meaning (its own `chains/` directory decides which data repo's sera rules it uses).
`variant.toml` is written in the SAME keys as a chain config and states only what differs —
that is the whole bridge between explore mode and produce mode: a variant that answers the
question is promoted by copying its keys into the round's chain config and building it the
normal way. An unknown key is refused, by production's own loader, with every problem listed
at once. `run.toml` is the ordinary run config (`[paths] store`, `work`), with `publish =
false`: explore never publishes and never writes to the store.

Both arms are built: the base config alone, and the base with the variant over it. Both merge
their tables into the run's own scratch area, both are seeded from the same published map, and
both are relaxed with the same seed. The base arm is the CONTROL — whatever it moves is the
floor this map's comparisons are read against, and the page prints it beside every number.

    --name NAME        one path segment; the output goes to <out>/<name>/ (required)
    --seed-from PATH   the published .ace both arms seed from (required)
    --out DIR          where the page goes; default <work>/explore
    --window FROM[:TO] shorthand for [tables] date_from/date_to on BOTH arms, to cut the
                       merge down while trying something out. It applies to both, so it
                       changes what is being compared, not the comparison.
    --starts N         maps per arm (default 1). With --scratch, N scratch starts: that is
                       the expensive option, ~105 CPU-s per start on a 13,000-point map,
                       against single digits for a seeded relax, so it wants a window.
    --scratch          do not seed; search from random starts. The comparison then answers
                       "what does a fresh search find?", not "what does this change do to
                       this map?", and the two are different questions.
    --seed N           optimiser seed (default 1); runs are deterministic when seeded.
    --threads N        0 = all cores (default).

Output: `<out>/<name>/explore.html` and `record.json`. Nothing else is written, and nothing
outside the work area is touched.

**Cores, and so the laptop lock.** `threads` divides the STARTS between cores, so a run with
one start uses ONE core however many threads it is given — measured: a two-arm seeded run on
the 13,143-point map costs 5 CPU-s in 5 s of wall clock at `threads = 2` and at `threads = 0`
alike. The default run therefore needs no laptop lock (Sarah, Q615, 9 Dec 2026: the lock is
for jobs using more than two cores). `--starts 3` or more is the first setting that can take
more than two, and in practice that means `--scratch`, which is also the only expensive mode.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from af.explore.maps import column_base_changes, compare_maps, map_arm, read_seed_map
from af.explore.merge import ExploreError, timed_merges, write_log
from af.explore.overlay import overlay
from af.explore.page import Run, write_page
from af.store.work import PathsConfig
from af.util.config import ConfigError, load_config


@dataclass(frozen=True)
class RunSettings:
    """The run config, as `af.chain.__main__` reads it, with explore's own refusal.

    Only the keys explore uses are named, and `publish` is refused when true rather than
    ignored: a run config that says it publishes has been copied from a production one, and
    the person running it should know that explore will not.
    """

    paths: PathsConfig
    optimiser: str = "core"
    threads: int = 0
    publish: bool = False
    site: str | None = None
    numerics: str | None = None
    python: Path | None = None
    references: Path | None = None
    runner: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.publish:
            raise ExploreError(
                "this run config has publish = true; explore mode publishes nothing. Use a"
                " run config with publish = false (the point of explore is that no result of"
                " it reaches a store)."
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m af.explore",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("base", type=Path, help="a production chain config")
    parser.add_argument("variant", type=Path, help="what differs, in chain-config keys")
    parser.add_argument("run", type=Path, help="the run config (paths, threads)")
    parser.add_argument("--name", required=True, help="one path segment naming this run")
    parser.add_argument("--seed-from", type=Path, required=True, help="the published .ace")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--window", default=None, metavar="FROM[:TO]")
    parser.add_argument("--starts", type=int, default=1)
    parser.add_argument("--scratch", action="store_true")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=None, help="default: the run config")
    return parser.parse_args(argv)


def window_variant(window: str, variant: Path, out: Path) -> Path:
    """`--window` written into a variant file of its own, so the record shows it as config.

    A window given on the command line and a window written in the variant must end up as the
    same thing, or the record would not reproduce the run. It applies to BOTH arms, so it is
    laid over the base before the variant is, and it is the one thing on this command line
    that changes the control as well.
    """
    date_from, _, date_to = window.partition(":")
    lines = ["[tables]"]
    if date_from:
        lines.append(f'date_from = "{date_from}"')
    if date_to:
        lines.append(f'date_to = "{date_to}"')
    if len(lines) == 1:
        raise ExploreError(f"--window {window!r} states neither a start nor an end date")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    settings = load_config(args.run, RunSettings)
    paths = settings.paths
    work = Path(paths.work) / "explore" / args.name
    out = (Path(args.out) if args.out else Path(paths.work) / "explore") / args.name
    threads = args.threads if args.threads is not None else settings.threads
    work.mkdir(parents=True, exist_ok=True)

    # The window narrows BOTH arms, so it is a `common` overlay rather than part of the
    # variant: the control merges the same tables, and the variant stays the only difference.
    common = (
        [window_variant(args.window, args.variant, work / "window.toml")] if args.window else []
    )
    result = overlay(args.base, args.variant, common=common)
    write_log(work / "explore.log", f"{args.name}: {args.base} + {args.variant}")

    base_arm, variant_arm, merge_comparison = timed_merges(result, work, Path(paths.store))
    seed_map = read_seed_map(args.seed_from)
    arms = {}
    for label, arm in (("base", base_arm), ("variant", variant_arm)):
        arms[label] = map_arm(
            arm,
            seed_map,
            starts=args.starts,
            seed=args.seed,
            threads=threads,
            scratch=args.scratch,
        )

    run = Run(
        name=args.name,
        overlay=result,
        base=base_arm,
        variant=variant_arm,
        base_map=arms["base"],
        variant_map=arms["variant"],
        merge_comparison=merge_comparison,
        map_comparison=compare_maps(base_arm, variant_arm, arms["base"], arms["variant"]),
        column_bases=column_base_changes(base_arm, variant_arm),
        seed_map=args.seed_from,
        starts=args.starts,
        seed=args.seed,
        threads=threads,
    )
    page, record = write_page(run, out)
    logging.info("page %s", page)
    logging.info("record %s", record)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ExploreError, ConfigError) as error:
        # A refusal is the normal way an explore run ends when the variant is wrong, so it
        # prints as a message and not as a traceback: an evidence file must never end in one.
        print(f"explore: {error}", file=sys.stderr)
        sys.exit(2)
