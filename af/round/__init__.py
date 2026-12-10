"""A report round as ``af`` sees it: ``round.toml``, its pins, and the checks around drawing.

Why: each round used to carry a hand-written ``./build`` (21 to 144 lines of zsh) that typed in
its release, store and pins, and re-implemented the same three checks: every chain the maps
draw is pinned and its CURRENT is the pin; after drawing, every figure names its chain's pinned
version; and the store gained or changed no file while the round was drawn. ``round.toml`` is the
one editable copy of what those scripts typed in, and the checks live here once, tested.

A round is WHO- and time-specific: it draws a meeting's report and never builds or extends a
chain or a tree (Sarah, Q626). Its only link to the store is ``[pins]``, which it reads.
"""

from af.round.config import ROUND_FILE, Round, RoundError, find_round, load_round

__all__ = ["ROUND_FILE", "Round", "RoundError", "find_round", "load_round"]
