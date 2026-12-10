"""Selectors: the words a person types to name datasets or map slots (``all``, ``h3``,
``h3-neut``, ``h1-crick``), resolved by name against what a config declares.

Why one grammar: every ``af`` build verb takes a selection (Sarah, Q626: "build e.g. all the
maps, all the h3, all the h3 neut, h1-crick etc"), and a word should mean the same thing to
``af maps`` as to ``af chains submit``.

The grammar. A selection is one or more words; the result is the union of what they match, in
the config's own order (never sorted, never by index: design rule 2).

- ``all`` matches every item.
- A word equal to one of an item's names matches it. An item may carry several names: a map
  slot is known by its folder (``h3-neut-crick``, as the report prints it) and by the chain it
  draws (``crick/h3-prn-crick/from-feb-v``). A dataset path also matches by any trailing part
  (``h3-prn-crick/from-feb-v``) or any whole component (``h3-prn-crick``).
- Otherwise the word is split on ``-`` into tokens, and matches an item when **every** token
  matches one of the item's name parts (each name split on ``-`` and ``/``). A token matches a
  part equal to it, to its alias (``h1`` -> ``h1pdm``), or to a member of a group it names
  (``neut`` -> the config's list). So ``h3-guinea-pig`` matches ``h3-hi-guinea-pig-cdc``.

Aliases and groups are config (design rule 10): nothing here knows a subtype, assay or lab.
A word that matches nothing is an error naming the word (design rule 1); so is an empty
selection.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field


class SelectError(ValueError):
    """A selection that cannot be resolved: nothing given, or a word that matches nothing."""


@dataclass(frozen=True)
class Vocabulary:
    """The config's words for selectors: ``aliases`` (token -> the part it stands for) and
    ``groups`` (token -> the parts it stands for, any of them)."""

    aliases: Mapping[str, str] = field(default_factory=dict)
    groups: Mapping[str, Sequence[str]] = field(default_factory=dict)

    def means(self, token: str) -> frozenset[str]:
        meaning = {token, *self.groups.get(token, ())}
        if token in self.aliases:
            meaning.add(self.aliases[token])
        return frozenset(meaning)


@dataclass(frozen=True)
class Item:
    """One selectable thing: ``key`` is what a selection returns, ``names`` what it is known by."""

    key: str
    names: tuple[str, ...]


def _parts(name: str) -> set[str]:
    return {p for p in re.split(r"[-/]", name) if p}


def _by_name(word: str, name: str) -> bool:
    components = name.split("/")
    return (
        word == name
        or word in components
        or any(word == "/".join(components[i:]) for i in range(len(components)))
    )


def matches(word: str, item: Item, vocabulary: Vocabulary) -> bool:
    """Whether ``word`` selects ``item`` (the module docstring's rules)."""
    if word == "all":
        return True
    if any(_by_name(word, name) for name in item.names):
        return True
    parts = set().union(*(_parts(name) for name in item.names))
    tokens = [t for t in word.split("-") if t]
    return bool(tokens) and all(vocabulary.means(t) & parts for t in tokens)


def resolve(words: Sequence[str], items: Sequence[Item], vocabulary: Vocabulary) -> list[str]:
    """The keys of the items the words select, in ``items`` order. Raises :class:`SelectError`
    when no word is given or any word selects nothing; every such word is named at once."""
    if not words:
        raise SelectError(
            "say what to select: all, or one or more of " + ", ".join(i.key for i in items)
        )
    unmatched = [w for w in words if not any(matches(w, i, vocabulary) for i in items)]
    if unmatched:
        raise SelectError(
            f"{', '.join(repr(w) for w in unmatched)} selects nothing; the choices are "
            + (", ".join(i.key for i in items) or "(none declared)")
        )
    return [i.key for i in items if any(matches(w, i, vocabulary) for w in words)]
