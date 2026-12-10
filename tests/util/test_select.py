"""Selectors: the words a person types, resolved by name (af.util.select)."""

import pytest

from af.util.select import Item, SelectError, Vocabulary, resolve

# Invented names in the shape of the store's: <subtype>-<assay>[-<animal>]-<lab>.
DATASETS = [
    "chains/laba/h3-hi-guinea-pig-laba/main",
    "chains/laba/h3-hint-laba/main",
    "chains/labb/h3-prn-labb/main",
    "chains/labc/h3-fra-labc/main",
    "chains/labb/h1pdm-hi-turkey-labb/main",
    "chains/labc/bvic-hi-chicken-labc/main",
]
# Q627 (Sarah, 10 Dec 2026): neut is every neutralisation assay, HINT included.
WORDS = Vocabulary(aliases={"h1": "h1pdm"}, groups={"neut": ["fra", "prn", "hint"]})


def datasets() -> list[Item]:
    return [Item(d, (d,)) for d in DATASETS]


def test_h3_neut_selects_exactly_the_three_neutralisation_datasets() -> None:
    assert resolve(["h3-neut"], datasets(), WORDS) == [
        "chains/laba/h3-hint-laba/main",
        "chains/labb/h3-prn-labb/main",
        "chains/labc/h3-fra-labc/main",
    ]


def test_h3_neut_selects_the_round_slots_by_their_report_names() -> None:
    """A round's slot is known by its folder and by the chain it draws."""
    slots = [
        Item("h3-hi-guinea-pig-laba", ("h3-hi-guinea-pig-laba", DATASETS[0])),
        Item("h3-hint-laba", ("h3-hint-laba", DATASETS[1])),
        Item("h3-neut-labb", ("h3-neut-labb", DATASETS[2])),
        Item("h3-neut-labc", ("h3-neut-labc", DATASETS[3])),
        Item("h1-labb", ("h1-labb", DATASETS[4])),
    ]
    assert resolve(["h3-neut"], slots, WORDS) == ["h3-hint-laba", "h3-neut-labb", "h3-neut-labc"]
    assert resolve(["h1-labb"], slots, WORDS) == ["h1-labb"]


def test_subtype_lab_alias_and_union_in_config_order() -> None:
    assert resolve(["h1-labb"], datasets(), WORDS) == ["chains/labb/h1pdm-hi-turkey-labb/main"]
    assert resolve(["bvic", "h3-guinea-pig"], datasets(), WORDS) == [
        "chains/laba/h3-hi-guinea-pig-laba/main",
        "chains/labc/bvic-hi-chicken-labc/main",
    ]
    assert resolve(["all"], datasets(), WORDS) == DATASETS


def test_a_dataset_by_any_spelling_of_its_name() -> None:
    for word in ("h3-prn-labb", "labb/h3-prn-labb/main", "chains/labb/h3-prn-labb/main"):
        assert resolve([word], datasets(), WORDS) == ["chains/labb/h3-prn-labb/main"]


def test_a_word_that_selects_nothing_is_an_error_naming_it() -> None:
    with pytest.raises(SelectError, match="'h5' selects nothing"):
        resolve(["h3", "h5"], datasets(), WORDS)
    with pytest.raises(SelectError, match="say what to select"):
        resolve([], datasets(), WORDS)


def test_an_empty_group_matches_only_its_literal_name() -> None:
    """Until a group is decided it is empty, and selects only names that carry the word."""
    plain = Vocabulary(groups={"neut": []})
    with pytest.raises(SelectError, match="'h3-neut' selects nothing"):
        resolve(["h3-neut"], datasets(), plain)
