"""af.chain.passage: the older pipeline's last-step egg test, a port of ae's passage reading.

Every expected value below is ae's own verdict: each string was put in a synthetic chart and read
with ae_backend (`Passage::is_egg()`), 5 Dec 2026. The port was also measured against ae on every
passage string of the reference charts (private data, not here): 0 disagreements.
"""

import pytest

from af.chain.passage import last_step_is_egg
from af.map.vaccines import passage_class

AE_IS_EGG = [
    # ae refuses a reading with two or more unrecognised steps (deconstructed_t::good())
    # and keeps the string whole: egg then only if it says EGG or EMBRYON (06's review, 5 Dec 2026)
    ("N/A, E1", False),
    ("ZZ/YY/E1", False),
    ("AB/CD/E3", False),
    ("NIL/NA/E4", False),
    ("AA,BB,E5", False),
    ("Q.EGG-1 Px(AM2AL2)", True),
    ("MDCK1/ZZ/E1", True),
    ("E?/E?", True),
    ("MDCKX/E1", True),
    ("N/A, MDCK1", False),
    ("E3/E2SIAT1 (2022-12-11)", False),
    ("E3", True),
    ("E4(AM2AL2)", True),
    ("MDCK1/E2", True),
    ("SIAT1", False),
    ("E3/SPE1/E1", True),
    ("E3SPF1/E1", True),
    ("E3/D9/SPE1/E6", True),
    ("EGG", True),
    ("EGG2", True),
    ("e3", True),
    ("EX", True),
    ("E?", True),
    ("MDCKX/E1", True),
    ("MDCK-MIX2/MDCK1", False),
    ("MDCKMIX1/E1", True),
    ("QMC2/SIAT1", False),
    ("OR", False),
    ("ORIGINAL", False),
    ("CS/E1", False),
    ("CLINICAL SPECIMEN", False),
    ("EMBRYONATED HEN EGG", True),
    ("embryonated hen egg", True),
    ("passage details: E3", True),
    ("PASSAGE-E2", True),
    ("E2 3", True),
    ("SIAT1 2", False),
    ("2", False),
    ("E3/SIAT1/E1 (2020-01-31)", True),
    ("", False),
    ("E3;SIAT1", False),
    ("UNKNOWN EGG", True),
    ("SPFCE1", True),
    ("E3(ABCDEFGHIJ)", False),
    ("E1/MDCK1,E2", True),
    ("AM1AL3", False),
    ("D2", True),
    ("SPFCK1", False),
    ("E3/E2+SIAT1", False),
    ("E 3", True),
    ("E3/C1", False),
    ("C1/E2", True),
    ("ORIGINAL/E1", False),
    ("N/A, MDCK1", False),
    ("MDCK1 (2019)", False),
    ("E2/S1", False),
    ("AB12345678", False),
    ("E3/E2SIAT1", False),
    ("E2/SIAT1/E1", True),
    ("CLINICAL SPECIMEN/E2", False),
    ("DIRECT/E1", False),
    ("ORG/E2", False),
    ("SPF3/MDCK1", False),
    ("MDCK1/SPF3", True),
    ("E3/E2SIAT1 (2021-05-05)", False),
    ("SIAT2/E1 (2021-05-05)", True),
    ("embryonated egg", True),
    ("E3 (2021)", True),
    ("E2/(AM1)", False),
    ("egg-adapted/E1", True),
    ("MDCK1/EGG", True),
]


@pytest.mark.parametrize("passage, egg", AE_IS_EGG)
def test_the_last_step_reads_as_ae_reads_it(passage, egg):
    assert last_step_is_egg(passage) is egg


def test_egg_then_cell_is_where_the_two_egg_tests_differ():
    # any step in eggs (af's own, Sarah 29 Sep 2026) against the last step (ae's)
    assert passage_class("E3/E2SIAT1 (2021-05-05)", "") == "egg"
    assert not last_step_is_egg("E3/E2SIAT1 (2021-05-05)")
    assert passage_class("SIAT2/E1", "") == "egg" and last_step_is_egg("SIAT2/E1")
