"""`<x` and `>x` read as intervals: they count only where they disagree (Sarah, 9 Dec 2026).

Titres here are invented. The scale is log2(titre/10), so 10 is 0, 20 is 1, 40 is 2.
"""

import math

from af.chart import control


def test_plotting_half_below_and_twice_above():
    """`<x` plots at half the limit, `>x` at twice it; both name the limit itself."""
    below, plain, above = control.readings(["<10", "40", ">2560"])
    assert (below.value, below.limit, below.kind) == (-1.0, 0.0, -1)
    assert (plain.value, plain.limit, plain.kind) == (2.0, 2.0, 0)
    assert (above.value, above.limit, above.kind) == (9.0, 8.0, 1)


def test_below_threshold_keeps_log_num_position():
    """The `<` position is the one the R port already draws, so nothing moves on a chart."""
    assert [r.value for r in control.readings(["<10", "<40"])] == control.log_num(["<10", "<40"])


def test_unreadable_titres_are_nan():
    assert all(math.isnan(r.value) for r in control.readings(["*", "", "rubbish"]))


def test_agreement_with_a_plain_value():
    below_40, below_10, above_40 = control.readings(["<40", "<10", ">40"])
    assert control.covers(below_40, 1.0)  # <40 may be 20
    assert not control.covers(below_40, 2.0)  # but not 40 itself
    assert not control.covers(below_10, 0.0)  # <10 cannot be 10: Sarah's example
    assert control.covers(above_40, 3.0)  # >40 may be 80
    assert not control.covers(above_40, 2.0)


def test_difference_is_zero_where_the_two_agree():
    """Sarah: <40 and 20 are consistent; <10 and 10 are one unit apart."""
    assert control.differences(control.readings(["<40", "20"])) == [0.0]
    assert control.differences(control.readings(["<10", "10"])) == [-1.0]
    assert control.differences(control.readings([">2560", "5120"])) == [0.0]
    assert control.differences(control.readings([">2560", "2560"])) == [1.0]


def test_two_censored_readings_agree_on_the_same_side():
    assert control.differences(control.readings(["<10", "<40"])) == [0.0]
    assert control.differences(control.readings([">80", ">640"])) == [0.0]
    # one below 40 and one above 10 can both be 20; one below 10 and one above 40 cannot
    assert control.differences(control.readings(["<40", ">10"])) == [0.0]
    assert control.differences(control.readings(["<10", ">40"])) == [-1.0 - 3.0]


def test_deviations_put_an_agreeing_reading_on_the_centre():
    rs = control.readings(["<40", "<10", "80"])
    assert control.deviations(rs, 1.0) == [1.0, -1.0, 3.0]  # <40 agrees with 20, <10 cannot


def test_centre_includes_censored_readings():
    assert control.centre_of(control.readings(["<10", "10", "40"])) == 0.0
    assert control.centre_of(control.readings(["*", "*"])) == 0.0


def test_a_low_reading_is_never_flagged_high():
    """A `<` can only ever say the titre is LOW: against a low centre it says nothing."""
    series = control.readings(["<2560"] * 6)
    result = control.hi_rules_censored(series, centre=1.0, threshold=1.0)
    assert result.counts == (0,) * 8


def test_an_inconsistent_low_run_is_flagged():
    """Eight `<10` against a centre of 40 is a run beyond the centre, so rule 3 fires."""
    series = control.readings(["<10"] * 8)
    result = control.hi_rules_censored(series, centre=2.0, threshold=1.0)
    assert result.counts[2] == 1  # 8 >=1: one run
    assert result.counts[0] == 8  # 1 >=3 counts points: each of the eight is 3 units low


def test_same_as_the_port_when_nothing_is_censored():
    titres = ["20", "40", "20", "80", "20", "40", "160", "20", "40", "20"]
    rs = control.readings(titres)
    centre = control.centre_of(rs)
    mine = control.hi_rules_censored(rs, centre, 1.0)
    theirs = control.hi_rules(control.log_num(titres), centre, 1.0)
    assert mine.counts == theirs.counts
    assert mine.results == theirs.results


def test_missing_readings_do_not_poison_later_differences():
    """A gap makes its own two differences NaN and leaves the rest alone (R's NA)."""
    steps = control.differences(control.readings(["20", "*", "20", "80"]))
    assert math.isnan(steps[0]) and math.isnan(steps[1])
    assert steps[2] == -2.0
