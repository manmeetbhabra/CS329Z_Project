"""harness.results: the McNemar test used for the paper's p-values."""

from harness.results import mcnemar


def test_mcnemar_identical_sets():
    assert mcnemar({"a", "b"}, {"a", "b"}) == 1.0


def test_mcnemar_one_sided():
    # 6 cases caught only by the second system: p = 2 * (1/2)^6
    assert round(mcnemar(set(), set("abcdef")), 4) == 0.0312


def test_mcnemar_is_symmetric():
    a, b = {"1", "2", "3"}, {"3", "4", "5", "6", "7"}
    assert mcnemar(a, b) == mcnemar(b, a)
