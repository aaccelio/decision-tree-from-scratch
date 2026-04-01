import pytest
from src.metrics import gini_gain, _gini_impurity

def test_gini_impurity_pure_node():
    assert _gini_impurity([1, 1, 1, 1]) == pytest.approx(0.0)


def test_gini_impurity_balanced_binary():
    assert _gini_impurity([0, 0, 1, 1]) == pytest.approx(0.5)


def test_gini_impurity_unbalanced_binary():
    assert _gini_impurity([0, 0, 0, 1]) == pytest.approx(0.375)


def test_gini_gain_perfect_split():
    assert gini_gain([0, 0, 1, 1], [0, 0], [1, 1]) == pytest.approx(0.5)


def test_gini_gain_useless_split():
    assert gini_gain([0, 0, 1, 1], [0, 1], [0, 1]) == pytest.approx(0.0)


def test_gini_gain_raises_if_parent_is_empty():
    with pytest.raises(ValueError):
        gini_gain([], [], [])
