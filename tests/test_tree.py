import pandas as pd
import pytest

from src.tree import DecisionTreeClassifier
from src.node import Node
from src.utils import _apply_splitting_on_df


@pytest.fixture
def toy_df():
    return pd.DataFrame({
        "color": pd.Series(["red", "red", "blue", "blue", "red", "blue"], dtype="category"),
        "age": [10, 12, 30, 32, 11, 31],
        "target": [0, 0, 1, 1, 0, 1],
    })


def test_init_sets_parameters():
    clf = DecisionTreeClassifier(max_depth=5, min_sample_size=2)
    assert clf.max_depth == 5
    assert clf.min_sample_size == 2
    assert clf.nodes == []


def test_best_split_returns_node(toy_df):
    clf = DecisionTreeClassifier(max_depth=3, min_sample_size=1)

    node = clf._best_split(
        toy_df,
        dep_var="target",
        cats=["color"],
        conts=["age"],
        depth=0,
    )

    assert isinstance(node, Node)


def test_best_split_sets_depth(toy_df):
    clf = DecisionTreeClassifier(max_depth=3, min_sample_size=1)

    node = clf._best_split(
        toy_df,
        dep_var="target",
        cats=["color"],
        conts=["age"],
        depth=2,
    )

    assert node.depth == 2


def test_best_split_prediction_is_mean(toy_df):
    clf = DecisionTreeClassifier(max_depth=3, min_sample_size=1)

    node = clf._best_split(
        toy_df,
        dep_var="target",
        cats=["color"],
        conts=["age"],
        depth=0,
    )

    assert node.prediction == toy_df["target"].astype(float).mean()


def test_fit_creates_root(toy_df):
    clf = DecisionTreeClassifier(max_depth=3, min_sample_size=1)
    clf.fit(toy_df, dep_var="target", cats=["color"], conts=["age"])

    assert clf.root is not None
    assert isinstance(clf.root, Node)


def test_fit_populates_nodes(toy_df):
    clf = DecisionTreeClassifier(max_depth=3, min_sample_size=1)
    clf.fit(toy_df, dep_var="target", cats=["color"], conts=["age"])

    assert len(clf.nodes) > 0


def test_tree_respects_max_depth(toy_df):
    clf = DecisionTreeClassifier(max_depth=1, min_sample_size=1)
    clf.fit(toy_df, dep_var="target", cats=["color"], conts=["age"])

    assert all(node.depth <= 1 for node in clf.nodes)


def test_apply_splitting_on_df_with_categorical(toy_df):
    df_left, df_right = _apply_splitting_on_df(
        toy_df,
        split_column="color",
        split_value="red",
        cats=["color"],
        conts=["age"],
    )

    assert all(df_left["color"] == "red")
    assert all(df_right["color"] != "red")


def test_apply_splitting_on_df_with_continuous(toy_df):
    df_left, df_right = _apply_splitting_on_df(
        toy_df,
        split_column="age",
        split_value=20,
        cats=["color"],
        conts=["age"],
    )

    assert all(df_left["age"] < 20)
    assert all(df_right["age"] >= 20)