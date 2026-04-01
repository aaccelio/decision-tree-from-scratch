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


@pytest.fixture
def fitted_clf(toy_df):
    clf = DecisionTreeClassifier(max_depth=3, min_sample_size=1)
    clf.fit(toy_df, dep_var="target", cats=["color"], conts=["age"])
    return clf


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


def test_fit_populates_nodes(toy_df):
    clf = DecisionTreeClassifier(max_depth=3, min_sample_size=1)
    clf.fit(toy_df, dep_var="target", cats=["color"], conts=["age"])

    assert len(clf.nodes) > 0


def test_fit_sets_root_node(toy_df):
    clf = DecisionTreeClassifier(max_depth=3, min_sample_size=1)
    clf.fit(toy_df, dep_var="target", cats=["color"], conts=["age"])

    assert clf.root_node is not None
    assert isinstance(clf.root_node, Node)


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


def test_apply_splitting_preserves_all_rows(toy_df):
    df_left, df_right = _apply_splitting_on_df(
        toy_df,
        split_column="age",
        split_value=20,
        cats=["color"],
        conts=["age"],
    )

    assert len(df_left) + len(df_right) == len(toy_df)


def test_fit_stores_feature_lists(toy_df):
    clf = DecisionTreeClassifier(max_depth=3, min_sample_size=1)
    clf.fit(toy_df, dep_var="target", cats=["color"], conts=["age"])

    assert clf.cats == ["color"]
    assert clf.conts == ["age"]


def test_predict_returns_value_for_valid_row(fitted_clf):
    x = pd.Series({
        "color": "red",
        "age": 9,
        "target": 0,
    })

    pred = fitted_clf.predict(x)

    assert pred is not None
    assert isinstance(pred, (int, float))


def test_predict_red_example_close_to_zero(fitted_clf):
    x = pd.Series({
        "color": "red",
        "age": 11,
        "target": 0,
    })

    pred = fitted_clf.predict(x)

    assert pred <= 0.5


def test_predict_blue_example_close_to_one(fitted_clf):
    x = pd.Series({
        "color": "blue",
        "age": 31,
        "target": 1,
    })

    pred = fitted_clf.predict(x)

    assert pred >= 0.5


def test_predict_raises_on_wrong_shape_missing_column(fitted_clf):
    x = pd.Series({
        "color": "red",
        "age": 11,
    })

    with pytest.raises(ValueError):
        fitted_clf.predict(x)


def test_predict_on_terminal_root_returns_prediction(toy_df):
    root = Node(df=toy_df, depth=0)
    root.terminal = True
    root.prediction = 0.42

    clf = DecisionTreeClassifier(max_depth=3, min_sample_size=1)
    clf.root_node = root
    clf.cats = ["color"]
    clf.conts = ["age"]

    x = pd.Series({
        "color": "red",
        "age": 11,
        "target": 0,
    })

    pred = clf.predict(x)

    assert pred == 0.42


def test_predict_raises_if_split_column_not_in_cats_or_conts(toy_df):
    root = Node(df=toy_df, depth=0)
    left = Node(df=toy_df.iloc[:3], depth=1)
    right = Node(df=toy_df.iloc[3:], depth=1)

    left.terminal = True
    left.prediction = 0.0

    right.terminal = True
    right.prediction = 1.0

    root.terminal = False
    root.split_column = "fare"
    root.split_value = 100
    root.left = left
    root.right = right

    clf = DecisionTreeClassifier(max_depth=3, min_sample_size=1)
    clf.root_node = root
    clf.cats = ["color"]
    clf.conts = ["age"]

    x = pd.Series({
        "color": "red",
        "age": 11,
        "target": 0,
    })

    with pytest.raises(ValueError):
        clf.predict(x)


def test_manual_predict_categorical_left(toy_df):
    root = Node(df=toy_df, depth=0)
    left = Node(df=toy_df[toy_df["color"] == "red"], depth=1)
    right = Node(df=toy_df[toy_df["color"] != "red"], depth=1)

    left.terminal = True
    left.prediction = 0.0

    right.terminal = True
    right.prediction = 1.0

    root.terminal = False
    root.split_column = "color"
    root.split_value = "red"
    root.left = left
    root.right = right

    clf = DecisionTreeClassifier(max_depth=3, min_sample_size=1)
    clf.root_node = root
    clf.cats = ["color"]
    clf.conts = ["age"]

    x = pd.Series({
        "color": "red",
        "age": 50,
        "target": 0,
    })

    pred = clf.predict(x)

    assert pred == 0.0


def test_manual_predict_categorical_right(toy_df):
    root = Node(df=toy_df, depth=0)
    left = Node(df=toy_df[toy_df["color"] == "red"], depth=1)
    right = Node(df=toy_df[toy_df["color"] != "red"], depth=1)

    left.terminal = True
    left.prediction = 0.0

    right.terminal = True
    right.prediction = 1.0

    root.terminal = False
    root.split_column = "color"
    root.split_value = "red"
    root.left = left
    root.right = right

    clf = DecisionTreeClassifier(max_depth=3, min_sample_size=1)
    clf.root_node = root
    clf.cats = ["color"]
    clf.conts = ["age"]

    x = pd.Series({
        "color": "blue",
        "age": 50,
        "target": 1,
    })

    pred = clf.predict(x)

    assert pred == 1.0


def test_manual_predict_continuous_left(toy_df):
    root = Node(df=toy_df, depth=0)
    left = Node(df=toy_df[toy_df["age"] < 20], depth=1)
    right = Node(df=toy_df[toy_df["age"] >= 20], depth=1)

    left.terminal = True
    left.prediction = 0.0

    right.terminal = True
    right.prediction = 1.0

    root.terminal = False
    root.split_column = "age"
    root.split_value = 20
    root.left = left
    root.right = right

    clf = DecisionTreeClassifier(max_depth=3, min_sample_size=1)
    clf.root_node = root
    clf.cats = ["color"]
    clf.conts = ["age"]

    x = pd.Series({
        "color": "blue",
        "age": 10,
        "target": 0,
    })

    pred = clf.predict(x)

    assert pred == 0.0


def test_manual_predict_continuous_right_on_equal_threshold(toy_df):
    root = Node(df=toy_df, depth=0)
    left = Node(df=toy_df[toy_df["age"] < 20], depth=1)
    right = Node(df=toy_df[toy_df["age"] >= 20], depth=1)

    left.terminal = True
    left.prediction = 0.0

    right.terminal = True
    right.prediction = 1.0

    root.terminal = False
    root.split_column = "age"
    root.split_value = 20
    root.left = left
    root.right = right

    clf = DecisionTreeClassifier(max_depth=3, min_sample_size=1)
    clf.root_node = root
    clf.cats = ["color"]
    clf.conts = ["age"]

    x = pd.Series({
        "color": "blue",
        "age": 20,
        "target": 1,
    })

    pred = clf.predict(x)

    assert pred == 1.0