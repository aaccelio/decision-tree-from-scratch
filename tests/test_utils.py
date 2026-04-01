import pandas as pd
from src.utils import _apply_splitting_on_df


def test_split_categorical_column():
    df = pd.DataFrame({
        "sex": ["male", "female", "male", "female"],
        "age": [22, 38, 26, 35]
    })

    df_left, df_right = _apply_splitting_on_df(
        df=df,
        split_column="sex",
        split_value="female",
        cats=["sex"],
        conts=["age"]
    )

    assert len(df_left) == 2
    assert len(df_right) == 2
    assert all(df_left["sex"] == "female")
    assert all(df_right["sex"] == "male")


def test_split_continuous_column():
    df = pd.DataFrame({
        "sex": ["male", "female", "male", "female"],
        "age": [22, 38, 26, 35]
    })

    df_left, df_right = _apply_splitting_on_df(
        df=df,
        split_column="age",
        split_value=30,
        cats=["sex"],
        conts=["age"]
    )

    assert len(df_left) == 2
    assert len(df_right) == 2
    assert all(df_left["age"] < 30)
    assert all(df_right["age"] >= 30)


def test_split_keeps_all_rows():
    df = pd.DataFrame({
        "sex": ["male", "female", "male", "female"],
        "age": [22, 38, 26, 35]
    })

    df_left, df_right = _apply_splitting_on_df(
        df=df,
        split_column="age",
        split_value=30,
        cats=["sex"],
        conts=["age"]
    )

    assert len(df_left) + len(df_right) == len(df)


def test_split_all_rows_go_left():
    df = pd.DataFrame({
        "age": [10, 12, 15]
    })

    df_left, df_right = _apply_splitting_on_df(
        df=df,
        split_column="age",
        split_value=20,
        cats=[],
        conts=["age"]
    )

    assert len(df_left) == 3
    assert len(df_right) == 0


def test_split_all_rows_go_right():
    df = pd.DataFrame({
        "age": [30, 40, 50]
    })

    df_left, df_right = _apply_splitting_on_df(
        df=df,
        split_column="age",
        split_value=20,
        cats=[],
        conts=["age"]
    )

    assert len(df_left) == 0
    assert len(df_right) == 3