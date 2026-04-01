import pandas as pd
from .node import Node

def _apply_splitting_on_df(df : pd.DataFrame, split_column, split_value, cats, conts) -> tuple[pd.DataFrame, pd.DataFrame]:
    if split_value in cats:
        mask = df[split_column] != cats
    else :
        mask = df[split_column] < cats
    return (df[mask], df[~mask])