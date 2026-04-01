#external imports
import pandas as pd
#internal imports
from .node import Node

def _apply_splitting_on_df(df : pd.DataFrame, split_column, split_value, cats, conts) -> tuple[pd.DataFrame, pd.DataFrame]:
    '''Apply a given split on a given df, and returns the two sub dfs'''
    if split_column in cats:
        mask = df[split_column] == split_value
    else :
        mask = df[split_column] < split_value
    return (df[mask], df[~mask])