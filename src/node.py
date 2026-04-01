#external imports
from dataclasses import dataclass
from typing import Any, Optional
from pandas import DataFrame

@dataclass
class Node:
    '''Represent a node in a decision tree. Can be intermediary or end of tree'''
    depth : int
    split_column : Optional[Any] = None
    split_value : Optional[Any] = None
    prediction : Optional[float] = None
    gini_gain : Optional[float] = None
    left : Optional[Node] = None
    right : Optional[Node] = None
    df : Optional[DataFrame] = None
    terminal : Optional[bool] = False
    
    def __repr__(self) -> str:
        return f'node at depth : {self.depth}\n split_column : {self.split_column} \n split_value : {self.split_value} \n prediction : {self.prediction} \n gini gain : {self.gini_gain} \n df_len : {len(self.df)} \n terminal : {self.terminal}'