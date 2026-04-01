from dataclasses import dataclass
from typing import Any, Optional
from pandas import DataFrame

@dataclass
class Node:
    '''Represent a node in a decision tree. Can be intermediary or end of tree'''
    depth : int
    split_column : Optional[Any] = None
    split_value : Optional[Any] = None
    prediction : Optional[int] = None
    gini_gain : Optional[float] = None
    left : Optional[Node] = None
    right : Optional[Node] = None
    df : Optional[DataFrame] = None
    terminal : Optional[bool] = False

    def __str__(self) -> str:
        return (f"Node at depth : {self.depth} splitting at {self.split_column} with {self.split_value}\ngini gain of {self.gini_gain} with prediction {self.prediction}")