import pandas as pd
import numpy as np

def _gini_impurity(y) -> float:
    if len(y)==0 : return 0.0
    y = pd.Series(y)
    nb_classes = y.unique()
    gini_per_classes = []

    for i in nb_classes:
        pi = (y == i).sum() / len(y)
        gini_per_classes.append(pi * (1 - pi))

    return np.array(gini_per_classes).sum()

def gini_gain(y, y_left, y_right) -> float:
    len_y, len_y_left, len_y_right = len(y), len(y_left), len(y_right)

    if len_y==0:
        raise ValueError('y cannot be empty')
    
    impurity_left = _gini_impurity(y_left)
    impurity_right = _gini_impurity(y_right)
    pondered_sum = (len_y_left/len_y) * impurity_left + (len_y_right/len_y) * impurity_right
    return _gini_impurity(y) - pondered_sum