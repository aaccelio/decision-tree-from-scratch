#external project imports
import pandas as pd
import numpy as np
from collections import deque
#internal project imports
from .metrics import gini_gain
from .node import Node
from .utils import _apply_splitting_on_df

class DecisionTreeClassifier:
    '''My proposition for a tree classifier. Naive and not totally optimized, but hey, it works!'''
    def __init__(self, max_depth=20, min_sample_size=3, min_gini_gain=0.10) -> None:
        self.max_depth, self.min_sample_size, self.min_gini_gain = max_depth, min_sample_size, min_gini_gain
        self.index = 0
        self.nodes = []
    
    def fit(self, df:pd.DataFrame, dep_var, cats, conts) -> None:
        '''launch the construction of the tree'''
        self.root_node = self._build_tree(df, 0, dep_var, cats, conts)
    
    def _build_tree(self, df:pd.DataFrame, depth: int, dep_var, cats, conts) -> Node:
        '''build the tree using a BFS method.'''
        nodes_local= deque()
        root_node = self._best_split(df, dep_var=dep_var, cats=cats, conts=conts, depth=depth)
        nodes_local.append(root_node)
        self.cats = cats
        self.conts = conts

        while(len(nodes_local)>0):
            current_node = nodes_local.popleft()
            self.nodes.append(current_node)

            df_left, df_right = _apply_splitting_on_df(
                current_node.df, 
                current_node.split_column, 
                current_node.split_value, 
                cats=cats,
                conts=conts)
            
            '''condition ajout des nodes :
            0. noeud pas pur : df[dep_var].unique() != 1
            1. current_node gini > 0
            2. index du current node pas égal à max_depth (sinon les enfants iraient trop loin)
            3. puis si le sample devient trop petit pour être splitté : len(df) > min_sample_size
            4. Et enfin, sur chacun des enfants, les df doivent contenir des valeurs.
            '''

            if (current_node.df[dep_var].nunique() != 1 and 
                current_node.gini_gain > self.min_gini_gain and
                current_node.depth+1<self.max_depth and
                len(current_node.df) > self.min_sample_size):
                if (len(df_left) > 0):
                    left_node = self._best_split(
                        df_left,
                        dep_var=dep_var,
                        cats=cats,
                        conts=conts,
                        depth=current_node.depth+1)
                    current_node.left = left_node
                    nodes_local.append(left_node)
                if (len(df_right) > 0):
                    right_node = self._best_split(
                        df_right,
                        dep_var=dep_var,
                        cats=cats,
                        conts=conts,
                        depth=current_node.depth+1)
                    current_node.right = right_node
                    nodes_local.append(right_node)
            else:
                current_node.terminal = True
        return root_node

    def _best_split(self, df_local : pd.DataFrame, dep_var, cats, conts, depth) -> Node:
        '''Find the best split for a given node, using the gini gain'''
        split_list = []
        for c in df_local.columns:
            if c in cats and c != dep_var:
                classes = df_local[c].cat.categories
                for cl in classes:
                    critere_splitting = df_local[c]==cl
                    ens_g = df_local[critere_splitting]
                    ens_d = df_local[~critere_splitting]
                    if (len(df_local[dep_var]) > 0):
                        split_list.append([c, cl, gini_gain(df_local[dep_var], ens_g[dep_var],ens_d[dep_var]), ens_g, ens_d])
            if c in conts and c != dep_var:
                df_local[c] = df_local[c].astype(float)
                median = df_local[c].median()
                critere_splitting = df_local[c] < median
                ens_g = df_local[critere_splitting]
                ens_d = df_local[~critere_splitting]
                if (len(df_local[dep_var]) > 0): 
                    split_list.append([c, median, gini_gain(df_local[dep_var], ens_g[dep_var],ens_d[dep_var]), ens_g, ens_d])
        split_list.sort(key=lambda x : x[2], reverse=True)
        best_split_node = Node(
            depth=depth, 
            split_column=split_list[0][0],
            split_value= split_list[0][1],
            gini_gain=split_list[0][2],
            prediction=df_local[dep_var].astype('float').mean(),
            df=df_local)
        return best_split_node

    def predict(self, x : pd.Series) -> float:
        '''recursively goes through the tree to find the terminal node that matches the inputs data'''
        if (len(x)) != len(self.root_node.df.columns):
            raise ValueError('cannot predict on data that do not have the correct shape')
        x = x.to_dict()
        current_node = self.root_node
        while (not current_node.terminal):
            #logique de décision entre node gauche et droit
            if (current_node.split_column in self.cats):
                if current_node.split_value==x[current_node.split_column] :
                    next_node = current_node.left
                else:
                    next_node = current_node.right                                    
            elif (current_node.split_column in self.conts):
                if current_node.split_value > x[current_node.split_column] :
                    next_node = current_node.left
                else :
                    next_node = current_node.right
            else:
                raise ValueError(f'error on data : cannot find the column in conts or cats : {current_node.split_column} \n cats : {self.cats} \n conts : {self.conts}')
            current_node = next_node
        return current_node.prediction
