import numpy as np
import pandas as pd
from collections import deque

class Leaf:
    """
        Single leaf for a decision tree.
        Parameters
        ----------
        df_sub : pandas Dataframe
            the set to perfom a split on
        order : int
            the depth of self in the recursive tree
        split_criteria : string
            the criteria used to split this self
    """
    def __init__(self, column, index:int, split_value, df, dep_var) -> None:
        self.column, self.index, self.split_value, self.df, self.dep_var = column, index,split_value,df, dep_var
        self.pred =  df[self.dep_var].astype('float').mean()

    def __getitem__(self, key):
        return self[key]
    
    def __str__(self) -> str:
        return str(f'leaf index {self.index} : column {self.column} with split value {self.split_value}')

class Tree:
    def __init__(self, df:pd.DataFrame, cats:list, conts:list, dep_var, n_epochs = 5, n_min_par_leaf = 20):
        self.df, self.cats, self.conts,self.n_epochs, self.n_min_par_leaf, self.dep_var = df, cats, conts, n_epochs, n_min_par_leaf, dep_var
        self.leaves = {}
        self.keep_splitting = True
        self.index=0

    def gini_impurity(self, df:pd.DataFrame):
        """
        Choix d'architecture: gini impurity = 0 si une seule classe représentée dans le df d'entrée"""
        nb_classes = df[self.dep_var].unique()
        if len(df)>0 :
            gini_sub =[]
            for i in nb_classes:
                subsplit_gini = df[self.dep_var] == i
                pi = len(df[subsplit_gini]) / len(df)
                gini_sub.append(pi * (1-pi))
            return np.array(gini_sub).sum()
        else:
            return 1

    def gini_gain(self, df_ens:pd.DataFrame, df_left:pd.DataFrame, df_right:pd.DataFrame):
        '''
        Compute the gain from the gini impurity
        0. calculer len(colonne de la dep_var ensemble complet), nombre de classes df_ens, len(colonne dep_var ens_g), len(colonne dep_var ens_d), et nombre de classes
        1. initialiser un dict : {ens:gini impurity} 
        2. calculer gini_impurity (sum sur C des p(i) * (1-p(i))) sur les 3 ensembles, les stocker
            2.a gini_impurity ens -> via vectorisation ? shape(C,1)
                2.a.1 pour toutes les classes possibles, i étant un C, p(i) = nb(elements i) / nb(elements tot)
                2.a.2 puis calcul des (1-p(i))
                2.a.3 sum sur vecteur colonne
            2.b stocker le résultat précédent dans le dict
        3. calculer la somme pondérée des impuretés gauches et droits
            3.a sum_pondered = len(ens_g)/len(ens) * impurity_g + len(ens_d)/len(ens) * impurity_d
        4. calculer le gain de gini
            4.a gain_gini = gini_impurity_ens - sum_pondered
        5. retourner le gain_gini
        '''
        len_global, len_g, len_d = len(df_ens), len(df_left), len(df_right)
        impurity_g = self.gini_impurity(df_left)
        impurity_d = self.gini_impurity(df_right)
        pondered_sum = (len_g/len_global) * impurity_g + (len_d/len_global) * impurity_d
        return self.gini_impurity(df_ens) - pondered_sum
    
    def update_keep_splitting(*args):
        return True if args.count(True) else False

    def fit(self):
        '''
        0. Création d'une leaf "mère" dont l'order est de 0, et le split criteria est vide
        1. Création de epochs, actuel_leaf_size à n_min_par_leaf
        1. for leaf in leaves si actuel_leaf_size > n_min_par_leaf et epoch > 0
            1.a appel de leaf.split() et stockage des valeurs reçues dans leaves
            1.b creation de deux nouvelles leaves à partir des ens gauche et droits et stockage dans mon dict leaves
            1.c epoch --
            1.d actual_leaf_size = min(actual_leaf_size, len(ens_gauche sur une colonne), len(ens_droite sur une colonne))
            1.e print(father leaf : {infos de mon dict sur le leaf père}  \n left leaf : {infos de mon dict sur le leaf fils g} \n right leaf : {infos de mon dict sur le leaf fils d} )
        2. print(final tree : {tout mon dict})
        '''
        self.leaves=[]
        leaves_local= deque()
        c, split_value, coef_gini, ens_g, ens_d = self.split(self.df)
        leaves_local.append(Leaf(c, self.index, split_value, ens_g, self.dep_var))
        self.index+=1
        leaves_local.append(Leaf(c, self.index, split_value, ens_d, self.dep_var))
        while(len(leaves_local)>0 and self.n_epochs>0):
            current_leaf = leaves_local.popleft()
            self.leaves.append(current_leaf)
            if isinstance(current_leaf,Leaf):
                cl, split_value_l, coef_gini_l, ens_gl, ens_dl = self.split(current_leaf.df)
                print(f'node : {current_leaf.index} has been split with column {cl} using value {split_value_l} with gini {coef_gini_l}')
                
                #adding left leaf
                self.index+=1
                leaf_g = Leaf(cl, self.index, split_value_l, ens_gl, self.dep_var)
                self.leaves.append(leaf_g) 
                if len(leaf_g.df) > self.n_min_par_leaf : leaves_local.append(leaf_g) 

                #adding right leaf
                self.index+=1
                leaf_d = Leaf(cl, self.index, split_value_l, ens_dl, self.dep_var)
                self.leaves.append(leaf_d)
                if len(leaf_d.df)> self.n_min_par_leaf : leaves_local.append(leaf_d)
            self.n_epochs-=1

    def split(self, df_local : pd.DataFrame):
        '''
        0. initialiser un dict vide
        1. itérer les colonnes
        2. colonne current : est-ce une cat ou cont?
            2.a.1 Si c'est une cat : récupérer le nombre de classes
            2.a.2 faire une boucle indexée de 0 : première classe à i = nb de classes
                2.a.2.1 créer deux ensembles : ens_g et ens_d
                2.a.2.2 calculer le gain de gini
                2.a.3.3 stocker dans le dict : nom de colonne, nom de classe, gain de gini, ens_g, ens_d
            2.b.1 si c'est une con : récupérer la médiane des valeurs
            2.b.2 calculer le gain de gini
            2.b.3 stocker dans le dict : nom de colonne, valeur de la médiane,gain de gini, ens_g, ens_d
         3. Récupérer le max gain de gini sur le dict
        4. retourner l'element max du dict : nom de colonne, valeur ou nom de classe, gain de gini, ens_g, ens_d
        Je dois retourner colonne, valeur, gain de gini (pour info), ens_g, ens_d, pred
        '''
        split_list = []
        for c in df_local.columns:
        #On teste si c'est une colonne de catégories ou continue.
        #possibilité d'optim? n'envoyer que les colonne cats, car les autres sont forcément continues? what if si c'est une DateTime?
            if c in self.cats and c != self.dep_var:
                classes = df_local[c].cat.categories
                for cl in classes:
                    critere_splitting = np.where(df_local[c]==cl, True,False)
                    ens_g = df_local[critere_splitting]
                    ens_d = df_local[~critere_splitting]
                    split_list.append([c, cl, self.gini_gain(df_local, ens_g,ens_d), ens_g, ens_d])
            if c in self.conts :
                df_local[c] = df_local[c].astype(float)
                median = df_local[c].median()
                critere_splitting = df_local[c] < median
                ens_g = df_local[critere_splitting]
                ens_d = df_local[~critere_splitting]
                split_list.append([c, median, self.gini_gain(df_local, ens_g,ens_d), ens_g, ens_d])
        split_list.sort(key=lambda x : x[2], reverse=True)
        return split_list[0]            


    def predict(self, data):
        '''
        Je verrais après
        '''
    
