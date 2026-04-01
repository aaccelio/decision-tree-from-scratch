# Decision Tree Classifier from Scratch

This is my interpretation of a decision tree classifier, written in python using mainly pandas.
This was built to get back to hands-on experience in ML and better understand tree-based models, split selection, metrics to guide the splits ...

## Table of Contents
- [Project Goal](#project-goal)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Tests](#tests)
- [Limitations](#limitations)
- [Learning Outcomes](#learning-outcomes)

## Project Goal
This implementation is intentionally simple and not optimized, and it is not intended to compete with libraries such as scikit-learn.
The goal was rather to reimplement a decision tree classifier from scratch, using first paper and pencils and then pandas. Designed to be BFS !

## Features
- Binary decision tree classifier
- Works with continuous and categorical features
- Split selection using Gini Gain
- Tree construction using a breadth-first approach
- Prediction
- Basic unit tests

## Project Structure
- src contains : 
    - `metrics.py` : implementation of gini impurity and gini gain
    - `node.py` : dataclass for tree nodes
    - `tree.py` : main classifier implementation
    - `utils.py` : contains a helper function
- `tests/` contains the unit tests

## Installation
Clone this repository and make sure the following dependencies are installed:

- `numpy`
- `pandas`
- `pytest`
- `seaborn`

For example:

```bash
pip install numpy pandas pytest
```
## Usage
minimal example :

```python
model = DecisionTreeClassifier(max_depth,max_sample_size,min_gini_gain)
model.fit(training_dataframe, dep_var, categorical_columns, continuous_columns)
model.predict(validation_dataframe.iloc[0])
```

Also considering checking [this notebook](titanic_classifier_example.ipynb) with the titanic seaborn dataset.
## Tests
To run tests:
```bash
python -m pytest
```

## Limitation
As explained, this model is really simplified and not intended for production use : 
- No pruning
- Only one method to select the best split
- Continuous columns splitting only using median
- Can be optimized on computation

## Learning outcomes
This side project was intended to :
- strenghthen my pandas skills
- go beyond prepackaged libraries or module, step in ML logics
- get comfortable with a simple tree architecture to understand its deeper logic

## Author
10+ years of consulting in digital transformation, with a background of SWE & AI.
I'm developing technical skills to be able to architect AI components.