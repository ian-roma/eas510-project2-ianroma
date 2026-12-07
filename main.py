"""main.py - runs the whole project start to finish 12/6/26

    python main.py      # the 16k respondent sample in data/sample/ -> results/sample/
    python main.py -- full          # all 459,144 respondents in data/clean/ -> results/full/

Steps:
    Load the data cleaned in Stata
    Split by year (train 2010-2020, test 2022 + 2024)
    Fit a baseline dummy; a first tree with no limits, three hand-tuned experiments, and a grid search tree (depth 3-6)
    Score each with a 5-fold CV , training and test accuracy, precision, recall, and F1
    Voter profiles in the .3 - .7 range and three figures (src/evaluate.py)
    Settings in config.py

Sources: Geron (2022)
    Ch. 2: SimpleImputer, OneHotEncoder, ColumnTransformer, make_pipeline
    Ch. 3: DummyClassifier, confusion matrix, accuracy, precision, recall, F1
    Ch. 6: DecisionTreeClassifier 

AI Disclaimer: I used Claude and/or Google AI to:
    1: Guide me to sections of Geron (2022) that could be helpful in building the decision tree;
    2: Answer to any confusion I had regarding specific concepts or packages - which packages to download;
    3: Explain how decision trees are used in applied GOTV campaigns - i.e., general guidance to specific variables and observational n requirements; and 
    4: Explain errors so I could debug my code independently 
    5. Generate templates and initial structures

"""

# Below are the imports - these load the tools from pandas and scikit learns
    # google AI helped me understand what each of these imports were doing specifically

from pathlib import Path # file and folder paths
import pandas as pd # load in pandas
from sklearn.compose import ColumnTransformer # imports ColumnTransformer to apply different preprocessing steps to specific subsets of columns simultaneously
from sklearn.dummy import DummyClassifier # the baseline model which ignores input features
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score # grid search, the 5 CV folds, and CV scores
from sklearn.impute import SimpleImputer # fills in missing values with summary statistics (median)
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score # ch. 3 assessment scores
from sklearn.pipeline import make_pipeline # chains multiple processes into a single process
from sklearn.preprocessing import OneHotEncoder # turns one text column into several 0/1 columns
from sklearn.tree import DecisionTreeClassifier # imports decision tree model

# Below state which files to read and which variables are numbers and which are text
# The names of the variables match those that I operationalized directly in Stata (See clean_data.do for how I cleaned the files)

from config import SEED, DATA, OUT, TRAIN_LAST_YEAR, TEST_FIRST_YEAR, NUMERIC, CATEGORICAL, CV_FOLDS, MAX_DEPTH, MIN_LEAF, EXPERIMENT_LEAF  # all settings live in config.py
from src.evaluate import leaf_profiles, save_figures  # voter profiles and figures (src/evaluate.py)
OUT.mkdir(parents=True, exist_ok=True)  # make results/sample or results/full

# Below I load and split the data by year
# the model learns from 2010-2020 and is tested on 2022 and 2024 (elections it never saw)
# note: x holds the features (IV in poli sci terms), and y holds the answer (DV in poli sci terms (voted))

# First, I load the file that I made using clean_data.do; learn from 2010-2020, test on 2022-24
df = pd.read_csv(DATA) # reads my CSV file w/ the sample data
train = df[df["year"] <= TRAIN_LAST_YEAR] # train only on 2010-2020
test = df[df["year"] >= TEST_FIRST_YEAR] # test only on 2022-2024
X_train, y_train = train[NUMERIC + CATEGORICAL], train["voted"] # features (x) as all the numeric/categorical variables above; (y) as binary "voted" variable 
X_test, y_test = test[NUMERIC + CATEGORICAL], test["voted"] # same split as above for the test election years

# Below fills in missing values from stata and turns each text variable into binary 0/1 variables
# B/c it runs inside the pipeline, it should only learn from the training years

prep = ColumnTransformer([ # specifying one recipe for each group of columns (numeric or categorical)
    ("num", SimpleImputer(strategy="median"), NUMERIC),  # for numeric features: impute blanks with training median values
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),  # for categorical features: impute blanks with most frequent value
                          OneHotEncoder(handle_unknown="ignore")), CATEGORICAL), # converts categorical values into 0/1 columns; makes sure a category never seen in training gets all 0s
])

# check: 12k training / 4k test rows on the sample (341,973 / 117,171 on the full data)
print(len(train), len(test)) # prints the number of training and test rows


# THe models:
# A baseline dummy, a first tree with no limits, and three experiments that limit the tree's size

models = {
    "dummy": DummyClassifier(strategy="most_frequent"), # the baseline dummy predicts that everyone votes
    "tree_one": make_pipeline(prep, DecisionTreeClassifier(random_state=SEED)), # the first tree: no size limits yet; random set at 42 for replicability 
    "tree_depth3": make_pipeline(prep, DecisionTreeClassifier(max_depth=3, random_state=SEED)),  # experiment 1: at most 3 questions deep
    "tree_depth10": make_pipeline(prep, DecisionTreeClassifier(max_depth=10, random_state=SEED)), # experiment 2a: up to 10 questions deep
    "tree_depth20": make_pipeline(prep, DecisionTreeClassifier(max_depth=20, random_state=SEED)), # experiment 2b: up to 20 questions deep
    "tree_leaf1000": make_pipeline(prep, DecisionTreeClassifier(min_samples_leaf=EXPERIMENT_LEAF, random_state=SEED)), # experiment 3: every leaf holds 1k+ people (35+ in the sample)
}
cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED) # 5 folds of 2010-2020, each with the same voter/non-voter mix

# Grid search: try every depth x leaf-size pair on the same 5 folds and keep the best by CV accuracy
grid = {"decisiontreeclassifier__max_depth": MAX_DEPTH,  # every depth in the list...
        "decisiontreeclassifier__min_samples_leaf": MIN_LEAF}  # ...paired with every leaf size: 4 x 3 = 12 combinations
search = GridSearchCV(make_pipeline(prep, DecisionTreeClassifier(random_state=SEED)), grid, cv=cv, scoring="accuracy")  # score each combination by CV accuracy
search.fit(X_train, y_train)  # fits 12 combinations x 5 folds = 60 trees, all on 2010-2020 only
print("best settings:", search.best_params_, "| CV accuracy:", round(search.best_score_, 3))  # the winning combination
pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "rank_test_score"]].round(4).to_csv(OUT / "grid_search.csv", index=False)  # save every combination's CV score
models["tuned_tree"] = search.best_estimator_  # the winner becomes the final model, scored in the loop below like the others

# Below fits and scores
# Each model trains on 2010-20, then predicts both the training years and the test years
# The for loop records the four (Ch. 3) scores and prints the confusion matrix 

rows = [] # empty list; one row of scores is added per model per dataset
for name, model in models.items(): # basic for loop; used Claude AI to help with the basic structure of a for loop in python
    model.fit(X_train, y_train) # train on 2010-2020 elections (for the tree: prep learns medians/categories, then the tree learns its splits)
    rows.append({"model": name, "data": "5-fold CV 2010-2020", "accuracy": cross_val_score(model, X_train, y_train, cv=cv).mean(),  # average accuracy on held-out folds: used to compare models
                "leaves": model[-1].get_n_leaves() if name != "dummy" else 1})  # number of leaves = number of voter profiles the tree ends with
    for data_name, X, y in [("train 2010-2020", X_train, y_train), ("test 2022+2024", X_test, y_test)]: # score on training, then on test
        pred = model.predict(X) # prediction step... voted (1) or not (0) for each individual respondent 
        rows.append({"model": name, "data": data_name, # append rows of scores) 
                     "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred), # print accuracy and precision
                     "recall": recall_score(y, pred), "f1": f1_score(y, pred)}) # print recall scores
    print(f"{name} confusion matrix on test [[TN FP] [FN TP]]:\n{confusion_matrix(y_test, model.predict(X_test))}") # prints confusion matrix

# print and save the general scores
    # google AI helped guide me on the below code - this was my first time saving results in Python

results = pd.DataFrame(rows).round(3) # presents results in a table (rounded to 3 decimal places)
print(results.to_string(index=False)) # print said table
results.to_csv(OUT / f"metrics_{Path(DATA).stem}.csv", index=False) # results/full/metrics_ces_clean_full.csv

# Voter profiles and figures for the final model (code in src/evaluate.py)
tuned = models["tuned_tree"]  # the grid-search winner
profiles = leaf_profiles(tuned, train, test)  # one row per leaf: rule, size, turnout in training, 2022, 2024
profiles.to_csv(OUT / "leaf_profiles.csv", index_label="leaf")  # save the profiles table
middle = profiles[profiles["middle_train"]]  # leaves with training turnout between 0.3 and 0.7
print(f"{len(middle)} of {len(profiles)} voter profiles have training turnout between 0.3 and 0.7")
print("  still between 0.3 and 0.7 in 2022:", middle["middle_2022"].sum(), "| in 2024:", middle["middle_2024"].sum())
save_figures(results, tuned, X_test, y_test, OUT)  # accuracy chart, confusion matrix, tree picture