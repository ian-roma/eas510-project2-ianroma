
# AI Assistance: I used Claude to help with the basic structure of the file and to debug

""" config.py - settings included: seed, data files, split years, featrures, and hyperparameters"""
import sys # lets this file read what I write after "python main.py" -- full
from pathlib import Path # file and folder paths

SEED = 42 # one random seed for the CV folds and every tree, so each run gives the same results

FULL = "--full" in sys.argv #true if i run: python main.py --full
DATA = "data/clean/ces_clean_full.csv" if FULL else "data/sample/ces_clean_sample.csv" # full file (459k rows but now here) or the 16k shorter sample
OUT = Path("results/full") if FULL else Path("results/sample") # full and sample results go in separate folders

TRAIN_LAST_YEAR = 2020 # train on 2010-2020 elections
TEST_FIRST_YEAR = 2022 # test on 2022 midterm and 2024 presidential

NUMERIC = ["age", "educ", "income", "news_interest", "voted_primary", "voted_prior_pres"] # numeric features
CATEGORICAL = ["race_group", "housing", "party", "state"] # categorical features (0/1 columns in practice")

CV_FOLDS = 5 # number of cross validation folds
MAX_DEPTH = [3, 4, 5, 6] # grid search: readable trees only, at most 6 questions deep
MIN_LEAF = [500, 1000, 2000] if FULL else [25, 50, 100] # grid search: smallest group a leaf can hold 
EXPERIMENT_LEAF = 1000 if FULL else 35 # experiment 3: minimum leaf size with no depth limit

BAND = (0.3, 0.7) # subjects of interest: profiles whose turnout is between 30% and 70%
