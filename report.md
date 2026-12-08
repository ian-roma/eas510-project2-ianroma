# Using Decision Trees to Find Voters for a Non-Partisan GOTV Campaign

Ian Roma - EAS 510 - Fall 2026

## Abstract

Get-out-the-vote (GOTV) campaigns have limited budgets, and contacting people who will vote anyway, or who almost never vote, adds little. This project asks whether a decision tree trained on past elections can identify voter profiles whose turnout propensities fall between .3 and .7 (the group most mobilizable), and whether those profiles stay in that range in later elections. I use the Cumulative CES Common Content: 459,144 US citizens with validated turnout in the even-year elections from 2010 to 2024. Models are trained on 2010-2020 and tested on 2022 and 2024, using two voting-history measures and eight demographic and political variables. A baseline that predicts that everyone votes reaches .592 test accuracy. A decision tree tuned with 5-fold cross-validation and limited to six levels reaches .791 (F1 .823) with 53 leaves. Twelve leaves fall in the middle band and hold 49% of training respondents; eleven of them describe people who voted in the last presidential election but not in a primary. Eight of the 12 stayed in the band in 2022 and 10 in 2024, although 11 of 12 turned out lower in the 2022 midterm. The main limitation in my project is that the profiles show who is in the middle, not who would respond to outreach necessarily; survey data also remain unweighted.

## Introduction

Nonpartisan civic groups attempt to raise turnout with reminders, calls, and door knocks on limited budgets. Habitual voters will vote anyway, and people who never vote are not worth the attempt, so the people worth contacting are the ones in between. To reach them, a campaign needs to know who they are in terms it can act on. In political science, turnout is widely studied but ML is another method that can be used to research it. A decision tree is a worthwhile frontier to study because it sorts people with binary yes/no questions, and each final group is a profile with its own unique turnout rate - something that OLS cannot accomplish as easily. 

The scope of this study is US citizens in the CES for the even year general elections from 2010-2024, excluding Louisiana. The goal is nonpartisan outreach, and there is no causal mechanism examined here. Put simply, my research question is: can a decision tree trained on 2010-2020 elections identify readable voter profiles with turnout propensities between .3 and .7, and do these profiles remain the same in 2022 and 2024?

## Background

Campaigns already combine voter files with other data to give each person a turnout score, and the most valuable information comes from citizens behavior, like their voting records (Nickerson & Rogers 2014). However, these scores rely on private data and expensive models. Additionally, a separate line of research uses field experiments to test which kinds of contact increases turnout (Green & Gerber 2019). Survey respondents also overreport voting - Ansolabehere & Hersh (2012) found that politically engaged nonvoters often claim they voted, which is why the target in this project is validated turnout from official records. 

Conversely, a decision tree learns if/then rules from the data (Geron 2022, Ch. 6). At each step the model picks the variable and cut point that best separates voters from non-voters, then repeats the process within each new group. Importantly, trees are easy to read, but they also overfit easily. Left unchecked, they memorize the training data with tiny leaves that fail on new data. The two main controls, at least for the purposes of this project, are the maximum depth and the minimum number of people per leaf. 

In sum, instead of private individual scores, my project uses public, validated data and a small tree to produce readable profiles, and then checks whether those profiles still describe the middle in later elections. 

## Data

All data come from the Cumulative CES Common Content (https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/II2DB6), which combines the yearly Cooperative Election Study surveys. The CES is a large online survey fielded by YouGov that matches respondents to state voter files. It is available for public use on Harvard Database. 

All cleaning was done in Stata (data/clean_data.do). I kept the even-year elections from 2010 (the first year with both voting measures) to 2024 and dropped respondents with no validated turnout record, which left 471,735 observations. I dropped Louisiana (5,472) since its primary is held on Election Day, and non-citizens (7,119). Therefore, the final data have 459,144 respondents, between 53,154 and 62,548 per year. 

Notably, the target, "voted", is 1 if official records show a November vote and 0 if they show none or that the person was not found in a voter file. About 59% voted in both the training and test years. I then built two voting history variables in Stata from information a campaign would have before Election Day - a validated primary vote that year and a reported vote in the previous presidential election. Table 1 lists all ten features. 

Table 1: Variables w/ full data

| Features | Coding Scheme | Type | Missing |
|---|---|---|---|
| voted_primary | validated primary vote that year (0/1) | numeric | 0% |
| voted_prior_pres | reported vote in last presidential election (0/1) | numeric | 0% |
| age | years | numeric | 0% |
| educ | 1 (no high school) to 6 (post grad) | numeric | 0% |
| income | 12 brackets | numeric | 10.3% |
| news_interest | 1 (hardly) to 4 (most of the time) | numeric | 2.8% |
| race_group| 8 groups | categorical | 0 |
| housing | own, rent, other | categorical | .4% | 
| party | democratic, republican, independent, other, not sure | categorical | .03% | 
| state | 49 states + DC | categorical | 0 | 

Importantly, voting history variables matter from the start: in the training years, people with neither kind of history (19.7%) voted at 20.5%, people with one (50.5%) voted at 51.3%, and people with both (29.8%) voted at 97.8%. Also, income is missing for 10.3% of respondents because I set "prefer not to say" and skipped answers to missing in Stata, plus news interest is missing for 2.8% (don't know). Housing and party are each missing for under 0.5%. I purposefully did not drop anyone for missing values - the gaps are filled inside the Python pipeline using training data only. 

To meet project requirements, the repository includes a shortened sample instead of a large (459k obs.) file (data/sample/ces_clean_sample.csv). 2k random respondents per year (16k rows), which lets anyone reproduce the code. All results in this report come from the full data unless labeled sample. 

Full disclosure: the data have important limitations. I did not use the CES survey weights, so results describe respondents but not the precise electoral composition. People not found in a voter file count as non-voters, so some of them may be matching failures. Prior presidential vote is self-reported and likely overstated (Ansolabehere & Hersh 2012). Turnout also swings by election type (45.9% in the 2014 midterm vs. 67.6% in 2012 presidential). 

## Methodology

All modeling uses Python and scikit-learns, following Geron (2022). The main executable code is in main.py and src/evaluate.py, with all settings in config.py (see README.md for instructions and background). 

The baseline is a dummy classifier that always predicts voted (Geron 2022, Ch. 3). It is right 59% of the time while knowing nothing about anyone, so any useful model has to beat it. The comparison model is a decision tree, because its rules read directly as voter profiles. For preprocessing purposes, missing numbers are filled with the training median and missing categories with the most common category, and each category then becomes its own 0/1 column through one-hot encoding (Geron 2022, Ch. 2).

The data are split by year and not at random - the model learns from 2010-2020 (~342k respondents) and is tested on 2022 and 2024 (~117k respondents), which mirrors how campaigns would apply past profiles to the next election. To compare models without touching the test years, I used stratified 5-fold cross-validation on the training, where each model trains on 4/5th of the data and is scored on the last 1/5th, five times over. Models were chosen by CV accuracy only; test scores were never used to choose.

In this context, leakage means test information slipping into training, and I used 3 safeguards against leakage. Primarily, filling and encoding happen inside a scikit-learns pipeline, so they only learn from training data. Second, the year split keeps 2022 and 2024 unseen until final scoring. Third, every run prints the training and test row counts. As a result, this caught an error where a wrong setting put 2020 in both sets (sample printed 12k and 6k rows instead of 12k and 4k), which I fixed before using any results. 

All the metrics range from 0 to 1, and higher is better in this context (Geron 2022, Ch. 3). Accuracy is the share classified correctly, precision is the share of predicted voters who actually voted, recall is the share of actual voters the model found, and F1 balances the two metrics. I also report the confusion matrix and number of leaves (see below)

Lastly, I fit the models in the order I tried them (table 2), ending with a grid search (Geron 2022, Ch. 2) over depth 3-6 and minimum leaf size 500, 1k, or 2k that keeps the best CV accuracy. The grid stops at depth 6 so the profiles stay readable, as I had planned for my proposal. All random steps use seed 42, and on the sample the leaf sizes are scaled down. Finally, for each leaf of the tuned tree, I record its rule and its turnout in training, 2022 and 2024. A leaf is in the mobilizable middle if its training turnout is between 0.3 and 0.7.

## Results

All the results below come from the full data. 5-fold cross-validation on 2010-2020; train on 2010-2020; test on 2022 and 2024

Table 2: baseline vs. full data (higher is better for every score; fewer means easier to read)
| model | role | CV acc. | train acc. | test acc. | test precision | test recall | test f1 | leaves | 
|---|---|---|---|---|---|---|---|---|
| dummy | baseline | .591 | .591 | .592 | .592 | 1.000 | .743 | 1
| tree_one | no limits | .702 | .982 | .715 | .754 | .770 | .762 | 96,881 | 
| tree_depth3 | experiment | .745 | .745 | .769 | .767 | .877 | .818 | 8 | 
| tree_depth10 | experiment | .752 | .757 | .790 | .807 | .846 | .826 | 678 |
| tree_depth20 | experiment | .737 | .808 | .766 | .786 | .831 | .808 | 17,694 | 
| tree_leaf1000 | experiment | .753 | .754 | .789 | .806 | .848 | .826 | 253 |
| tuned_tree | final (depth 6, min leaf 500) | .749 | .749 | .791 | .823 | .823 | .823 | 53 | 

![Bar chart of CV, training, and test accuracy for each model](results/full/accuracy_by_model.png)

Figure 1: Accuracy of each model in CV, training, and test

As expected, every tree beats the baseline. The tuned tree reaches .791 accuracy vs. .592 for the baseline, which means that it classifies about 20 more people out of every 100 corectly. The baseline's recall (1.000) and adequate F1 (.743) only come from predicting that everyone votes, so it is useless for targeting purposes.

As previously stated, the objective of this project is to help nonpartisan groups find cheap and effective GOTV strategies - the experiments here show what does and does not work. My first tree with no limits (tree_one) was unsuccessful - it scores .982 in training but only .702 in CV, with 96,881 leaves, meaning it overfit and memorized individuals rather than learned patterns. Limiting the tree to 20 levels reduced the problem but did not solve it (.808 in training and .737 in CV). Small trees, however, work well: with only 8 leaves, tree_depth3 reached .745 in CV, because most of the information is in voting history (the tuned tree splits first on primary vote, then on prior presidential vote). Accuracy plateaus around .75 - tree_depth10 (.752) and tree_leaf1000 (.753) edged out the tuned tree in CV but needed 678 and 253 leaves. In the grid search, CV only rose from .745 at depth 3 to .749 at depth 6, and leaf size barely mattered (grid_search.csv), so the limit comes from the variables rather than the model. Lastly, the grid picked depth 6 with at least 500 people per leaf, which is within .004 of the best CV score, shows no overfitting (train equals CV), and has only 53 leaves, so I kept it. 

![Confusion matrix of the tuned tree on the 2022 and 2024 test data](results/full/confusion_tuned_tree.png)

Figure 2: Confusion matrix of the tuned tree, test years


## Discussion

## Conclusion

## References

## Contributions and AI Assistance