# Using Decision Trees to Find Voters for a Non-Partisan GOTV Campaign

Ian Roma - EAS 510 - Fall 2026

## Abstract

Get-out-the-vote (GOTV) campaigns have limited budgets, and contacting people who will vote anyway, or who almost never vote, adds little. This project asks whether a decision tree trained on past elections can identify voter profiles whose turnout propensities fall between .3 and .7 (the group most mobilizable), and whether those profiles stay in that range in later elections. I use the Cumulative CES Common Content: 459,144 US citizens with validated turnout in the even-year elections from 2010 to 2024. Models are trained on 2010-2020 and tested on 2022 and 2024, using two voting-history measures and eight demographic and political variables. A baseline that predicts that everyone votes reaches .592 test accuracy. A decision tree tuned with 5-fold cross-validation and limited to six levels reaches .791 (F1 .823) with 53 leaves. Twelve leaves fall in the middle band and hold 49% of training respondents; eleven of them describe people who voted in the last presidential election but not in a primary. Eight of the 12 stayed in the band in 2022 and 10 in 2024, although 11 of 12 turned out lower in the 2022 midterm. The main limitation in my project is that the profiles show who is in the middle, not who would respond to outreach necessarily; survey data also remain unweighted.

## Introduction

Nonpartisan civic groups attempt to raise turnout with reminders, calls, and door knocks on limited budgets. Habitual voters will vote anyway, and people who never vote are not worth the attempt, so the people worth contacting are the ones in between. To reach them, a campaign needs to know who they are in terms it can act on. In political science, turnout is widely studied but ML is another method that can be used to research it. A decision tree is a worthwhile frontier to study because it sorts people with binary yes/no questions, and each final group is a profile with its own unique turnout rate - something that OLS cannot accomplish as easily. 

The scope of this study is US citizens in the CES for the even year general elections from 2010-2024, excluding Louisiana. The goal is nonpartisan outreach, and there is no causal mechanism examined here. Put simply, my research question is: can a decision tree trained on 2010-2020 elections identify readable voter profiles with turnout propensities between .3 and .7, and do these profiles remain in that range in 2022 and 2024?

## Background

Campaigns already combine voter files with other data to give each person a turnout score, and the most valuable information comes from citizens' behavior, like their voting records (Nickerson & Rogers 2014). However, these scores rely on private data and expensive models. Additionally, a separate line of research uses field experiments to test which kinds of contact increase turnout (Green & Gerber 2019). Survey respondents also overreport voting - Ansolabehere & Hersh (2012) found that politically engaged nonvoters often claim they voted, which is why the target in this project is validated turnout from official records. 

Conversely, a decision tree learns if/then rules from the data (Geron 2022, Ch. 6). At each step the model picks the variable and cut point that best separates voters from non-voters, then repeats the process within each new group. Importantly, trees are easy to read, but they also overfit easily. Left unchecked, they memorize the training data with tiny leaves that fail on new data. The two main controls, at least for the purposes of this project, are the maximum depth and the minimum number of people per leaf. 

In sum, instead of private individual scores, my project uses public, validated data and a small tree to produce readable profiles, and then checks whether those profiles still describe the middle in later elections. 

## Data

All data come from the Cumulative CES Common Content (https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/II2DB6), which combines the yearly Cooperative Election Study surveys. The CES is a large online survey fielded by YouGov that matches respondents to state voter files. It is public on Harvard Dataverse under a CC0 1.0 public domain waiver (Kuriwaki 2026)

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

To meet project requirements, the repository includes a shortened sample instead of a large (459k obs.) file (data/sample/ces_clean_sample.csv). It contains 2k random respondents per year (16k rows), which lets anyone reproduce the code. All results in this report come from the full data unless labeled sample. 

Full disclosure: the data have important limitations. I did not use the CES survey weights, so results describe respondents but not the precise electoral composition. People not found in a voter file count as non-voters, so some of them may be matching failures. Prior presidential vote is self-reported and likely overstated (Ansolabehere & Hersh 2012). Turnout also swings by election type (45.9% in the 2014 midterm vs. 67.6% in 2012 presidential). 

## Methodology

All modeling uses Python and scikit-learn, following Geron (2022). The main executable code is in main.py and src/evaluate.py, with all settings in config.py (see README.md for instructions and background). 

The baseline is a dummy classifier that always predicts voted (Geron 2022, Ch. 3). It is right 59% of the time while knowing nothing about anyone, so any useful model has to beat it. The comparison model is a decision tree, because its rules read directly as voter profiles. For preprocessing purposes, missing numbers are filled with the training median and missing categories with the most common category, and each category then becomes its own 0/1 column through one-hot encoding (Geron 2022, Ch. 2).

The data are split by year and not at random - the model learns from 2010-2020 (~342k respondents) and is tested on 2022 and 2024 (~117k respondents), which mirrors how campaigns would apply past profiles to the next election. To compare models without touching the test years, I used stratified 5-fold cross-validation on the training, where each model trains on 4/5th of the data and is scored on the last 1/5th, five times over. Models were chosen by CV accuracy only; test scores were never used to choose.

In this context, leakage means test information slipping into training, and I used 3 safeguards against leakage. Primarily, filling and encoding happen inside a scikit-learn pipeline, so they only learn from training data. Second, the year split keeps 2022 and 2024 unseen until final scoring. Third, every run prints the training and test row counts. As a result, this caught an error where a wrong setting put 2020 in both sets (sample printed 12k and 6k rows instead of 12k and 4k), which I fixed before using any results. 

All the metrics range from 0 to 1, and higher is better in this context (Geron 2022, Ch. 3). Accuracy is the share classified correctly, precision is the share of predicted voters who actually voted, recall is the share of actual voters the model found, and F1 balances the two metrics. I also report the confusion matrix and number of leaves (see below).

Lastly, I fit the models in the order I tried them (Table 2), ending with a grid search (Geron 2022, Ch. 2) over depth 3-6 and minimum leaf size 500, 1k, or 2k that keeps the best CV accuracy. The grid stops at depth 6 so the profiles stay readable, as I had planned for my proposal. All random steps use seed 42, and on the sample the leaf sizes are scaled down. Finally, for each leaf of the tuned tree, I record its rule and its turnout in training, 2022 and 2024. A leaf is in the mobilizable middle if its training turnout is between 0.3 and 0.7.

## Results

All the results below come from the full data. 5-fold cross-validation on 2010-2020; train on 2010-2020; test on 2022 and 2024.

Table 2: baseline vs. full data (higher is better for every score; fewer means easier to read)
| Model | Role | CV acc. | Train acc. | Test acc. | Test precision | Test recall | Test F1 | Leaves | 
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

As expected, every tree beats the baseline. The tuned tree reaches .791 accuracy vs. .592 for the baseline, which means that it classifies about 20 more people out of every 100 correctly. The baseline's recall (1.000) and adequate F1 (.743) only come from predicting that everyone votes, so it is useless for targeting purposes.

As previously stated, the objective of this project is to help nonpartisan groups find who to target - the experiments here show what does and does not work. My first tree with no limits (tree_one) was unsuccessful - it scores .982 in training but only .702 in CV, with 96,881 leaves, meaning it overfit and memorized individuals rather than learned patterns. Limiting the tree to 20 levels reduced the problem but did not solve it (.808 in training and .737 in CV). Small trees, however, work well: with only 8 leaves, tree_depth3 reached .745 in CV, because most of the information is in voting history (the tuned tree splits first on primary vote, then on prior presidential vote). Accuracy plateaus around .75 - tree_depth10 (.752) and tree_leaf1000 (.753) edged out the tuned tree in CV but needed 678 and 253 leaves. In the grid search, CV only rose from .745 at depth 3 to .749 at depth 6, and leaf size barely mattered ([grid_search.csv](results/full/grid_search.csv)), so the limit comes from the variables rather than the model. Lastly, the grid picked depth 6 with at least 500 people per leaf, which is within .004 of the best CV score, shows no overfitting (train equals CV), and has only 53 leaves, so I kept it. 

![Confusion matrix of the tuned tree on the 2022 and 2024 test data](results/full/confusion_tuned_tree.png)

Figure 2: Confusion matrix of the tuned tree, test years

On roughly 117k test respondents, the tuned tree correctly identified 57,075 voters and 35,575 non-voters, with balanced errors (12,280 false positives and 12,241 false negatives). Importantly, 82% of the tree's training mistakes come from the 12 middle leaves. When half of a leaf votes, any prediction is wrong for half its members, so the people the model gets wrong are largely uncertain voters (i.e., what this project is looking for). 

Next, tallying the leaf profiles (leaf_profiles.csv), the 53 leaves form three groups. The high-turnout group (above .7) has 22 leaves with 32.5% of training respondents; 21 of these are primary voters, with turnout between .85 and .98. The low-turnout group (below .3) has 19 leaves with 18.5% of respondents, and 88% of them have no voting history. The middle group (.3 to .7) has 12 leaves with 49% of respondents, and 11 of the 12 are people who voted in the last presidential election but not in a primary. Table 3 shows the five largest middle profiles. 

Table 3: Five largest middle profiles (all 53 included in leaf_profiles.csv)

| Profile | N (train) | Turnout (2010-20) | 2022 | 2024 |
|---|---|---|---|---|
| No primary, voted last presidential, 41+, White, some college+, not NY | 56,499 | .592 | .615 | .709 | 
| No primary, voted last presidential, 22-40, non-White, some college+ | 15,180 | .336 | .246 | .341 | 
| No primary, voted last presidential, 41+, White, high school or less, lower news interest | 14,402 | .498 | .377 | .399 | 
| No primary, voted last presidential, 30 or under, White, some college+ | 14,353 | .392 | .314 | .333|
| No primary, no last presidential, White, some college+, some news interest, gave a party | 11,422 | .335 | .226 | .345 |

![The first three levels of the tuned tree](results/full/tree_top3.png)

Figure 3: Top three levels of the tuned tree

In the 2022 midterm, 8 of the 12 middle profiles stayed between .3 and .7, but 11 of 12 turned out lower than in training, and four fell below .3. In the 2024 presidential election, 10 of 12 stayed in the band; one stayed below .3, and the largest rose to .709. Put simply, the profiles are fairly stable in presidential years, but in a midterm the whole middle shifts down. All saved results are in results/full/ and results/sample/, and all settings are in config.py.

All saved results are in [results/full/](results/full/) and [results/sample/](results/sample/), and all settings are in [config.py](config.py).

## Discussion

To reiterate, my research question is: can a decision tree trained on 2010-2020 elections identify readable voter profiles with turnout propensities between .3 and .7, and do these profiles stay in that range in 2022 and 2024? The answer to this question is mostly yes. A 53-leaf tree beats the baseline by about 20 points on later elections and finds 12 middle profiles, 8 of which held in 2022 and 10 in 2024. The middle also has a rather clear identity - people who voted for president last time but skipped their primary. In political science terms, these are presidential-year voters whose participation depends on the stakes of the election. For a nonpartisan GOTV campaign, the clearest use is midterm reminders to this group. 

In terms of errors, cross-validation exposed the overfit tree, and a row count caught the data split error. Unfortunately, the model's biggest blind spot is election type - with no midterm variable, each profile averages midterm and presidential years, which is why the middle shifted down in 2022. However, at 49% of respondents, the middle (.3 to .7 voter propensity) is too large to contact in full, so campaigns would need to be even more strategic and split this group into smaller sections. That is all to say that these findings do not demonstrate that contacting these individuals will increase turnout. Further experimental design and analysis would be required to assess causal effects of voter outreach, such as that by Green & Gerber 2019. In addition, I did not weight particular demographic groups which is common in survey analyses - further model specification is required if these findings were to be used by an actual nonpartisan GOTV campaign. 

In sum, my main lessons were to compare against a baseline, choose models by cross-validation, and check row counts. If I were to expand on this project, the next steps would be to add a midterm indicator, re-run the model without certain variables like race and party, use the recommended survey weights, and test these findings on an actual field experiment that can differentiate between outreach methods. 

## Conclusion

To conclude, a small decision tree trained on validated turnout from 2010-2020 predicted 2022 and 2024 turnout far better than a baseline (.791 vs. .592 accuracy) while staying readable at 53 leaves. Its middle profiles cover about half of respondents and are mostly presidential-only voters, who largely stayed in the middle but dropped in the 2022 midterms. Put simply, these profiles show where a nonpartisan campaign's uncertain targets can be found.

## References
Ansolabehere, S., & Hersh, E. (2012). Validation: What big data reveal about survey misreporting and the real electorate. Political Analysis, 20(4), 437–459. https://doi.org/10.1093/pan/mps023

Géron, A. (2022). Hands-on machine learning with Scikit-Learn, Keras, and TensorFlow (3rd ed.). O'Reilly Media.

Green, D. P., & Gerber, A. S. (2019). Get out the vote: How to increase voter turnout (4th ed.). Brookings Institution Press.

Kuriwaki, S. (2026). Cumulative CES Common Content (Version 12) [Data set]. Harvard Dataverse. https://doi.org/10.7910/DVN/II2DB6

Nickerson, D. W., & Rogers, T. (2014). Political campaigns and big data. Journal of Economic Perspectives, 28(2), 51–74. https://doi.org/10.1257/jep.28.2.51

## Contributions and AI Assistance
AI Disclaimer: I used Claude and/or Google AI to:
    1: Guide me to sections of Geron (2022) that could be helpful in building the decision tree;
    2: Answer to any confusion I had regarding specific concepts or packages - which packages to download;
    3: Explain how decision trees are used in applied GOTV campaigns - i.e., general guidance to specific variables and observational n requirements;
    4: Explain errors so I could debug my code independently; 
    5. Generate templates and initial structures for files and code - specifically:
        - main.py: packages required and decision tree structure 
        - README.md: how to find runtime and memory in python
        - report.md (this file): how to generate tables and link files in Python; how to generally interpret figures (all writing is my own, however); and
    6. Guide me on certain Github mechanics
    
I additionally used Grammarly for grammar/typo checks

All AI recommendations and output were cross-checked with Geron (2022), Codio lectures, class notes, or internet resources