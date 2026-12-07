# Using Decision Trees to Find Voters for a Nonpartisan GOTV Campaign

Ian Roma - EAS 510 - Project 2

A decision tree trained on the Cumulative CES (2010–2020, tested on 2022 + 2024) predicts validated turnout. Leaves with turnout between 0.3 and 0.7 are voter profiles for a nonpartisan get-out-the-vote campaign

## Results

Tuned tree (depth 6, min leaf 500): CV accuracy 0.749, test accuracy 0.791 (dummy baseline 0.592), 53 leaves. 12 of the 53 profiles have training turnout between 0.3 and 0.7

## Setup and run

Tested on Python 3.14.2 

```bash
git clone https://github.com/ian-roma/eas510-project2-ianroma.git
cd eas510-project2-ianroma
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

## Expected output 

Writes to `results/sample/`; Prints `12000 4000`, tuned tree test accuracy 0.778, and `7 of 22 voter profiles have training turnout between .3 and .7`

## Full data

Download `cumulative_2006-2025.dta` from https://doi.org/10.7910/DVN/II2DB6, clean it in Stata, then run `python main.py --full` 

## Runtime / memory

- `python main.py` (sampele, 16k rows): 14 seconds; 230 MB memory
- `python main.py --full` (459, 144 rows): 6 mins 50 secs; 479 MB memory

## Data

Cumulative CES Common Content, Harvard Dataverse . Cleaned in Stata: even years 2010–2024, validated turnout only, Louisiana dropped, citizens only (459,144 rows); The included sample is 2,000 random respondents per year; Stata requires a subscription, but this is the data analysis software I'm trained in so that's what I had to use; Stata do.file included