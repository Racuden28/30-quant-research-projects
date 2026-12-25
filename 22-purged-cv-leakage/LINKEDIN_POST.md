# LinkedIn post: project 22 (draft, not published)

Image: figures/fig1_leakage_ladder.png

---

Everyone in financial machine learning learns the same rule: plain k-fold cross-validation leaks, so you must purge overlapping labels and add an embargo.

I wanted to know how much of the leak each fix actually removes. So I took 27 currencies against the dollar (daily, 2004 to November 2026), three models (ridge, random forest, nearest neighbours), return and volatility targets from 1 to 63 days, and seven ways of splitting the data. Then I checked every cross-validation score against six untouched 3-year holdouts, including 2008–2010 and 2020–2022.

What I found:

🔀 The damage comes from shuffling, not from the fold edges. Shuffled 5-fold CV gives a random forest a 21-day IC of 0.36. Contiguous folds give 0.03 without any purging. The holdout delivers 0.02. Purging then changes the score by 0.0006 on average.

🌍 One-day labels leak too, in a panel. EUR and DKK move together on the same day, so a model that sees one can "predict" the other. That is 85% of the optimism at the 1-day horizon, and per-asset purging does not catch it.

📐 Even ridge regression leaks, and a one-line formula predicts it: in-sample inflation ≈ features × horizon / (dates × effective number of independent currencies). Here that effective number is only 6, not 27.

🎲 In a null world where the days are in random order and nothing is predictable, shuffled CV still finds an IC of 0.33. Every contiguous scheme finds about zero.

📉 What leakage costs: shuffled CV picked the most flexible model 100% of the time for volatility and lost 8× more holdout accuracy than walk-forward. Traded after costs, its random-forest backtest shows a Sharpe ratio of 3.7. The holdout shows 0.1.

🌊 The biggest error is not leakage at all. Even the honest schemes missed their holdouts by up to ±0.08 IC, in both directions. That is the future being different from the past, and no splitting rule can see it.

Takeaway: split by date into contiguous blocks, always. Purge when labels are long relative to a fold. And budget for the out-of-time error, which is larger than everything else.

Full paper, code and data (one command reproduces every number) in the first comment.

Project 22 of 30 in my self-directed quant research series.

#QuantitativeFinance #MachineLearning #CrossValidation #Backtesting #FX #Python

---

**First comment:**
Paper and code: https://github.com/Racuden28/30-quant-research-projects/tree/main/22-purged-cv-leakage
Article version: https://racuden28.github.io/30-quant-research-projects/22-purged-cv-leakage/
