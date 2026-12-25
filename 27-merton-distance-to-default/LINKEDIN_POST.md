# LinkedIn post (draft, not published; Carlos reviews it first)

**Image:** figures/fig1_star_event_time_and_horizon.png

---

Merton's distance to default is "the structural credit model": equity as a call option on the firm's assets,
with the debt as the strike. I tested how much of it is actually the balance sheet.

Project 27 of my 30 quant research projects. The universe is every stock that was ever in the S&P 500,
followed after it leaves the index, so the bankrupt "fallen giants" stay in. Balance sheets come from SEC
filings, each one used only from the day it was filed. Every Chapter 11 filing was checked by hand.

The test is a placebo: recompute distance to default after giving each firm a random other firm's debt.

What I found (2010–2025, 14 non-financial bankruptcies, out of sample):

1️⃣ The real model ranks bankruptcies within 12 months with an AUC of 0.971. With someone else's debt it still
scores 0.928, and equity volatility alone scores 0.940. About 90% of the model's skill is the stock market's.

2️⃣ The firm's own balance sheet matters more the further out you look: +2 AUC points 3 months before a
filing, +5 points two years before. The "structural" half of the model is a long-horizon signal.

3️⃣ The formula is not the best use of its own inputs. A simple logit on the same four numbers beats it out of
sample, and the textbook probability N(−DD) predicted 38 bankruptcies where 14 happened.

One case shows all three. The model did flag SVB a year before its collapse, but through its stock's
volatility, not through its balance sheet.

Caveat up front: 14 bankruptcies is a small sample, and the paper says where that bites.

Paper, code and data (all reproducible) in the first comment.

#QuantitativeFinance #CreditRisk #Merton #DefaultPrediction #Python #Research

---

**First comment:**
Paper and code: https://github.com/Racuden28/30-quant-research-projects/tree/main/27-merton-distance-to-default
Article version: https://racuden28.github.io/30-quant-research-projects/27-merton-distance-to-default/
