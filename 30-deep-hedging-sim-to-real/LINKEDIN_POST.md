# LinkedIn post (project 30)

**Attach:** `figures/fig1_sim_to_real.png` (main image). Optional second image: `figures/fig5_etf_transfer.png`.
Put the GitHub link in the first comment, not in the post, because LinkedIn shows posts with external links to fewer people.

---

Deep hedging is one of the most cited ideas in quant finance of the last decade: let a neural network choose the hedge, trained end-to-end on a risk measure. In the papers it beats the classical rules comfortably.

Almost always inside the simulator it was trained in.

For the last project of my 30-project quant research series I asked what survives on real prices. I sold a one-month option on every trading day of the S&P 500 from 1950 to 2026 (19,321 options), hedged it daily with costs, and trained 136 networks in a walk-forward: each one only sees data before its test decade, in a textbook world, a fitted GARCH world, or the real past.

Project 30 of 30: "Deep Hedging Outside the Simulator."

What I found:

🎯 In its own world the network always wins: 8 decades out of 8, 6–8% less tail risk than the best classical rule.

📉 On real options the edge mostly disappears. Against the best classical rule (which turned out to be Leland's 1985 formula), no network is significantly better after multiple-testing correction, at any cost.

🧮 Depth adds nothing. A linear policy trained the same way does as well, and in the GARCH world it does better.

🔍 What the network learns is a lean: it holds about 0.05 less stock than Black–Scholes delta. Five numbers reproduce its real-data result. The lean paid in 2008 and 2020 and cost in the calm 1960s–80s.

💥 Trained on the real past, it breaks out of distribution. On crude oil in March 2020 (volatility 121%, above anything in the S&P's history) it held 537 units of stock per option. Tail loss: 504 vol points vs 29 for plain delta. The simulator-trained networks stayed sane.

⚠️ And a trap for anyone benchmarking ML: classical rules tuned on the same past do worse than untuned ones, so "beats the tuned benchmark" can be a significant result that is only the benchmark's selection error.

Everything is out of sample, with block-bootstrap confidence intervals, Holm corrections, three seeds and a hedging engine that reproduces my earlier delta-hedging study to 1e-8.

Paper, code and data (one command to reproduce) in the first comment.

#QuantitativeFinance #DeepLearning #Options #Hedging #MachineLearning #RiskManagement

---

**First comment:**
Paper and code: https://github.com/Racuden28/30-quant-research-projects/tree/main/30-deep-hedging-sim-to-real
Article version: https://racuden28.github.io/30-quant-research-projects/30-deep-hedging-sim-to-real/
