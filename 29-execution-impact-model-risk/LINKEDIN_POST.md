# LinkedIn post (draft, not published; Carlos reviews it first)

**Image:** figures/fig1_star_forecast_vs_trade.png

---

How do you choose a price-impact model before you split a large order? Most people pick the one that fits the data best. I tested whether that is safe.

Project 29 of my 30 quant research projects. Data: 1-minute Binance order flow for six coins, from BTC down to thin books like LINK, 2018 to October 2026, plus six crash windows. Seven impact models, from Kyle to a concave power-law propagator. Each model is fitted on one year and tested on the next. Then I use each one to schedule a 15-, 60- or 240-minute order, and cost every schedule under every other model.

What I found (44 coin-years, out of sample):

1️⃣ Concave impact is the best forecaster at one minute: +6.6 points of R² over a linear power law, better in 44 of 44 coin-years. By 60 minutes the edge is gone (−1.2 points), and what matters is that impact decays.

2️⃣ It is also the worst model to trade with. Its fitted kernels break Gatheral's no-arbitrage condition (δ + β ≥ 1) in 82% of fits. Its "optimal" schedule is close to one block trade, and that costs 39–46% more impact if impact is in fact linear and decaying.

3️⃣ Among the linear models the choice hardly matters. TWAP is within 2% of optimal, and getting the model exactly right saves about 0.15 bps on a 12.8 bps order. In the COVID, May 2021 and October 2025 crashes, impact per unit of volatility roughly tripled. The concave model read October 2025 as liquidity improving eightfold.

The rule I take away: use curvature to forecast, use a linear decaying kernel to trade, and check every fitted cost model against no-arbitrage before you trust what it tells you to do.

Caveat up front: the kernels come from all takers' flow, not from my own orders, and the paper says where that matters.

Paper, code and data (one command reproduces everything) in the first comment.

#QuantitativeFinance #MarketMicrostructure #OptimalExecution #AlgorithmicTrading #Crypto

---

**First comment:**
Paper and code: https://github.com/Racuden28/30-quant-research-projects/tree/main/29-execution-impact-model-risk
Article version: https://racuden28.github.io/30-quant-research-projects/29-execution-impact-model-risk/
