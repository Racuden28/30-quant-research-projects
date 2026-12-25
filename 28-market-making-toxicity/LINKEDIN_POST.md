# LinkedIn post (draft, not published; Carlos reviews it first)

**Image:** figures/fig1_star_toxicity_gradient.png

---

Every market-making textbook starts from Avellaneda-Stoikov: quote at a distance from the price, get filled at a rate that falls with that distance, manage inventory. One assumption is buried in it: whoever fills you knows nothing.

Project 28 of my 30 quant research projects tests that on the Binance trade tape, second by second: five pairs from BTC/USDT down to LTC/BTC, 2019 to November 2026, plus 12 crash days, with a pre-registered design and a conservative fill rule (someone has to trade *through* your price).

The control is a "null world": the same days with the sign of every second's move flipped at random. Same volatility, same crashes, nothing predictable.

What I found:

1️⃣ The deeper you quote, the more each fill costs you, steeply. But most of that "toxicity gradient" is mechanics: with a martingale price, a passive fill is a fair bet at any depth (optional stopping), and the null world reproduces most of the curve.

2️⃣ What the null cannot produce, the information toll, is almost flat in depth and ranked by liquidity: 0.3 bps per fill on BTC/USDT, 3.3 bps on LTC/BTC. It decides whether the textbook quoter makes money: Avellaneda-Stoikov/GLFT, calibrated out of sample, loses before fees on four of five pairs and only breaks even on BTC/USDT.

3️⃣ A quoter that tries to predict toxicity from order flow does worse, not better. Crash days are not more toxic per unit of volatility. And nothing survives Binance's 10 bps retail maker fee.

The takeaway for anyone building a market-making bot: the edge is not in choosing your quote depth cleverly. It is in what sets the toll: latency, fees and which flow you get to meet.

Caveats up front: trades only (no order book), one-lot quotes refreshed every second, one exchange. Two analyses were added after the pre-registration and are labelled as such.

Paper, code and data (one command reproduces every table) in the first comment.

#QuantitativeFinance #MarketMaking #MarketMicrostructure #AlgorithmicTrading #Crypto

---

**First comment:**
Paper and code: https://github.com/Racuden28/30-quant-research-projects/tree/main/28-market-making-toxicity
Article version: https://racuden28.github.io/30-quant-research-projects/28-market-making-toxicity/
