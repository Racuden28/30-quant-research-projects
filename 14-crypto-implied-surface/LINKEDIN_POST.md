# LinkedIn post draft (do not publish before Carlos reviews it)

**Image:** `figures/fig1_skew_sign_and_stickiness.png`
**Link:** goes in the first comment, not in the post (text at the end of this file).

---

The equity skew has pointed the same way every day since 1987, so "the skew tells you how vol moves with spot" can never be proven wrong there.

The Bitcoin and Ether skew can be proven wrong, because it flips sign several times a year.

So I rebuilt a daily implied-volatility surface for both coins from 6.4 million Deribit option trades (2019–2023, plus Nov 2024–Nov 2026). Each expiry got a robust SVI fit, with the forward taken from coin-margined put–call parity. The result tracks Deribit's own DVOL index with a 0.997 correlation.

What I found:

1️⃣ When spot moves, ATM vol moves by about 1.6× the skew (BTC 1.66 ± 0.17, ETH 1.55 ± 0.15), whether the skew favours puts or calls. That is between "sticky strike" (1×) and the textbook local-vol rule (2×). But on data the design never saw, the ratio drops to about 1.2.

2️⃣ Using that ratio to roll today's smile into tomorrow cuts the forecast error by 8% versus sticky strike (Holm p = 0.008), and by 14% on big-move days. In 2024–26, though, plain sticky moneyness wins.

3️⃣ What the skew does NOT do: forecast next month's realised spot–vol beta. A simple trailing beta is just as good. Six Diebold–Mariano tests, all with Holm-adjusted p ≥ 0.82.

4️⃣ Strike by strike, a delta-hedged option seller roughly broke even, with one exception: Bitcoin's upside calls, which paid the seller +7.9% of vega (95% CI +2.0 to +13.4).

There is an honest caveat. Deribit's free history now starts in Nov 2024, so there is a 20-month gap around the ETF launch. The paper says exactly what that gap does and does not let you conclude.

Full paper, code and one-command reproduction are in the first comment 👇

#QuantitativeFinance #Options #Volatility #Bitcoin #Crypto #Derivatives #Research

---

**First comment:**
Paper and code: https://github.com/Racuden28/30-quant-research-projects/tree/main/14-crypto-implied-surface
Article version: https://racuden28.github.io/30-quant-research-projects/14-crypto-implied-surface/
