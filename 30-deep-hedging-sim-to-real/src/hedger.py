"""Differentiable hedging simulator and every hedging policy in the study.

One loop serves all policies. At the close of each trading day i = 0..T-1 the policy sees the state
(price, time left, the quote, today's EWMA volatility, the position it holds, the cost level) and
returns the position to hold until the next close. Costs are charged on every change in position,
plus the unwind at expiry. The loop is written in torch, so a neural policy can be trained by
back-propagating the risk of the final P&L through all 21 decisions (Buehler, Gonon, Teichmann and
Wood 2019, "Deep hedging").

The engine is checked against project 16's numpy engine in tests/test_hedger.py.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from common import DT, KAPPA_SCALE, T_DAYS, TAU0, bs_call, bs_delta, bs_gamma, bs_vega

N_FEAT = 8
FEATURES = ["moneyness", "time_left", "quote_vol", "vol_state", "deviation", "bs_delta", "cost", "gamma_move"]


def features(S_i, K, tau, sq, E_i, pos, kappa_bps):
    """Inputs of the learned policies at one decision time. Everything is known at today's close."""
    delta = bs_delta(S_i, K, tau, sq)
    gamma = bs_gamma(S_i, K, tau, sq)
    f = torch.stack([
        torch.log(S_i / K) / (sq * torch.sqrt(tau)),     # standardised moneyness
        tau / TAU0,                                      # share of the life left
        sq,                                              # the volatility the option was sold at
        torch.log(E_i / sq),                             # today's EWMA vol relative to the quote
        pos - delta,                                     # how far the current hedge is from BS delta
        delta,
        torch.log1p(kappa_bps) / KAPPA_SCALE,            # cost level, 0 .. 1
        gamma * S_i * sq * np.sqrt(DT),                  # expected one-day move of the delta
    ], dim=1)
    return f, delta, gamma


def simulate(S, E, kappa_bps, policy, record: bool = False):
    """Hedge a short ATM call along each row of S.

    S, E : (n, T+1) tensors (price normalised to 100 at sale; EWMA vol path). kappa_bps: (n,) tensor.
    policy : callable(state dict) -> new position (n,).
    Returns dict with pnl, cost, turnover (all per path, P&L and cost in vol points) and, if
    `record`, the (n, T) positions, BS deltas and features.
    """
    n, T1 = S.shape
    T = T1 - 1
    K = torch.full((n,), 100.0, dtype=S.dtype)
    sq = E[:, 0]
    tau0 = torch.full((n,), T * DT, dtype=S.dtype)
    premium = bs_call(S[:, 0], K, tau0, sq)
    unit = bs_vega(S[:, 0], K, tau0, sq) / 100.0
    k = kappa_bps * 1e-4
    pos = torch.zeros(n, dtype=S.dtype)
    gains = torch.zeros(n, dtype=S.dtype)
    cost = torch.zeros(n, dtype=S.dtype)
    turn = torch.zeros(n, dtype=S.dtype)
    rec = {"pos": [], "delta": [], "feat": []} if record else None
    for i in range(T):
        tau = torch.full((n,), (T - i) * DT, dtype=S.dtype)
        f, delta, gamma = features(S[:, i], K, tau, sq, E[:, i], pos, kappa_bps)
        st = dict(i=i, T=T, S=S[:, i], K=K, tau=tau, sq=sq, E=E[:, i], pos=pos, delta=delta,
                  gamma=gamma, kappa=kappa_bps, feat=f)
        new = policy(st)
        d = new - pos
        turn = turn + d.abs()
        cost = cost + k * d.abs() * S[:, i]
        pos = new
        gains = gains + pos * (S[:, i + 1] - S[:, i])
        if record:
            rec["pos"].append(pos.detach())
            rec["delta"].append(delta.detach())
            rec["feat"].append(f.detach())
    cost = cost + k * pos.abs() * S[:, T]
    turn = turn + pos.abs()
    payoff = torch.clamp(S[:, T] - K, min=0.0)
    out = dict(pnl=(premium - payoff + gains - cost) / unit, cost=cost / unit, turnover=turn,
               hedge=(gains) / unit, option=(premium - payoff) / unit)
    if record:
        out.update({k_: torch.stack(v, 1) for k_, v in rec.items()})
    return out


# ----------------------------------------------------------------------------------------------
# classical policies
# ----------------------------------------------------------------------------------------------
class BSDelta:
    """Black-Scholes delta, reset every day. vol='quote' (sold-at vol, fixed) or 'ewma' (floating)."""

    def __init__(self, vol: str = "quote"):
        self.vol = vol

    def __call__(self, st):
        if self.vol == "quote":
            return st["delta"]
        return bs_delta(st["S"], st["K"], st["tau"], st["E"])


class Calendar:
    """Black-Scholes delta (at the quote), reset every h days."""

    def __init__(self, h: int):
        self.h = int(h)

    def __call__(self, st):
        return st["delta"] if st["i"] % self.h == 0 else st["pos"]


class Band:
    """Reset to the BS delta whenever it has drifted more than `b` from the position (project 16)."""

    def __init__(self, b: float):
        self.b = float(b)

    def __call__(self, st):
        if st["i"] == 0:
            return st["delta"]
        move = (st["pos"] - st["delta"]).abs() > self.b
        return torch.where(move, st["delta"], st["pos"])


class WhalleyWilmott:
    """Whalley-Wilmott (1997) asymptotically optimal no-trade band, trading to the nearest edge.

    Half-width H = (3/2 * kappa * S * Gamma^2 / gamma_ra)^(1/3). gamma_ra (risk aversion) is tuned.
    With zero cost the band collapses to the BS delta.
    """

    def __init__(self, gamma_ra: float):
        self.g = float(gamma_ra)

    def __call__(self, st):
        k = st["kappa"] * 1e-4
        H = (1.5 * k * st["S"] * st["gamma"] ** 2 / self.g) ** (1.0 / 3.0)
        return torch.clamp(st["pos"], st["delta"] - H, st["delta"] + H)


class Leland:
    """Leland (1985): BS delta at the cost-adjusted volatility, reset daily.

    sigma_L^2 = sigma^2 (1 + sqrt(2/pi) * k_rt / (sigma sqrt(dt))) with k_rt = 2 kappa the round-trip cost.
    A short-option hedger uses the larger volatility.
    """

    def __call__(self, st):
        k_rt = 2 * st["kappa"] * 1e-4
        sig = st["sq"] * torch.sqrt(1 + np.sqrt(2 / np.pi) * k_rt / (st["sq"] * np.sqrt(DT)))
        return bs_delta(st["S"], st["K"], st["tau"], sig)


# ----------------------------------------------------------------------------------------------
# learned policies
# ----------------------------------------------------------------------------------------------
class LearnedPolicy(nn.Module):
    """Position = BS delta + g(features). g is linear (hidden=0) or an MLP. Output layer starts at zero,
    so every learned policy starts training as the daily BS delta.

    `drop` lists feature names hidden from the policy (ablations): their column is set to zero.
    """

    def __init__(self, hidden: int = 64, depth: int = 2, drop: tuple[str, ...] = ()):
        super().__init__()
        self.mask = torch.tensor([0.0 if f in drop else 1.0 for f in FEATURES])
        self.drop = tuple(drop)
        if hidden == 0:
            self.net = nn.Linear(N_FEAT, 1)
        else:
            layers, w = [], N_FEAT
            for _ in range(depth):
                layers += [nn.Linear(w, hidden), nn.SiLU()]
                w = hidden
            layers.append(nn.Linear(w, 1))
            self.net = nn.Sequential(*layers)
        last = self.net if hidden == 0 else self.net[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, st):
        f = st["feat"] * self.mask.to(st["feat"].dtype)
        return st["delta"] + self.net(f.to(next(self.parameters()).dtype)).squeeze(1).to(st["delta"].dtype)

    __call__ = nn.Module.__call__


class Ensemble:
    """Average position of several trained policies (the seeds of one configuration)."""

    def __init__(self, members):
        self.m = list(members)

    def __call__(self, st):
        return torch.stack([p(st) for p in self.m]).mean(0)
