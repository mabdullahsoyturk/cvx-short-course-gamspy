"""Minimum-risk portfolios and trade-off curves under short-selling rules (13.3.ipynb).

The second part solves every 14th of the 128 risk aversion values of the notebook.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "ex_13_3.npz")
GAMMAS = np.logspace(-1, 5, num=128)[::14]


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(20), description="assets")
    j = gp.Alias(m, "j", i)
    mu = gp.Parameter(m, "mu", domain=i, records=DATA["mu"])
    sigma = gp.Parameter(m, "sigma", domain=[i, j], records=DATA["Sigma"])
    gamma = gp.Parameter(m, "gamma")

    w = gp.Variable(m, "w", domain=i)
    short = gp.Variable(m, "short", type="positive", domain=i, description="short position")
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(i, w[i]) == 1
    same_return = gp.Equation(m, "same_return")
    same_return[...] = gp.Sum(i, mu[i] * w[i]) == gp.Sum(i, mu[i]) / gp.Card(i)
    shorts = gp.Equation(m, "shorts", domain=i)
    shorts[i] = short[i] >= -w[i]
    short_limit = gp.Equation(m, "short_limit")
    short_limit[...] = gp.Sum(i, short[i]) <= 0.5

    risk = gp.Sum([i, j], w[i] * sigma[i, j] * w[j])
    utility = gp.Sum(i, mu[i] * w[i]) - gamma * risk
    free = gp.Model(m, "unlimited", equations=[budget, same_return], problem="QCP", sense="min", objective=risk)
    limited = gp.Model(
        m,
        "limited",
        equations=[budget, same_return, shorts, short_limit],
        problem="QCP",
        sense="min",
        objective=risk,
    )
    curve = gp.Model(m, "curve", equations=[budget], problem="QCP", sense="max", objective=utility)
    curve_limited = gp.Model(
        m, "curve_limited", equations=[budget, shorts, short_limit], problem="QCP", sense="max", objective=utility
    )

    def value(model):
        model.solve(solver="CONOPT")
        assert model.status == gp.ModelStatus.OptimalLocal  # convex
        return model.objective_value

    def trace(model):
        out = []
        for g in GAMMAS:
            gamma[...] = g
            out.append(value(model))
        return out

    uniform = np.full(20, 1 / 20)
    out = {"risk_uniform": float(uniform @ DATA["Sigma"] @ uniform), "risk_unconstrained": value(free)}
    out["risk_short_limit"] = value(limited)
    out["curve_short_limit"] = trace(curve_limited)
    w.lo[i] = 0
    out["risk_long_only"] = value(free)
    out["curve_long_only"] = trace(curve)
    return out


if __name__ == "__main__":
    print(solve())
