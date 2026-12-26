"""Risk-return trade-off with long-only, leverage and risk limits (portfolio_optimization.ipynb, first part).

Weights are split into long and short parts, so that the leverage limit is linear. A subset of the upstream grid of
risk aversion values is solved.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "portfolio_optimization.npz")
GAMMAS = np.logspace(-2, 3, num=100)
LEVERAGE = [1, 2, 4]


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(10), description="assets")
    j = gp.Alias(m, "j", i)
    mu = gp.Parameter(m, "mu", domain=i, records=DATA["mu"].ravel())
    sigma = gp.Parameter(m, "sigma", domain=[i, j], records=DATA["Sigma"])
    gamma = gp.Parameter(m, "gamma")
    limit = gp.Parameter(m, "limit")

    long = gp.Variable(m, "long", type="positive", domain=i)
    short = gp.Variable(m, "short", type="positive", domain=i)
    w = gp.Variable(m, "w", domain=i, description="portfolio weights")

    split = gp.Equation(m, "split", domain=i)
    split[i] = w[i] == long[i] - short[i]
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(i, w[i]) == 1
    leverage = gp.Equation(m, "leverage")
    leverage[...] = gp.Sum(i, long[i] + short[i]) <= limit
    risk = gp.Sum([i, j], w[i] * sigma[i, j] * w[j])
    bounded = gp.Equation(m, "bounded")
    bounded[...] = risk <= 2

    expected = gp.Sum(i, mu[i] * w[i])
    common = {"problem": "QCP", "sense": "max"}
    utility = gp.Model(m, "utility", equations=[split, budget], objective=expected - gamma * risk, **common)
    levered = gp.Model(m, "levered", equations=[split, budget, leverage], objective=expected - gamma * risk, **common)
    capped = gp.Model(m, "capped", equations=[split, budget, leverage, bounded], objective=expected, **common)

    def value(model):
        model.solve()
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)  # convex
        return model.objective_value

    def curve(model, values):
        out = []
        for g in values:
            gamma[...] = g
            out.append(value(model))
        return out

    short.up[i] = 0
    long_only = curve(utility, GAMMAS[::11])
    short.up[i] = gp.SpecialValues.POSINF
    curves, holdings, bounded_risk = [], [], []
    for value_ in LEVERAGE:
        limit[...] = value_
        curves.append(curve(levered, GAMMAS[::33]))
    for value_ in LEVERAGE:
        limit[...] = value_
        bounded_risk.append(value(capped))
        holdings.append(w.toDense().tolist())
    return {"long_only": long_only, "leverage": curves, "bounded_risk": bounded_risk, "holdings": holdings}


if __name__ == "__main__":
    print(solve())
