"""Portfolio optimization with a factor risk model and with the equivalent dense one (portfolio_optimization.ipynb)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "portfolio_factor_model.npz")
GAMMA = 0.1
LEVERAGE = 2


def solve():
    F, D = DATA["F"], DATA["D"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(F.shape[0]), description="assets")
    j = gp.Alias(m, "j", i)
    k = gp.Set(m, "k", records=range(F.shape[1]), description="factors")
    l = gp.Alias(m, "l", k)  # noqa: E741
    mu = gp.Parameter(m, "mu", domain=i, records=DATA["mu"].ravel())
    loading = gp.Parameter(m, "loading", domain=[i, k], records=F)
    factor_cov = gp.Parameter(m, "factor_cov", domain=[k, l], records=DATA["Sigma_tilde"])
    own = gp.Parameter(m, "own", domain=i, records=D, description="idiosyncratic variance")
    cov = gp.Parameter(m, "cov", domain=[i, j])
    cov[i, j] = gp.Sum([k, l], loading[i, k] * factor_cov[k, l] * loading[j, l])
    cov[i, i] = cov[i, i] + own[i]

    long = gp.Variable(m, "long", type="positive", domain=i)
    short = gp.Variable(m, "short", type="positive", domain=i)
    w = gp.Variable(m, "w", domain=i, description="portfolio weights")
    f = gp.Variable(m, "f", domain=k, description="factor exposure")

    split = gp.Equation(m, "split", domain=i)
    split[i] = w[i] == long[i] - short[i]
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(i, w[i]) == 1
    leverage = gp.Equation(m, "leverage")
    leverage[...] = gp.Sum(i, long[i] + short[i]) <= LEVERAGE
    exposure = gp.Equation(m, "exposure", domain=k)
    exposure[k] = f[k] == gp.Sum(i, loading[i, k] * w[i])

    expected = gp.Sum(i, mu[i] * w[i])
    factor_risk = gp.Sum([k, l], f[k] * factor_cov[k, l] * f[l]) + gp.Sum(i, own[i] * gp.math.sqr(w[i]))
    dense_risk = gp.Sum([i, j], w[i] * cov[i, j] * w[j])
    factor = gp.Model(
        m,
        "factor",
        equations=[split, budget, leverage, exposure],
        problem="QCP",
        sense="max",
        objective=expected - GAMMA * factor_risk,
    )
    dense = gp.Model(
        m,
        "dense",
        equations=[split, budget, leverage],
        problem="QCP",
        sense="max",
        objective=expected - GAMMA * dense_risk,
    )
    for model in (factor, dense):
        model.solve()
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)  # convex
    return {"objective": factor.objective_value, "objective_dense": dense.objective_value}


if __name__ == "__main__":
    print(solve())
