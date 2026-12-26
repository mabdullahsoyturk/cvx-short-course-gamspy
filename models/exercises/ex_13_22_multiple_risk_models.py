"""Portfolio that maximizes return minus the worst of several risk models (13.22.ipynb)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "ex_13_22.npz")
GAMMA = 1.0


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(10), description="assets")
    j = gp.Alias(m, "j", i)
    k = gp.Set(m, "k", records=range(1, 7), description="risk models")
    mu = gp.Parameter(m, "mu", domain=i, records=DATA["mu"])
    sigma = gp.Parameter(m, "sigma", domain=[k, i, j], records=DATA["Sigma"])
    w = gp.Variable(m, "w", domain=i)
    worst = gp.Variable(m, "worst", description="largest variance over the risk models")
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(i, w[i]) == 1
    epigraph = gp.Equation(m, "epigraph", domain=k)
    epigraph[k] = worst >= gp.Sum([i, j], w[i] * sigma[k, i, j] * w[j])
    model = gp.Model(
        m,
        "robust",
        equations=[budget, epigraph],
        problem="QCP",
        sense="max",
        objective=gp.Sum(i, mu[i] * w[i]) - GAMMA * worst,
    )
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # convex
    weights = w.toDense()
    return {
        "objective": model.objective_value,
        "worst_case_risk": worst.toValue(),
        "risks": [float(weights @ s @ weights) for s in DATA["Sigma"]],
        "weights": weights.tolist(),
    }


if __name__ == "__main__":
    print(solve())
