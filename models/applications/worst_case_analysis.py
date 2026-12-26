"""Worst-case risk of a portfolio under an uncertain covariance matrix (worst_case_analysis.ipynb).

The second problem is a semidefinite program. The matrix is written as Sigma = L L' with a full lower triangular
L, which turns it into a nonconvex NLP. It is solved locally; the optimum agrees with the SDP value.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "worst_case_analysis.npz")


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(5), description="assets")
    j = gp.Alias(m, "j", i)
    k = gp.Alias(m, "k", i)
    mu = gp.Parameter(m, "mu", domain=i, records=DATA["mu"].ravel())
    nominal = gp.Parameter(m, "nominal", domain=[i, j], records=DATA["Sigma_nom"])

    # minimum risk portfolio for the nominal covariance
    long = gp.Variable(m, "long", type="positive", domain=i)
    short = gp.Variable(m, "short", type="positive", domain=i)
    w = gp.Variable(m, "w", domain=i)
    split = gp.Equation(m, "split", domain=i)
    split[i] = w[i] == long[i] - short[i]
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(i, w[i]) == 1
    target = gp.Equation(m, "target")
    target[...] = gp.Sum(i, mu[i] * w[i]) >= 0.1
    leverage = gp.Equation(m, "leverage")
    leverage[...] = gp.Sum(i, long[i] + short[i]) <= 2
    portfolio = gp.Model(
        m,
        "portfolio",
        equations=[split, budget, target, leverage],
        problem="QCP",
        sense="min",
        objective=gp.Sum([i, j], w[i] * nominal[i, j] * w[j]),
    )
    portfolio.solve(solver="CONOPT")
    assert portfolio.status == gp.ModelStatus.OptimalLocal  # convex QP
    nominal_risk = portfolio.objective_value

    # worst covariance for these weights
    weights = gp.Parameter(m, "weights", domain=i)
    weights[i] = w.l[i]
    L = gp.Variable(m, "L", domain=[i, k], description="Cholesky factor of the covariance")
    L.fx[i, k].where[gp.Ord(k) > gp.Ord(i)] = 0
    start = np.linalg.cholesky(DATA["Sigma_nom"] + 1e-6 * np.eye(5))
    factor = gp.Parameter(m, "factor", domain=[i, k], records=start)
    L.l[i, k] = factor[i, k]
    delta = gp.Variable(m, "delta", domain=[i, j], description="deviation from the nominal covariance")
    delta.lo[i, j] = -0.2
    delta.up[i, j] = 0.2
    delta.fx[i, i] = 0
    psd = gp.Equation(m, "psd", domain=[i, j])
    psd[i, j].where[gp.Ord(i) >= gp.Ord(j)] = nominal[i, j] + delta[i, j] == gp.Sum(k, L[i, k] * L[j, k])
    symmetric = gp.Equation(m, "symmetric", domain=[i, j])
    symmetric[i, j].where[gp.Ord(i) > gp.Ord(j)] = delta[i, j] == delta[j, i]
    worst = gp.Model(
        m,
        "worst",
        equations=[psd, symmetric],
        problem="NLP",
        sense="max",
        objective=gp.Sum([i, j], weights[i] * (nominal[i, j] + delta[i, j]) * weights[j]),
    )
    worst.solve(solver="CONOPT")
    assert worst.status == gp.ModelStatus.OptimalLocal
    return {
        "nominal_risk": nominal_risk,
        "worst_case_risk": worst.objective_value,
        "w": w.toDense().tolist(),
        "delta": delta.toDense().tolist(),
    }


if __name__ == "__main__":
    print(solve())
