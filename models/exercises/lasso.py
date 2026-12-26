"""Sparse recovery with ridge regression and with the LASSO (Lasso.ipynb).

The LASSO is solved for a weight of 1 and for four of the 30 weights of the cross-validation grid.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "lasso.npz")
GAMMAS = [1, *np.logspace(-4, 2, 30)[14::5]]


def solve():
    A = DATA["A"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(A.shape[0]), description="measurements")
    j = gp.Set(m, "j", records=range(A.shape[1]), description="coefficients")
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    y = gp.Parameter(m, "y", domain=i, records=DATA["y"])
    gamma = gp.Parameter(m, "gamma", records=1)

    plus = gp.Variable(m, "plus", type="positive", domain=j)
    minus = gp.Variable(m, "minus", type="positive", domain=j)
    x = gp.Variable(m, "x", domain=j)
    r = gp.Variable(m, "r", domain=i)
    split = gp.Equation(m, "split", domain=j)
    split[j] = x[j] == plus[j] - minus[j]
    residual = gp.Equation(m, "residual", domain=i)
    residual[i] = r[i] == gp.Sum(j, a[i, j] * x[j]) - y[i]

    fit = gp.Sum(i, gp.math.sqr(r[i]))
    ridge = gp.Model(
        m,
        "ridge",
        equations=[residual],
        problem="QCP",
        sense="min",
        objective=fit + gamma * gp.Sum(j, gp.math.sqr(x[j])),
    )
    lasso = gp.Model(
        m,
        "lasso",
        equations=[residual, split],
        problem="QCP",
        sense="min",
        objective=fit + gamma * gp.Sum(j, plus[j] + minus[j]),
    )

    def run(model):
        model.solve()
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)  # convex
        return model.objective_value, float(np.linalg.norm(x.toDense() - DATA["true_x"]))

    ridge_value, ridge_error = run(ridge)
    path = []
    for value in GAMMAS:
        gamma[...] = value
        path.append(run(lasso))
    return {
        "ridge": ridge_value,
        "ridge_error": ridge_error,
        "lasso": [p[0] for p in path],
        "lasso_error": [p[1] for p in path],
    }


if __name__ == "__main__":
    print(solve())
