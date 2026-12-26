"""Risk parity portfolio from a convex problem with a log barrier (13.20.ipynb).

The minimizer of x'Sigma x / 2 - sum rho log x has risk contributions proportional to rho; scaling it to sum to one
gives the weights.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "ex_13_20.npz")


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(4), description="assets")
    j = gp.Alias(m, "j", i)
    sigma = gp.Parameter(m, "sigma", domain=[i, j], records=DATA["Sigma"])
    rho = gp.Parameter(m, "rho", domain=i, records=DATA["rho"], description="desired risk contribution")
    x = gp.Variable(m, "x", type="positive", domain=i)
    x.lo[i] = 1e-6
    x.l[i] = 1
    variance = gp.Sum([i, j], x[i] * sigma[i, j] * x[j])
    model = gp.Model(
        m, "parity", problem="NLP", sense="min", objective=variance / 2 - gp.Sum(i, rho[i] * gp.math.log(x[i]))
    )
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # convex
    values = x.toDense()
    marginal = values * (DATA["Sigma"] @ values)
    return {
        "objective": model.objective_value,
        "weights": (values / values.sum()).tolist(),
        "contributions": (marginal / marginal.sum()).tolist(),
    }


if __name__ == "__main__":
    print(solve())
