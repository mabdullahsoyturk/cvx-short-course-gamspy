"""Least squares with bounds on the variables (python_intro/notebooks/cvxprob.ipynb)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "cvxprob.npz")


def solve():
    A = DATA["A"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(A.shape[0]))
    j = gp.Set(m, "j", records=range(A.shape[1]))
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    b = gp.Parameter(m, "b", domain=i, records=DATA["b"])
    x = gp.Variable(m, "x", type="positive", domain=j)
    x.up[j] = 1
    r = gp.Variable(m, "r", domain=i)
    residual = gp.Equation(m, "residual", domain=i)
    residual[i] = r[i] == gp.Sum(j, a[i, j] * x[j]) - b[i]
    model = gp.Model(
        m, "bounded", equations=[residual], problem="QCP", sense="min", objective=gp.Sum(i, gp.math.sqr(r[i]))
    )
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # convex QP
    return {
        "objective": model.objective_value,
        "x": x.toDense().tolist(),
        "lower_bound_duals": np.maximum(x.toDense("marginal"), 0).tolist(),
    }


if __name__ == "__main__":
    print(solve())
