"""Box-constrained least squares with L1 regularization along a grid of weights (trade_off_curves.ipynb).

Every ninth of the 100 upstream weights is solved. The upstream notebook solves the same problems a second time in
parallel processes, which adds no model.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "trade_off_curves.npz")
GAMMAS = np.logspace(-4, 2, 100)[::9]


def solve():
    A = DATA["A"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(A.shape[0]))
    j = gp.Set(m, "j", records=range(A.shape[1]))
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    b = gp.Parameter(m, "b", domain=i, records=DATA["b"])
    gamma = gp.Parameter(m, "gamma")

    plus = gp.Variable(m, "plus", type="positive", domain=j)
    minus = gp.Variable(m, "minus", type="positive", domain=j)
    plus.up[j] = 1
    minus.up[j] = 1
    r = gp.Variable(m, "r", domain=i)
    residual = gp.Equation(m, "residual", domain=i)
    residual[i] = r[i] == gp.Sum(j, a[i, j] * (plus[j] - minus[j])) - b[i]

    model = gp.Model(
        m,
        "tradeoff",
        equations=[residual],
        problem="QCP",
        sense="min",
        objective=gp.Sum(i, gp.math.sqr(r[i])) + gamma * gp.Sum(j, plus[j] + minus[j]),
    )

    def at(value):
        gamma[...] = value
        model.solve(solver="CONOPT")
        assert model.status == gp.ModelStatus.OptimalLocal  # convex QP
        return model.objective_value, (plus.toDense() - minus.toDense()).tolist()

    objective, _ = at(1)
    path = [at(value) for value in GAMMAS]
    return {"objective": objective, "objectives": [p[0] for p in path], "x": [p[1] for p in path]}


if __name__ == "__main__":
    print(solve())
