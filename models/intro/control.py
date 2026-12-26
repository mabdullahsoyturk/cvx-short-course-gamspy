"""Linear-quadratic control with input limits and a terminal state (control.ipynb)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "control.npz")
T = 50


def solve():
    A, B = DATA["A"], DATA["B"]
    m = gp.Container()
    t = gp.Set(m, "t", records=range(T + 1), description="periods")
    i = gp.Set(m, "i", records=range(A.shape[0]), description="states")
    j = gp.Alias(m, "j", i)
    k = gp.Set(m, "k", records=range(B.shape[1]), description="inputs")
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    b = gp.Parameter(m, "b", domain=[i, k], records=B)
    start = gp.Parameter(m, "start", domain=i, records=DATA["x_0"])

    x = gp.Variable(m, "x", domain=[t, i], description="state")
    u = gp.Variable(m, "u", domain=[t, k], description="input")
    u.lo[t, k] = -1
    u.up[t, k] = 1
    x.fx[t, i].where[gp.Ord(t) == 1] = start[i]
    x.fx[t, i].where[gp.Ord(t) == gp.Card(t)] = 0

    dynamics = gp.Equation(m, "dynamics", domain=[t, i])
    dynamics[t, i].where[gp.Ord(t) < gp.Card(t)] = x[t.lead(1), i] == (
        gp.Sum(j, a[i, j] * x[t, j]) + gp.Sum(k, b[i, k] * u[t, k])
    )

    cost = gp.Sum([t, i], gp.math.sqr(x[t, i]).where[gp.Ord(t) > 1]) + gp.Sum(
        [t, k], gp.math.sqr(u[t, k]).where[gp.Ord(t) < gp.Card(t)]
    )
    model = gp.Model(m, "control", equations=[dynamics], problem="QCP", sense="min", objective=cost)
    model.solve()
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)  # convex
    return {"objective": model.objective_value, "u": u.toDense()[:-1].tolist()}


if __name__ == "__main__":
    print(solve())
