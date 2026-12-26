"""Minimum-norm solution for the sum of the k largest absolute values (sum_k_largest.ipynb).

The sum of the k largest entries is k q + sum max(|x| - q, 0) minimized over q, which needs only linear constraints.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "sum_k_largest.npz")
K = 3
GAMMA = 1e-3


def solve():
    A = DATA["A"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(A.shape[0]))
    j = gp.Set(m, "j", records=range(A.shape[1]))
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    y = gp.Parameter(m, "y", domain=i, records=DATA["y"])

    plus = gp.Variable(m, "plus", type="positive", domain=j)
    minus = gp.Variable(m, "minus", type="positive", domain=j)
    q = gp.Variable(m, "q", description="threshold")
    excess = gp.Variable(m, "excess", type="positive", domain=j)
    fit = gp.Equation(m, "fit", domain=i)
    fit[i] = gp.Sum(j, a[i, j] * (plus[j] - minus[j])) == y[i]
    above = gp.Equation(m, "above", domain=j)
    above[j] = excess[j] >= plus[j] + minus[j] - q

    model = gp.Model(
        m,
        "largest",
        equations=[fit, above],
        problem="LP",
        sense="min",
        objective=K * q + gp.Sum(j, excess[j]) + GAMMA * gp.Sum(j, plus[j] + minus[j]),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "x": (plus.toDense() - minus.toDense()).tolist()}


if __name__ == "__main__":
    print(solve())
