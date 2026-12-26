"""Autoregressive quantile regression for three quantiles (quantile_regression.ipynb)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "quantile_regression.npz")
TRAIN, SKIP, LAGS = 400, 100, 11


def solve():
    x = DATA["x"]
    m = gp.Container()
    t = gp.Set(m, "t", records=range(SKIP, SKIP + TRAIN), description="training periods")
    k = gp.Set(m, "k", records=range(1, LAGS + 1), description="lags")
    y = gp.Parameter(m, "y", domain=t, records=x[SKIP : SKIP + TRAIN])
    past = np.array([[x[s - lag] for lag in range(1, LAGS + 1)] for s in range(SKIP, SKIP + TRAIN)])
    history = gp.Parameter(m, "history", domain=[t, k], records=past)
    tau = gp.Parameter(m, "tau")

    w = gp.Variable(m, "w", domain=k)
    v = gp.Variable(m, "v")
    over = gp.Variable(m, "over", type="positive", domain=t, description="observation above the prediction")
    under = gp.Variable(m, "under", type="positive", domain=t, description="observation below the prediction")
    residual = gp.Equation(m, "residual", domain=t)
    residual[t] = over[t] - under[t] == y[t] - gp.Sum(k, history[t, k] * w[k]) - v

    model = gp.Model(
        m,
        "quantile",
        equations=[residual],
        problem="LP",
        sense="min",
        objective=gp.Sum(t, tau * over[t] + (1 - tau) * under[t]),
    )
    objectives, share_below = [], []
    for value in (0.9, 0.5, 0.1):
        tau[...] = value
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        objectives.append(model.objective_value)
        fitted = past @ w.toDense() + v.toValue()
        share_below.append(float(np.mean(x[SKIP : SKIP + TRAIN] <= fitted + 1e-9)))
    return {"objectives": objectives, "share_below": share_below}


if __name__ == "__main__":
    print(solve())
