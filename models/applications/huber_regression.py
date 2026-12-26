"""Least squares, prescient and Huber regression with sign errors (huber_regression.ipynb).

The 2-norm fits are solved as least squares problems and their square root is reported. The Huber penalty uses
its QP form with an inlier part and a linearly penalized outlier part. Five of the 50 error rates are solved.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "huber_regression.npz")


def solve():
    X = DATA["X"].T
    beta_true = DATA["beta_true"].ravel()
    m = gp.Container()
    i = gp.Set(m, "i", records=range(X.shape[0]), description="samples")
    j = gp.Set(m, "j", records=range(X.shape[1]), description="features")
    x = gp.Parameter(m, "x", domain=[i, j], records=X)
    y = gp.Parameter(m, "y", domain=i)

    beta = gp.Variable(m, "beta", domain=j)
    inlier = gp.Variable(m, "inlier", domain=i, description="quadratically penalized part of the residual")
    over = gp.Variable(m, "over", type="positive", domain=i, description="linearly penalized excess")
    under = gp.Variable(m, "under", type="positive", domain=i, description="linearly penalized shortfall")

    least = gp.Equation(m, "least", domain=i)
    least[i] = inlier[i] == gp.Sum(j, x[i, j] * beta[j]) - y[i]
    split = gp.Equation(m, "split", domain=i)
    split[i] = inlier[i] + over[i] - under[i] == gp.Sum(j, x[i, j] * beta[j]) - y[i]

    squares = gp.Sum(i, gp.math.sqr(inlier[i]))
    least_squares = gp.Model(m, "least_squares", equations=[least], problem="QCP", sense="min", objective=squares)
    huber = gp.Model(
        m, "huber", equations=[split], problem="QCP", sense="min", objective=squares + 2 * gp.Sum(i, over[i] + under[i])
    )

    def fit(model, target):
        y.setRecords(target)
        model.solve()
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)  # convex
        error = np.linalg.norm(beta.toDense() - beta_true) / np.linalg.norm(beta_true)
        return model.objective_value, float(error)

    out = {k: [] for k in ("least_squares", "prescient", "huber")}
    out |= {f"error_{k}": [] for k in list(out)}
    for k in range(len(DATA["p"])):
        target, sign = DATA["Y"][:, k], DATA["factor"][:, k]
        for name, model, values in (
            ("least_squares", least_squares, target),
            ("prescient", least_squares, sign * target),  # the sign errors are known and undone
            ("huber", huber, target),
        ):
            value, error = fit(model, values)
            out[name].append(value if name == "huber" else value**0.5)
            out[f"error_{name}"].append(error)
    return out


if __name__ == "__main__":
    print(solve())
