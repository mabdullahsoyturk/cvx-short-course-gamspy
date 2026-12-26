"""Logistic regression on pairwise features with L1 regularization (model_fitting.ipynb).

The logistic loss is modelled directly as a smooth NLP; the 1-norm is split into nonnegative parts. Every eleventh
of the 100 upstream weights is solved.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "model_fitting.npz")
WEIGHTS = np.logspace(-4, 0, 100)[::11]


def solve():
    X, Y = DATA["X"], DATA["Y"].ravel()
    samples, columns = X.shape
    m = gp.Container()
    i = gp.Set(m, "i", records=range(samples), description="samples")
    k = gp.Set(m, "k", records=range(columns), description="features, the last one is the constant")
    x = gp.Parameter(m, "x", domain=[i, k], records=X)
    y = gp.Parameter(m, "y", domain=i, records=Y)
    weight = gp.Parameter(m, "weight")

    plus = gp.Variable(m, "plus", type="positive", domain=k)
    minus = gp.Variable(m, "minus", type="positive", domain=k)
    margin = gp.Variable(m, "margin", domain=i)
    define = gp.Equation(m, "define", domain=i)
    define[i] = margin[i] == y[i] * gp.Sum(k, x[i, k] * (plus[k] - minus[k]))

    loss = gp.Sum(i, gp.math.log(1 + gp.math.exp(-margin[i]))) / samples
    penalty = gp.Sum(k.where[gp.Ord(k) < gp.Card(k)], plus[k] + minus[k])
    model = gp.Model(m, "logistic", equations=[define], problem="NLP", sense="min", objective=loss + weight * penalty)
    objectives, train_error, test_error = [], [], []
    for value in WEIGHTS:
        weight[...] = value
        model.solve(solver="CONOPT")
        assert model.status == gp.ModelStatus.OptimalLocal  # convex, so the local optimum is global
        objectives.append(model.objective_value)
        theta = plus.toDense() - minus.toDense()
        for Z, features, errors in ((DATA["Z"], X, train_error), (DATA["Z_test"], DATA["X_test"], test_error)):
            truth = np.sign(Z @ DATA["theta_true"].ravel())
            errors.append(float(np.mean(truth != np.sign(features @ theta))))
    return {"objectives": objectives, "train_error": train_error, "test_error": test_error}


if __name__ == "__main__":
    print(solve())
