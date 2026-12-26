"""Allocation of display slots to advertising contracts with capped budgets (optimal_ad.ipynb)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "optimal_ad.npz")


def solve():
    m = gp.Container()
    a = gp.Set(m, "a", records=list("ABCDE"), description="ads")
    t = gp.Set(m, "t", records=range(24), description="hours")
    budget = gp.Parameter(m, "budget", domain=a, records=DATA["B"].ravel())
    clicks = gp.Parameter(m, "clicks", domain=[a, t], records=DATA["P"], description="click-through rate")
    traffic = gp.Parameter(m, "traffic", domain=t, records=DATA["T"])
    contract = gp.Parameter(m, "contract", domain=a, records=DATA["c"], description="minimum number of displays")
    price = gp.Parameter(m, "price", domain=a, records=DATA["R"].ravel(), description="revenue per click")

    show = gp.Variable(m, "show", type="positive", domain=[a, t], description="displays")
    revenue = gp.Variable(m, "revenue", domain=a)
    revenue.up[a] = budget[a]

    earned = gp.Equation(m, "earned", domain=a)
    earned[a] = revenue[a] <= price[a] * gp.Sum(t, clicks[a, t] * show[a, t])
    capacity = gp.Equation(m, "capacity", domain=t)
    capacity[t] = gp.Sum(a, show[a, t]) <= traffic[t]
    promised = gp.Equation(m, "promised", domain=a)
    promised[a] = gp.Sum(t, show[a, t]) >= contract[a]

    model = gp.Model(m, "ads", equations=m.getEquations(), problem="LP", sense="max", objective=gp.Sum(a, revenue[a]))
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "revenue": revenue.toDict(), "show": show.toDict()}


if __name__ == "__main__":
    print(solve())
