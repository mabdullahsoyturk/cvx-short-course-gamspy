"""Speed schedule of a vehicle with arrival windows and minimum fuel (3.20.ipynb).

The variables are the travel times d / s of the segments, which makes the fuel use convex.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "ex_3_20.npz")
A, B, C = 1, 6, 10  # fuel rate A s^2 + B s + C


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, 101), description="segments")
    d, slowest, fastest, tau_min, tau_max = (
        gp.Parameter(m, name, domain=i, records=DATA[name])
        for name in ("d", "slowest", "fastest", "tau_min", "tau_max")
    )
    t = gp.Variable(m, "t", type="positive", domain=i, description="travel time")
    t.lo[i] = d[i] / fastest[i]
    t.up[i] = d[i] / slowest[i]
    t.l[i] = t.up[i]
    tau = gp.Variable(m, "tau", domain=i, description="arrival time")
    tau.lo[i] = tau_min[i]
    tau.up[i] = tau_max[i]
    arrive = gp.Equation(m, "arrive", domain=i)
    arrive[i] = tau[i] == tau[i.lag(1)] + t[i]
    fuel = gp.Sum(i, A * gp.math.sqr(d[i]) / t[i] + B * d[i] + C * t[i])
    model = gp.Model(m, "speed", equations=[arrive], problem="NLP", sense="min", objective=fuel)
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # convex
    return {"objective": model.objective_value, "speed": (DATA["d"] / t.toDense()).tolist()}


if __name__ == "__main__":
    print(solve())
