"""Charging schedule of a battery under time-varying prices (16.9.ipynb).

The exercise text uses a charge and discharge limit of 3 and the code cell one of 5; both are solved. The trade-off
curves use every third of the 31 capacities.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "ex_16_9.npz")
CAPACITIES = np.linspace(0, 150, 31)[::3]


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=range(1, 97), description="quarter hours")
    price = gp.Parameter(m, "price", domain=t, records=DATA["p"])
    usage = gp.Parameter(m, "usage", domain=t, records=DATA["u"])
    q = gp.Variable(m, "q", type="positive", domain=t, description="stored energy")
    c = gp.Variable(m, "c", domain=t, description="charging")
    balance = gp.Equation(m, "balance", domain=t)
    balance[t] = q[t.lead(1, "circular")] == q[t] + c[t]
    no_feed_in = gp.Equation(m, "no_feed_in", domain=t)
    no_feed_in[t] = usage[t] + c[t] >= 0
    model = gp.Model(
        m,
        "battery",
        equations=[balance, no_feed_in],
        problem="LP",
        sense="min",
        objective=gp.Sum(t, price[t] * (usage[t] + c[t])),
    )

    def cost(capacity, rate):
        q.up[t] = float(capacity)
        c.lo[t] = -rate
        c.up[t] = rate
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        return model.objective_value

    return {
        "cost_code": cost(35, 5),
        "cost_text": cost(35, 3),
        "curve_1": [cost(capacity, 1) for capacity in CAPACITIES],
        "curve_3": [cost(capacity, 3) for capacity in CAPACITIES],
    }


if __name__ == "__main__":
    print(solve())
