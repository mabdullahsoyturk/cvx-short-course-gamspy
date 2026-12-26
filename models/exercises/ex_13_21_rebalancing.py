"""Multi-period portfolio rebalancing with linear transaction costs (13.21.ipynb).

One small QP is solved per period; the next starting weights follow from the simulated returns. Absolute trades are
split into purchases and sales.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "ex_13_21.npz")
GAMMA = 8.0
THRESHOLD = 0.001


def solve():
    returns = DATA["returns"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(5), description="assets")
    j = gp.Alias(m, "j", i)
    mu = gp.Parameter(m, "mu", domain=i, records=DATA["mu"])
    sigma = gp.Parameter(m, "sigma", domain=[i, j], records=DATA["Sigma"])
    kappa = gp.Parameter(m, "kappa", domain=i, description="transaction cost")
    now = gp.Parameter(m, "now", domain=i, description="weights before trading")

    w = gp.Variable(m, "w", domain=i, description="weights after trading")
    buy = gp.Variable(m, "buy", type="positive", domain=i)
    sell = gp.Variable(m, "sell", type="positive", domain=i)
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(i, w[i]) == 1
    trade = gp.Equation(m, "trade", domain=i)
    trade[i] = w[i] == now[i] + buy[i] - sell[i]

    utility = gp.Sum(i, mu[i] * w[i]) - GAMMA / 2 * gp.Sum([i, j], w[i] * sigma[i, j] * w[j])
    cost = gp.Sum(i, kappa[i] * (buy[i] + sell[i]))
    target = gp.Model(m, "target", equations=[budget], problem="QCP", sense="max", objective=utility)
    rebalance = gp.Model(
        m, "rebalance", equations=[budget, trade], problem="QCP", sense="max", objective=utility - cost
    )

    def weights(model):
        model.solve(solver="CONOPT")
        assert model.status == gp.ModelStatus.OptimalLocal  # concave maximization
        return w.toDense()

    star = weights(target)
    out = {"target_objective": target.objective_value, "target": star.tolist()}
    out |= {"no_trade_fraction": [], "final_weights": []}
    for costs in DATA["kappa"]:
        kappa.setRecords(costs)
        current, idle = star, 0
        for r in returns:
            now.setRecords(current)
            traded = weights(rebalance)
            idle += np.abs(traded - current).max() <= THRESHOLD
            current = r * traded / (r @ traded)
        out["no_trade_fraction"].append(float(idle / len(returns)))
        out["final_weights"].append(current.tolist())
    return out


if __name__ == "__main__":
    print(solve())
