"""Seven small problems that need a reformulation in CVXPY (DCP_analysis.ipynb).

GAMSPy accepts most of the original expressions as an NLP. The changes made here are: problem 3 and problem 5 are
restated with the equivalent convex constraints, and bonus problem 2 uses t = 1 / (u - x), so that its infimum (not
attained in x) is reached at t = 0. Bonus problem 1 follows the upstream code, which maximizes; the text minimizes
the same expression, which is unbounded.
"""

from pathlib import Path

import gamspy as gp
import gamspy.math as gmath
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "dcp_analysis.npz")


def optimize(m, name, sense, objective, equations=(), problem="NLP"):
    model = gp.Model(m, name, equations=list(equations), problem=problem, sense=sense, objective=objective)
    model.solve(solver="CONOPT")
    assert model.status in (gp.ModelStatus.OptimalLocal, gp.ModelStatus.OptimalGlobal)
    return model.objective_value


def solve():
    out = {}
    m = gp.Container()
    x = gp.Variable(m, "x")
    x.l[...] = 1
    out["problem_1"] = optimize(m, "p1", "min", gmath.sqrt(gmath.sqr(x) + 1))

    x2 = gp.Variable(m, "x2", type="positive")
    x2.lo[...] = 0.01
    e2 = gp.Equation(m, "e2")
    e2[...] = 2 / x2 == 5
    out["problem_2"] = optimize(m, "p2", "min", x2 + 2, [e2])

    x3 = gp.Variable(m, "x3")
    e3 = gp.Equation(m, "e3")
    e3[...] = 5 * gmath.sqr(x3) <= 2
    out["problem_3"] = optimize(m, "p3", "min", x3 + 2, [e3])

    x4 = gp.Variable(m, "x4")
    y4 = gp.Variable(m, "y4")
    y4.lo[...] = 1
    positive_part = gp.Variable(m, "positive_part", type="positive")
    e4 = gp.Equation(m, "e4")
    e4[...] = gmath.sqr(x4) / y4 >= 0
    f4 = gp.Equation(m, "f4")
    f4[...] = positive_part >= x4
    out["problem_4"] = optimize(m, "p4", "min", positive_part, [e4, f4])

    x5 = gp.Variable(m, "x5")
    x5.l[...] = 1
    e5 = gp.Equation(m, "e5")
    e5[...] = gmath.exp(-3 * x5) + gmath.exp(-2 * x5) <= 1
    out["problem_5"] = optimize(m, "p5", "min", x5 + 2, [e5])

    x6 = gp.Variable(m, "x6")
    x6.lo[...] = 1
    largest = gp.Variable(m, "largest")
    largest.lo[...] = 4
    e6 = gp.Equation(m, "e6")
    e6[...] = largest >= x6
    out["bonus_1"] = optimize(m, "p6", "max", -gmath.sqr(largest - 3), [e6])

    i = gp.Set(m, "i", records=range(10))
    c = gp.Parameter(m, "c", domain=i, records=DATA["c"])
    u = gp.Parameter(m, "u", domain=i, records=DATA["u"])
    t = gp.Variable(m, "t", type="positive", domain=i, description="1 / (u - x)")
    out["bonus_2"] = optimize(m, "p7", "min", gp.Sum(i, c[i] * (u[i] * t[i] - 1)), problem="LP")
    return out


if __name__ == "__main__":
    print(solve())
