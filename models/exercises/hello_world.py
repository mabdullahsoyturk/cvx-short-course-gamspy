"""Two-variable convex problem with an absolute value, a root and an exponential (hello_world.ipynb)."""

import gamspy as gp


def solve():
    m = gp.Container()
    x = gp.Variable(m, "x")
    y = gp.Variable(m, "y", type="positive")
    size = gp.Variable(m, "size", description="absolute value of x")
    y.l[...] = 1
    above, below = gp.Equation(m, "above"), gp.Equation(m, "below")
    above[...] = size >= x
    below[...] = size >= -x
    growth = gp.Equation(m, "growth")
    growth[...] = gp.math.exp(x) <= 2
    total = gp.Equation(m, "total")
    total[...] = x + y == 5
    model = gp.Model(
        m,
        "hello",
        equations=m.getEquations(),
        problem="NLP",
        sense="min",
        objective=size - 2 * gp.math.sqrt(y),
    )
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # convex
    return {"objective": model.objective_value, "x": x.toValue(), "y": y.toValue()}


if __name__ == "__main__":
    print(solve())
