"""Flux balance analysis with essential genes and synthetic lethal pairs (17.3.ipynb).

The knock-out study is one LP with a block per knocked-out pair, because the blocks are independent.
"""

import gamspy as gp

METABOLITES = ["M1", "M2", "M3", "M4", "M5", "M6"]
REACTIONS = {  # production of each metabolite per unit of the reaction
    "R1": {"M1": 1},
    "R2": {"M1": -1, "M2": 1},
    "R3": {"M1": -1, "M3": 1},
    "R4": {"M2": -1, "M4": 2, "M5": -1},
    "R5": {"M5": 1},
    "R6": {"M2": -2, "M3": 1, "M6": 1},
    "R7": {"M3": -1, "M4": 1},
    "R8": {"M6": -1},
    "R9": {"M4": -1},
}
VMAX = [10.10, 100, 5.90, 100, 3.70, 100, 100, 100, 100]
GROWTH = "R9"


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=METABOLITES, description="metabolites")
    r = gp.Set(m, "r", records=list(REACTIONS), description="reactions, each controlled by one gene")
    a, b = gp.Alias(m, "a", r), gp.Alias(m, "b", r)
    s = gp.Parameter(
        m, "s", domain=[i, r], records=[(k, name, v) for name, row in REACTIONS.items() for k, v in row.items()]
    )
    vmax = gp.Parameter(m, "vmax", domain=r, records=list(zip(REACTIONS, VMAX)))

    v = gp.Variable(m, "v", type="positive", domain=r, description="flux")
    v.up[r] = vmax[r]
    conserve = gp.Equation(m, "conserve", domain=i)
    conserve[i] = gp.Sum(r, s[i, r] * v[r]) == 0
    wild = gp.Model(m, "wild", equations=[conserve], problem="LP", sense="max", objective=1 * v[GROWTH])

    pair = gp.Set(m, "pair", domain=[a, b], description="knocked-out genes, a single gene when a = b")
    pair[a, b] = gp.Ord(a) <= gp.Ord(b)
    f = gp.Variable(m, "f", type="positive", domain=[a, b, r], description="flux after the knock-out")
    f.up[a, b, r] = vmax[r]
    f.fx[a, b, a] = 0
    f.fx[a, b, b] = 0
    conserve_ko = gp.Equation(m, "conserve_ko", domain=[a, b, i])
    conserve_ko[pair[a, b], i] = gp.Sum(r, s[i, r] * f[a, b, r]) == 0
    knock_out = gp.Model(
        m,
        "knock_out",
        equations=[conserve_ko],
        problem="LP",
        sense="max",
        objective=gp.Sum(pair[a, b], f[a, b, GROWTH]),
    )
    for model in (wild, knock_out):
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal

    best = wild.objective_value
    growth = {(p, q): f.toDict().get((p, q, GROWTH), 0.0) for p, q in pair.toList()}
    essential = [g for g in REACTIONS if growth[g, g] < 0.2 * best]
    lethal = [
        [p, q] for (p, q), value in growth.items() if p != q and not {p, q} & set(essential) and value < 0.2 * best
    ]
    return {
        "objective": best,
        "essential": [int(g[1:]) for g in essential],
        "synthetic_lethal": sorted([int(p[1:]), int(q[1:])] for p, q in lethal),
    }


if __name__ == "__main__":
    print(solve())
