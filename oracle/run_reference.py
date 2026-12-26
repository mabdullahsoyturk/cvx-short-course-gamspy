"""Run the CVXPY short course notebooks and record reference values and data.

    python oracle/run_reference.py <checkout of cvxgrp/cvx_short_course> [section ...]

Code cells are executed from the checkout. Patches: plotting is replaced by a stub, ECOS (no longer shipped with
CVXPY) and SCS are replaced by Clarabel with tight tolerances. The random data the notebooks draw (seeds 1 and 2)
is stored in data/ and read by the GAMSPy models. Exercises without an upstream solution are solved here with
CVXPY or a closed form ("derived").
"""

import contextlib
import io
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import cvxpy as cp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = Path(sys.argv[1]).resolve()
DOCS = UPSTREAM / "book" / "docs"
TIGHT = {"tol_gap_abs": 1e-10, "tol_gap_rel": 1e-10, "tol_feas": 1e-10}

for name in ("matplotlib", "matplotlib.pyplot", "dask"):
    sys.modules[name] = MagicMock()

cases = {}
solves = []
original_solve = cp.Problem.solve


def solve(self, *args, **kwargs):
    value = original_solve(self, solver=cp.CLARABEL, **TIGHT)
    solves.append(value)
    return value


cp.Problem.solve = solve


def cells(rel):
    notebook = json.loads((DOCS / rel).read_text())
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]


def run(rel, upto=None, skip=(), replace=()):
    """Execute the code cells of a notebook and return its namespace and the optimal values, in order."""
    solves.clear()
    namespace = {}
    for n, source in enumerate(cells(rel)[:upto]):
        if n in skip:
            continue
        source = "\n".join(line for line in source.split("\n") if not line.startswith("%"))
        for old, new in replace:
            source = source.replace(old, new)
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(source, f"{rel}[{n}]", "exec"), namespace)
    return namespace, list(solves)


def data(name, **arrays):
    np.savez_compressed(ROOT / "data" / f"{name}.npz", **arrays)


def record(model, source, kind, expected, **extra):
    def plain(v):
        if isinstance(v, dict):
            return {k: plain(x) for k, x in v.items()}
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        return v.item() if isinstance(v, np.generic) else v

    cases[f"models/{model}.py"] = {"source": source, "kind": kind, **extra, "expected": plain(expected)}
    print(model, str(cases[f"models/{model}.py"]["expected"])[:150], flush=True)


NB = "book/docs/{}/notebooks/{}.ipynb"


def intro():
    ns, v = run("intro/notebooks/control.ipynb", upto=2)
    data("control", A=ns["A"], B=ns["B"], x_0=ns["x_0"])
    record(
        "intro/control",
        NB.format("intro", "control"),
        "executed",
        {"objective": v[0]},
        note="The saved notebook output, 2515.656, comes from a looser solve; Clarabel at 1e-10 gives this value.",
    )

    ns, v = run("intro/notebooks/SVM.ipynb", upto=3)
    data("svm", **{k: ns[k] for k in ("X", "Y", "X_test", "Y_test", "beta_true")})
    record(
        "intro/svm",
        NB.format("intro", "SVM"),
        "executed",
        {"objectives": v[::9]},
        rtol=1e-6,
        note="Every ninth of the 100 upstream values of lambda.",
    )


def applications():
    src = "applications"
    # the notebook does not keep the factors; they are captured one test at a time
    ns, v = run(
        f"{src}/notebooks/huber_regression.ipynb",
        upto=2,
        replace=[
            ("p_vals = ", "factors, ys = [], []\np_vals = "),
            ("beta = cp.Variable((n, 1))", "factors.append(factor); ys.append(Y); beta = cp.Variable((n, 1))"),
        ],
    )
    pick = [0, 12, 24, 36, 49]
    data(
        "huber_regression",
        X=ns["X"],
        beta_true=ns["beta_true"],
        p=ns["p_vals"][pick],
        factor=np.hstack([ns["factors"][k] for k in pick]).astype(np.int8),
        Y=np.hstack([ns["ys"][k] for k in pick]),
    )
    expected = {
        "least_squares": [v[3 * k] for k in pick],
        "prescient": [v[3 * k + 1] for k in pick],
        "huber": [v[3 * k + 2] for k in pick],
        "error_least_squares": ns["lsq_data"][pick],
        "error_prescient": ns["prescient_data"][pick],
    }
    record(
        f"{src}/huber_regression",
        NB.format(src, "huber_regression"),
        "executed",
        expected,
        rtol=1e-5,
        note="Five of the 50 upstream values of p.",
    )

    ns, v = run(f"{src}/notebooks/model_fitting.ipynb", upto=3)
    data("model_fitting", **{k: ns[k] for k in ("X", "Y", "Z", "X_test", "Z_test", "theta_true")})
    record(
        f"{src}/model_fitting",
        NB.format(src, "model_fitting"),
        "executed",
        {"objectives": v[::11]},
        rtol=1e-6,
        note="Every eleventh of the 100 upstream values of lambda.",
    )

    ns, v = run(f"{src}/notebooks/optimal_ad.ipynb", upto=2)
    data("optimal_ad", **{k: ns[k] for k in ("B", "P", "T", "c", "R")})
    record(f"{src}/optimal_ad", NB.format(src, "optimal_ad"), "executed", {"objective": v[0]})

    # cells: 0-4 long only, 5-9 leverage limits, 10-13 factor model; numpy 2 rejects assigning a length-1 array
    SCALAR = ("= ret.value", "= ret.value.item()")
    ns, v = run(f"{src}/notebooks/portfolio_optimization.ipynb", upto=10, replace=[SCALAR])
    data("portfolio_optimization", mu=ns["mu"], Sigma=ns["Sigma"])
    long_only, leverage, bounded = v[:100], np.reshape(v[102:402], (3, 100)), v[402:405]
    record(
        f"{src}/portfolio_optimization",
        NB.format(src, "portfolio_optimization"),
        "executed",
        {"long_only": long_only[::11], "leverage": leverage[:, ::33], "bounded_risk": bounded},
        rtol=1e-6,
        note="Every eleventh (long only) or 33rd (leverage limits) of the 100 upstream values of gamma.",
    )
    ns, v = run(
        f"{src}/notebooks/portfolio_optimization.ipynb",
        skip=range(1, 11),
        replace=[
            ("sp.diags", "np.diag"),
            ("import numpy as np", "import numpy as np, cvxpy as cp"),
        ],
    )
    data("portfolio_factor_model", mu=ns["mu"], Sigma_tilde=ns["Sigma_tilde"], D=np.diag(ns["D"]), F=ns["F"])
    record(
        f"{src}/portfolio_factor_model",
        NB.format(src, "portfolio_optimization"),
        "executed",
        {"objective": v[0], "objective_dense": v[1]},
        rtol=1e-6,
    )

    ns, v = run(f"{src}/notebooks/quantile_regression.ipynb", upto=2)
    prob, tau, x = ns["prob"], ns["tau"], ns["x"]
    values = []
    for tau.value in (0.9, 0.5, 0.1):
        values.append(prob.solve())
    data("quantile_regression", x=x)
    record(f"{src}/quantile_regression", NB.format(src, "quantile_regression"), "executed", {"objectives": values})

    ns, v = run(f"{src}/notebooks/worst_case_analysis.ipynb")
    data("worst_case_analysis", mu=ns["mu"], Sigma_nom=ns["Sigma_nom"])
    record(
        f"{src}/worst_case_analysis",
        NB.format(src, "worst_case_analysis"),
        "executed",
        {"nominal_risk": v[0], "worst_case_risk": v[1]},
        rtol=1e-5,
    )


def dcp():
    ns, v = run("dcp/notebooks/trade_off_curves.ipynb", upto=3)
    data("trade_off_curves", A=ns["A"], b=ns["b"])
    record(
        "dcp/trade_off_curves",
        NB.format("dcp", "trade_off_curves"),
        "executed",
        {"objective": v[0], "objectives": v[1::9]},
        note="Every ninth of the 100 upstream values of gamma.",
    )
    ns, v = run("python_intro/notebooks/cvxprob.ipynb")
    data("cvxprob", A=ns["A"], b=ns["b"])
    record(
        "python_intro/cvxprob",
        NB.format("python_intro", "cvxprob"),
        "executed",
        {"objective": v[0], "x": ns["x"].value, "lower_bound_duals": ns["constraints"][0].dual_value},
        rtol=1e-5,
        atol=1e-5,
    )
    solves.clear()
    ns = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec((UPSTREAM / "test.py").read_text(), ns)
    data("test", A=ns["A"], b=ns["b"])
    record("test", "test.py", "executed", {"objective": solves[0], "x": ns["x"].value}, rtol=1e-5, atol=1e-5)


def exercises():
    src = "exercises"
    note = "The upstream notebook gives the data but no solution; the reference is an independent CVXPY model."

    ns, _ = run(f"{src}/notebooks/13.20.ipynb")
    Sigma, rho = ns["Sigma"], ns["rho"]
    x = cp.Variable(4)
    value = cp.Problem(cp.Minimize(0.5 * cp.quad_form(x, Sigma) - rho @ cp.log(x))).solve()
    data("ex_13_20", Sigma=Sigma, rho=rho)
    record(
        f"{src}/ex_13_20_risk_parity",
        NB.format(src, "13.20"),
        "derived",
        {"objective": value, "weights": x.value / sum(x.value), "contributions": rho},
        rtol=1e-5,
        note=note,
    )

    source = cells(f"{src}/notebooks/13.21.ipynb")[0].split("## Plotting code")[0]
    ns = {}
    exec(source, ns)
    np.random.seed(0)
    T, n, gamma, mu, Sigma = (ns[k] for k in ("T", "n", "gamma", "mu", "Sigma"))
    returns = np.array([ns["generateReturns"]() for _ in range(T)])
    w, now, kappa = cp.Variable(n), cp.Parameter(n), cp.Parameter(n, nonneg=True)
    utility = mu @ w - gamma / 2 * cp.quad_form(w, Sigma)
    target = cp.Problem(cp.Maximize(utility), [cp.sum(w) == 1])
    target_value = target.solve()
    w_star = w.value
    trade = cp.Problem(cp.Maximize(utility - kappa @ cp.abs(w - now)), [cp.sum(w) == 1])
    no_trade, final = [], []
    for kappa.value in (ns["kappa_1"], ns["kappa_2"]):
        now.value, count = w_star, 0
        for t in range(T):
            trade.solve()
            count += max(abs(w.value - now.value)) <= ns["threshold"]
            now.value = returns[t] * w.value / (returns[t] @ w.value)
        no_trade.append(count / T)
        final.append(now.value)
    data("ex_13_21", mu=mu, Sigma=Sigma, kappa=np.array([ns["kappa_1"], ns["kappa_2"]]), returns=returns)
    record(
        f"{src}/ex_13_21_rebalancing",
        NB.format(src, "13.21"),
        "derived",
        {"target_objective": target_value, "target": w_star, "no_trade_fraction": no_trade, "final_weights": final},
        rtol=1e-4,
        atol=1e-5,
        note=note + " Returns drawn once with seed 0.",
    )

    ns, _ = run(f"{src}/notebooks/13.22.ipynb", upto=1)
    Sigmas = np.array([ns[f"Sigma_{k}"] for k in range(1, 7)])
    w = cp.Variable(10)
    worst = cp.max(cp.hstack([cp.quad_form(w, cp.psd_wrap(s)) for s in Sigmas]))
    value = cp.Problem(cp.Maximize(ns["mu"] @ w - ns["gamma"] * worst), [cp.sum(w) == 1]).solve()
    data("ex_13_22", mu=ns["mu"], Sigma=Sigmas)
    record(
        f"{src}/ex_13_22_multiple_risk_models",
        NB.format(src, "13.22"),
        "derived",
        {"objective": value, "worst_case_risk": worst.value},
        rtol=1e-5,
        note=note,
    )

    ns, _ = run(f"{src}/notebooks/13.3.ipynb", upto=1)
    mu, Sigma, n, uniform = ns["mu"], ns["Sigma"], ns["n"], ns["w_unif"]
    w = cp.Variable(n)
    risk = cp.quad_form(w, cp.psd_wrap(Sigma))
    short = cp.sum(cp.neg(w)) <= 0.5
    base = [cp.sum(w) == 1, mu @ w == mu @ uniform]
    risks = [cp.Problem(cp.Minimize(risk), base + extra).solve() for extra in ([], [w >= 0], [short])]
    gammas = np.logspace(-1, 5, num=128)[::14]
    curves = [
        [cp.Problem(cp.Maximize(mu @ w - g * risk), [cp.sum(w) == 1, extra]).solve() for g in gammas]
        for extra in (w >= 0, short)
    ]
    data("ex_13_3", mu=mu, Sigma=Sigma)
    record(
        f"{src}/ex_13_3_simple_portfolio",
        NB.format(src, "13.3"),
        "derived",
        {
            "risk_uniform": uniform @ Sigma @ uniform,
            "risk_unconstrained": risks[0],
            "risk_long_only": risks[1],
            "risk_short_limit": risks[2],
            "curve_long_only": curves[0],
            "curve_short_limit": curves[1],
        },
        rtol=1e-5,
        note=note + " Every 14th of the 128 values of gamma.",
    )

    ns, _ = run(f"{src}/notebooks/16.9.ipynb", upto=1)
    p, u, T = ns["p"], ns["u"], ns["T"]

    def storage(Q, rate):
        q, c = cp.Variable(T), cp.Variable(T)
        cons = [q[1:] == q[:-1] + c[:-1], q[0] == q[-1] + c[-1], q >= 0, q <= Q, cp.abs(c) <= rate, u + c >= 0]
        return cp.Problem(cp.Minimize(p @ (u + c)), cons).solve()

    Qs = np.linspace(0, 150, 31)[::3]
    data("ex_16_9", p=p, u=u)
    record(
        f"{src}/ex_16_9_energy_storage",
        NB.format(src, "16.9"),
        "derived",
        {
            "cost_code": storage(35, 5),
            "cost_text": storage(35, 3),
            "curve_1": [storage(q, 1) for q in Qs],
            "curve_3": [storage(q, 3) for q in Qs],
        },
        note=note + " The text asks for C = D = 3, the code cell sets C = D = 5; both are solved. "
        "Every third of the 31 capacities.",
    )

    ns, _ = run(f"{src}/notebooks/17.3.ipynb", upto=1)
    S, vmax, n = ns["S"], ns["vmax"], ns["n"]

    def growth(*knocked):
        v = cp.Variable(n)
        return cp.Problem(cp.Maximize(v[n - 1]), [S @ v == 0, v >= 0, v <= vmax, *[v[k] == 0 for k in knocked]]).solve()

    best = growth()
    single = [growth(i) for i in range(n)]
    essential = [i + 1 for i in range(n) if single[i] < 0.2 * best]
    others = [i for i in range(n) if i + 1 not in essential]
    lethal = [[i + 1, j + 1] for i in others for j in others if i < j and growth(i, j) < 0.2 * best]
    record(
        f"{src}/ex_17_3_flux_balance",
        NB.format(src, "17.3"),
        "derived",
        {"objective": best, "essential": essential, "synthetic_lethal": lethal},
        note=note,
    )

    ns, _ = run(f"{src}/notebooks/3.20.ipynb", upto=1)
    n, a, b, c, d = (ns[k] for k in ("n", "a", "b", "c", "d"))
    t = cp.Variable(n)
    fuel = a * cp.sum(cp.multiply(d**2, cp.inv_pos(t))) + b * sum(d) + c * cp.sum(t)
    tau = cp.cumsum(t)
    cons = [t >= d / ns["smax"], t <= d / ns["smin"], tau >= ns["tau_min"], tau <= ns["tau_max"]]
    value = cp.Problem(cp.Minimize(fuel), cons).solve()
    names = {"d": "d", "slowest": "smin", "fastest": "smax", "tau_min": "tau_min", "tau_max": "tau_max"}
    data("ex_3_20", **{k: np.asarray(ns[v], float).ravel() for k, v in names.items()})
    record(
        f"{src}/ex_3_20_vehicle_speed", NB.format(src, "3.20"), "derived", {"objective": value}, rtol=1e-6, note=note
    )

    np.random.seed(1)
    c, u = np.abs(np.random.randn(10)), np.abs(np.random.randn(10))
    root = np.roots([1, 1, 0, -1])
    z = root[np.isreal(root)].real[0]  # z = exp(-x) solves z^3 + z^2 = 1
    data("dcp_analysis", c=c, u=u)
    record(
        f"{src}/dcp_analysis",
        NB.format(src, "DCP_analysis"),
        "derived",
        {
            "problem_1": 1.0,
            "problem_2": 2.4,
            "problem_3": 2 - np.sqrt(0.4),
            "problem_4": 0.0,
            "problem_5": 2 - np.log(z),
            "bonus_1": -1.0,
            "bonus_2": -sum(c),
        },
        rtol=1e-5,
        atol=1e-5,
        note="Closed forms; the notebook states the problems without a solution. Bonus 1 is a minimisation in the "
        "text (unbounded) and a maximisation in the code; the code version is used. The infimum of bonus 2 is not "
        "attained in x.",
    )

    ns, _ = run(f"{src}/notebooks/Lasso.ipynb", upto=1)
    A, y, true_x, n = ns["A"], ns["y"], ns["true_x"], ns["n"]
    x = cp.Variable(n)
    ridge = np.linalg.solve(A.T @ A + np.eye(n), A.T @ y)
    ridge_value = np.sum((A @ ridge - y) ** 2) + ridge @ ridge
    gammas = np.logspace(-4, 2, 30)
    lasso = [cp.Problem(cp.Minimize(cp.sum_squares(A @ x - y) + g * cp.norm1(x))).solve() for g in (1, *gammas[14::5])]
    data("lasso", A=A, y=y, true_x=true_x)
    record(
        f"{src}/lasso",
        NB.format(src, "Lasso"),
        "derived",
        {"ridge": ridge_value, "ridge_error": np.linalg.norm(ridge - true_x), "lasso": lasso},
        rtol=1e-5,
        note=note + " Ridge by the normal equations. LASSO for gamma = 1 and four of the 30 grid values.",
    )

    x, y = cp.Variable(), cp.Variable()
    value = cp.Problem(cp.Minimize(cp.abs(x) - 2 * cp.sqrt(y)), [2 >= cp.exp(x), x + y == 5]).solve()
    record(
        f"{src}/hello_world",
        NB.format(src, "hello_world"),
        "derived",
        {"objective": -2 * np.sqrt(5), "x": 0.0, "y": 5.0},
        atol=1e-4,
        note=f"Closed form (the slope of |x| dominates at 0); CVXPY gives {value:.6f}.",
    )

    ns, _ = run(f"{src}/notebooks/sum_k_largest.ipynb", upto=3)
    x = cp.Variable(ns["n"])
    loss = cp.sum_largest(cp.abs(x), ns["k"]) + 1e-3 * cp.norm(x, 1)
    data("sum_k_largest", A=ns["A"], y=ns["y"])
    record(
        f"{src}/sum_k_largest",
        NB.format(src, "sum_k_largest"),
        "executed",
        {"objective": cp.Problem(cp.Minimize(loss), [ns["A"] @ x == ns["y"]]).solve()},
        note="Value of the notebook's own check with the built-in sum_largest atom.",
    )


if __name__ == "__main__":
    # optional further arguments restrict the run to some sections; other recorded values are kept
    path = ROOT / "oracle" / "expected.json"
    if path.exists():
        cases.update(json.loads(path.read_text()))
    sections = {"intro": intro, "applications": applications, "dcp": dcp, "exercises": exercises}
    for section in sys.argv[2:] or sections:
        sections[section]()
        path.write_text(json.dumps(cases, indent=2) + "\n")
