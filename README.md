# CVXPY short course in GAMSPy

GAMSPy translations of the optimization models in the notebooks of the
[CVXPY short course](https://github.com/cvxgrp/cvx_short_course): control, support vector machines, regression,
portfolio optimization, and the exercises.

Translated from `cvxgrp/cvx_short_course` at commit `e6edfd84f041d90c8087fd9e36ad3e02b9d94ba4`.
This is an independent adaptation, not affiliated with the course authors. The explanations are not repeated here;
read them in the original notebooks.

## Usage

```sh
uv sync
uv run python models/intro/control.py   # run one model
uv run pytest -n 4                      # compare every model with its reference value
```

Several models exceed the size limits of the free GAMSPy license and need a full or academic one.

## How the translations are checked

Each model defines `solve()`, which returns its results. The test suite compares them with `oracle/expected.json`:

- `executed`: the code cells of the notebook were run with CVXPY and Clarabel.
- `derived`: the exercise has no solution upstream. The reference is an independent CVXPY model or a closed form.

```sh
uv run --group oracle python oracle/run_reference.py <checkout of cvxgrp/cvx_short_course>
```

The script also stores the random data of the notebooks in `data/`, so both sides use the same instance. Long
parameter sweeps are checked on a subset of their points, as stated in each model.

CVXPY functions such as norms, `pos` and `huber` have no direct counterpart in GAMSPy. They are written with extra
variables and linear constraints, or as smooth NLP expressions. The semidefinite program in `worst_case_analysis`
is solved as an NLP over a Cholesky factor.

## Models

| Model | Description | Translated from | Reference value |
|---|---|---|---|
| [applications/huber_regression](models/applications/huber_regression.py) | Least squares, prescient and Huber regression with sign errors (huber_regression.ipynb). | `book/docs/applications/notebooks/huber_regression.ipynb` | executed |
| [applications/model_fitting](models/applications/model_fitting.py) | Logistic regression on pairwise features with L1 regularization (model_fitting.ipynb). | `book/docs/applications/notebooks/model_fitting.ipynb` | executed |
| [applications/optimal_ad](models/applications/optimal_ad.py) | Allocation of display slots to advertising contracts with capped budgets (optimal_ad.ipynb). | `book/docs/applications/notebooks/optimal_ad.ipynb` | executed |
| [applications/portfolio_factor_model](models/applications/portfolio_factor_model.py) | Portfolio optimization with a factor risk model and with the equivalent dense one (portfolio_optimization.ipynb). | `book/docs/applications/notebooks/portfolio_optimization.ipynb` | executed |
| [applications/portfolio_optimization](models/applications/portfolio_optimization.py) | Risk-return trade-off with long-only, leverage and risk limits (portfolio_optimization.ipynb, first part). | `book/docs/applications/notebooks/portfolio_optimization.ipynb` | executed |
| [applications/quantile_regression](models/applications/quantile_regression.py) | Autoregressive quantile regression for three quantiles (quantile_regression.ipynb). | `book/docs/applications/notebooks/quantile_regression.ipynb` | executed |
| [applications/worst_case_analysis](models/applications/worst_case_analysis.py) | Worst-case risk of a portfolio under an uncertain covariance matrix (worst_case_analysis.ipynb). | `book/docs/applications/notebooks/worst_case_analysis.ipynb` | executed |
| [dcp/trade_off_curves](models/dcp/trade_off_curves.py) | Box-constrained least squares with L1 regularization along a grid of weights (trade_off_curves.ipynb). | `book/docs/dcp/notebooks/trade_off_curves.ipynb` | executed |
| [exercises/dcp_analysis](models/exercises/dcp_analysis.py) | Seven small problems that need a reformulation in CVXPY (DCP_analysis.ipynb). | `book/docs/exercises/notebooks/DCP_analysis.ipynb` | derived |
| [exercises/ex_13_20_risk_parity](models/exercises/ex_13_20_risk_parity.py) | Risk parity portfolio from a convex problem with a log barrier (13.20.ipynb). | `book/docs/exercises/notebooks/13.20.ipynb` | derived |
| [exercises/ex_13_21_rebalancing](models/exercises/ex_13_21_rebalancing.py) | Multi-period portfolio rebalancing with linear transaction costs (13.21.ipynb). | `book/docs/exercises/notebooks/13.21.ipynb` | derived |
| [exercises/ex_13_22_multiple_risk_models](models/exercises/ex_13_22_multiple_risk_models.py) | Portfolio that maximizes return minus the worst of several risk models (13.22.ipynb). | `book/docs/exercises/notebooks/13.22.ipynb` | derived |
| [exercises/ex_13_3_simple_portfolio](models/exercises/ex_13_3_simple_portfolio.py) | Minimum-risk portfolios and trade-off curves under short-selling rules (13.3.ipynb). | `book/docs/exercises/notebooks/13.3.ipynb` | derived |
| [exercises/ex_16_9_energy_storage](models/exercises/ex_16_9_energy_storage.py) | Charging schedule of a battery under time-varying prices (16.9.ipynb). | `book/docs/exercises/notebooks/16.9.ipynb` | derived |
| [exercises/ex_17_3_flux_balance](models/exercises/ex_17_3_flux_balance.py) | Flux balance analysis with essential genes and synthetic lethal pairs (17.3.ipynb). | `book/docs/exercises/notebooks/17.3.ipynb` | derived |
| [exercises/ex_3_20_vehicle_speed](models/exercises/ex_3_20_vehicle_speed.py) | Speed schedule of a vehicle with arrival windows and minimum fuel (3.20.ipynb). | `book/docs/exercises/notebooks/3.20.ipynb` | derived |
| [exercises/hello_world](models/exercises/hello_world.py) | Two-variable convex problem with an absolute value, a root and an exponential (hello_world.ipynb). | `book/docs/exercises/notebooks/hello_world.ipynb` | derived |
| [exercises/lasso](models/exercises/lasso.py) | Sparse recovery with ridge regression and with the LASSO (Lasso.ipynb). | `book/docs/exercises/notebooks/Lasso.ipynb` | derived |
| [exercises/sum_k_largest](models/exercises/sum_k_largest.py) | Minimum-norm solution for the sum of the k largest absolute values (sum_k_largest.ipynb). | `book/docs/exercises/notebooks/sum_k_largest.ipynb` | executed |
| [intro/control](models/intro/control.py) | Linear-quadratic control with input limits and a terminal state (control.ipynb). | `book/docs/intro/notebooks/control.ipynb` | executed |
| [intro/svm](models/intro/svm.py) | Support vector classifier with L1 regularization along a grid of weights (SVM.ipynb). | `book/docs/intro/notebooks/SVM.ipynb` | executed |
| [python_intro/cvxprob](models/python_intro/cvxprob.py) | Least squares with bounds on the variables (python_intro/notebooks/cvxprob.ipynb). | `book/docs/python_intro/notebooks/cvxprob.ipynb` | executed |
| [test](models/test.py) | Least squares with bounds on the variables, used as the installation check (test.py). | `test.py` | executed |

## Not translated

- `dcp/notebooks/DCP.ipynb`: checks the curvature of one expression, there is no optimization problem.
- `python_intro/notebooks/basics.ipynb`, `data_structures.ipynb`, `namespace.ipynb`, `numpy_example.ipynb` and
  `plotting.ipynb`: introduction to Python, without a model.
- The slides in `scipy22_slides`: they only show fragments of the models above.

## Remarks on the originals

- `DCP_analysis.ipynb`, bonus problem 1: the text minimizes the expression, which is unbounded. The code maximizes it,
  and that version is translated.
- `16.9.ipynb`: the text asks for a charging limit of 3, the code cell sets 5. Both are solved.

## License

Apache License 2.0, as the original; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
