"""
core/optimization.py
====================
Optimization conversions — Mathematica → Python (SciPy).

Mathematica Reference → Python Equivalent
------------------------------------------
FindMinimum[f, {x, x0}]          → scipy.optimize.minimize(f, x0)
FindMaximum[f, {x, x0}]          → scipy.optimize.minimize(-f, x0)
NMinimize[f, {x}]                → scipy.optimize.differential_evolution
NMaximize[f, {x}]                → scipy.optimize.differential_evolution(-f)
FindRoot[f == 0, {x, x0}]        → scipy.optimize.fsolve / brentq
LinearProgramming[c, A, b]       → scipy.optimize.linprog
"""

from __future__ import annotations
import numpy as np
from scipy import optimize
from typing import Callable, Sequence, Optional, Tuple, Union

ArrayLike = Union[Sequence[float], np.ndarray]


# ---------------------------------------------------------------------------
# FindMinimum / FindMaximum — local constrained/unconstrained
# ---------------------------------------------------------------------------

def find_minimum(
    f: Callable,
    x0: Union[float, ArrayLike],
    method: str = "L-BFGS-B",
    bounds: Optional[Sequence[Tuple[float, float]]] = None,
    constraints: Optional[list] = None,
    tol: float = 1e-10,
    jac: Optional[Callable] = None,
) -> optimize.OptimizeResult:
    """
    Mathematica equivalent: FindMinimum[f, {x, x0}]

    Parameters
    ----------
    f           : objective function f(x) → scalar
    x0          : initial guess (scalar or vector)
    method      : 'L-BFGS-B', 'SLSQP', 'Nelder-Mead', 'CG', 'Newton-CG', ...
    bounds      : [(x_min, x_max), ...]  — use with 'L-BFGS-B' or 'SLSQP'
    constraints : list of constraint dicts (for 'SLSQP')
    tol         : convergence tolerance
    jac         : gradient function (optional; enables faster convergence)

    Returns
    -------
    scipy.optimize.OptimizeResult
      .x      — solution vector
      .fun    — minimum value
      .success— bool

    Examples
    --------
    # Mathematica: FindMinimum[(x-3)^2 + (y+1)^2, {{x,0},{y,0}}]
    >>> result = find_minimum(lambda v: (v[0]-3)**2 + (v[1]+1)**2, x0=[0,0])
    >>> result.x   # [3.0, -1.0]

    # With bounds (Mathematica constraint notation)
    # FindMinimum[x^2, {x, 1}, x >= 0.5]
    >>> result = find_minimum(lambda x: x[0]**2, x0=[1], bounds=[(0.5, None)])
    """
    x0_arr = np.atleast_1d(np.array(x0, dtype=float))
    return optimize.minimize(
        f, x0_arr,
        method=method,
        bounds=bounds,
        constraints=constraints or [],
        tol=tol,
        jac=jac,
    )


def find_maximum(
    f: Callable,
    x0: Union[float, ArrayLike],
    **kwargs,
) -> optimize.OptimizeResult:
    """
    Mathematica equivalent: FindMaximum[f, {x, x0}]

    Negates f and calls find_minimum. Result .fun contains the *maximum* value.

    Example
    -------
    # Mathematica: FindMaximum[Sin[x], {x, 1}]
    >>> result = find_maximum(lambda x: np.sin(x[0]), x0=[1.0])
    >>> result.fun   # ≈ 1.0
    """
    neg_f = lambda x: -f(x)
    result = find_minimum(neg_f, x0, **kwargs)
    result.fun = -result.fun
    return result


# ---------------------------------------------------------------------------
# NMinimize — global optimization
# ---------------------------------------------------------------------------

def nminimize(
    f: Callable,
    bounds: Sequence[Tuple[float, float]],
    strategy: str = "best1bin",
    seed: Optional[int] = None,
    tol: float = 1e-10,
    maxiter: int = 1000,
    popsize: int = 15,
) -> optimize.OptimizeResult:
    """
    Mathematica equivalent: NMinimize[f, {x, y, ...}]

    Uses Differential Evolution for global minimization (no initial guess needed).

    Parameters
    ----------
    f       : objective function f(x_vector) → scalar
    bounds  : [(x_min, x_max), (y_min, y_max), ...]
    strategy: DE mutation strategy
    seed    : random seed for reproducibility

    Example
    -------
    # Mathematica: NMinimize[Sin[x] + Cos[2x], {x, -5, 5}]
    >>> result = nminimize(
    ...     lambda x: np.sin(x[0]) + np.cos(2*x[0]),
    ...     bounds=[(-5, 5)]
    ... )
    >>> result.x, result.fun
    """
    return optimize.differential_evolution(
        f,
        bounds=bounds,
        strategy=strategy,
        seed=seed,
        tol=tol,
        maxiter=maxiter,
        popsize=popsize,
    )


def nmaximize(
    f: Callable,
    bounds: Sequence[Tuple[float, float]],
    **kwargs,
) -> optimize.OptimizeResult:
    """Mathematica equivalent: NMaximize[f, {x}]"""
    result = nminimize(lambda x: -f(x), bounds, **kwargs)
    result.fun = -result.fun
    return result


# ---------------------------------------------------------------------------
# FindRoot — Mathematica: FindRoot[f == 0, {x, x0}]
# ---------------------------------------------------------------------------

def find_root_scalar(
    f: Callable[[float], float],
    bracket: Optional[Tuple[float, float]] = None,
    x0: Optional[float] = None,
    method: str = "brentq",
    tol: float = 1e-12,
) -> float:
    """
    Mathematica equivalent: FindRoot[f[x] == 0, {x, x0}]  (scalar, 1D)

    Parameters
    ----------
    f       : f(x) → scalar, must change sign over [bracket[0], bracket[1]]
    bracket : (a, b) such that f(a) and f(b) have opposite signs
    x0      : initial guess (used when bracket is None; uses Newton's method)
    method  : 'brentq' (default, bracketed), 'newton', 'secant'

    Example
    -------
    # Mathematica: FindRoot[x^3 - x - 2 == 0, {x, 1.5}]
    >>> find_root_scalar(lambda x: x**3 - x - 2, bracket=(1, 2))
    1.5213797...
    """
    if bracket is not None:
        result = optimize.root_scalar(f, bracket=bracket, method=method, xtol=tol)
    elif x0 is not None:
        result = optimize.root_scalar(f, x0=x0, method="newton", xtol=tol)
    else:
        raise ValueError("Provide either bracket=(a,b) or x0=initial_guess")

    return result.root


def find_root_system(
    f: Callable,
    x0: ArrayLike,
    tol: float = 1e-12,
) -> np.ndarray:
    """
    Mathematica equivalent: FindRoot[{f1 == 0, f2 == 0, ...}, {{x, x0}, ...}]

    Finds roots of a nonlinear system.

    Example
    -------
    # Mathematica: FindRoot[{x + y == 3, x - y == 1}, {{x, 1}, {y, 1}}]
    >>> find_root_system(lambda v: [v[0]+v[1]-3, v[0]-v[1]-1], x0=[1, 1])
    array([2., 1.])
    """
    result = optimize.fsolve(f, np.array(x0, dtype=float), full_output=False, xtol=tol)
    return result


# ---------------------------------------------------------------------------
# LinearProgramming — Mathematica: LinearProgramming[c, A, b]
# ---------------------------------------------------------------------------

def linear_programming(
    c: ArrayLike,
    A_ub: Optional[ArrayLike] = None,
    b_ub: Optional[ArrayLike] = None,
    A_eq: Optional[ArrayLike] = None,
    b_eq: Optional[ArrayLike] = None,
    bounds: Optional[Sequence[Tuple[Optional[float], Optional[float]]]] = None,
    method: str = "highs",
) -> optimize.OptimizeResult:
    """
    Mathematica equivalent: LinearProgramming[c, A, b]

    Minimizes c·x subject to:
      A_ub @ x <= b_ub   (inequality constraints)
      A_eq @ x == b_eq   (equality constraints)
      bounds on x

    Note: Mathematica's LinearProgramming uses '>=' for rows with b-sense 1.
          Negate rows accordingly to convert to '<=' for SciPy.

    Example
    -------
    # Minimize: -x - 2y
    # Subject to: x + y <= 4, x - y <= 2, x >= 0, y >= 0
    # Mathematica: LinearProgramming[{-1,-2}, {{1,1},{1,-1}}, {4,2}]
    >>> result = linear_programming(
    ...     c=[-1, -2],
    ...     A_ub=[[1, 1], [1, -1]],
    ...     b_ub=[4, 2],
    ...     bounds=[(0, None), (0, None)]
    ... )
    >>> result.x   # [1.0, 3.0]
    >>> -result.fun  # 7.0
    """
    return optimize.linprog(
        c=c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method=method,
    )


# ---------------------------------------------------------------------------
# Curve fitting — Mathematica: NonlinearModelFit / FindFit
# ---------------------------------------------------------------------------

def find_fit(
    x_data: ArrayLike,
    y_data: ArrayLike,
    model: Callable,
    p0: ArrayLike,
    bounds: Tuple = (-np.inf, np.inf),
    maxfev: int = 5000,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Mathematica equivalent: FindFit[data, model, params, x]
    and NonlinearModelFit[data, model, params, x]

    Parameters
    ----------
    x_data : independent variable data
    y_data : dependent variable data
    model  : callable model(x, *params) → predicted y
    p0     : initial parameter guess
    bounds : parameter bounds (lo, hi)

    Returns
    -------
    (optimal_params, covariance_matrix)

    Example
    -------
    # Mathematica: FindFit[data, a*Exp[-b*x], {a, b}, x]
    >>> popt, pcov = find_fit(
    ...     x_data=np.linspace(0, 3, 50),
    ...     y_data=2.5 * np.exp(-1.3 * np.linspace(0, 3, 50)) + 0.01*np.random.randn(50),
    ...     model=lambda x, a, b: a * np.exp(-b * x),
    ...     p0=[1.0, 1.0]
    ... )
    """
    popt, pcov = optimize.curve_fit(
        model,
        np.array(x_data),
        np.array(y_data),
        p0=p0,
        bounds=bounds,
        maxfev=maxfev,
    )
    return popt, pcov
