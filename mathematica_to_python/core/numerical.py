"""
core/numerical.py
=================
Numerical methods conversions — Mathematica → Python (SciPy / NumPy).

Mathematica Reference → Python Equivalent
------------------------------------------
NDSolve[{ode, ic}, y, {t, t0, t1}]   → scipy.integrate.solve_ivp
NIntegrate[f, {x, a, b}]             → scipy.integrate.quad
FindRoot[f == 0, {x, x0}]            → scipy.optimize.brentq / fsolve
NMinimize[f, x]                       → scipy.optimize.minimize
FixedPoint[f, x0]                     → manual iteration
NSum[f, {n, n0, inf}]                 → scipy.special / manual summation
InterpolatingFunction                 → scipy.interpolate
"""

from __future__ import annotations
import numpy as np
from scipy import integrate, optimize, interpolate
from typing import Callable, Sequence, Optional, Tuple, Union


# ---------------------------------------------------------------------------
# NDSolve  —  Numerically solve ODEs/systems
# ---------------------------------------------------------------------------

def ndsolve(
    ode: Callable,
    y0: Sequence[float],
    t_span: Tuple[float, float],
    t_eval: Optional[np.ndarray] = None,
    method: str = "RK45",
    rtol: float = 1e-6,
    atol: float = 1e-9,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Mathematica equivalent: NDSolve[{y'[t] == f[t, y], y[0] == y0}, y, {t, t0, t1}]

    Parameters
    ----------
    ode     : callable f(t, y) → dy/dt  (list of derivatives for systems)
    y0      : initial conditions
    t_span  : (t_start, t_end)
    t_eval  : optional evaluation times
    method  : integration method ('RK45', 'DOP853', 'BDF', 'Radau', 'LSODA')
    rtol    : relative tolerance
    atol    : absolute tolerance

    Returns
    -------
    t : time points (ndarray)
    y : solution array, shape (n_vars, n_points)

    Examples
    --------
    # Mathematica: NDSolve[{y'[t] == -2 y[t], y[0] == 1}, y, {t, 0, 5}]
    >>> t, y = ndsolve(lambda t, y: [-2 * y[0]], y0=[1.0], t_span=(0, 5))

    # Lotka-Volterra predator-prey system
    >>> def lv(t, z):
    ...     x, y = z
    ...     return [1.5*x - x*y, -3*y + x*y]
    >>> t, sol = ndsolve(lv, y0=[10, 5], t_span=(0, 15))
    """
    if t_eval is None:
        t_eval = np.linspace(t_span[0], t_span[1], 500)

    sol = integrate.solve_ivp(
        fun=ode,
        t_span=t_span,
        y0=y0,
        t_eval=t_eval,
        method=method,
        rtol=rtol,
        atol=atol,
        dense_output=True,
    )

    if not sol.success:
        raise RuntimeError(f"NDSolve failed: {sol.message}")

    return sol.t, sol.y


# ---------------------------------------------------------------------------
# NIntegrate  —  Numerical definite integration
# ---------------------------------------------------------------------------

def nintegrate(
    f: Callable[[float], float],
    lower: float,
    upper: float,
    tol: float = 1.49e-8,
    limit: int = 50,
) -> Tuple[float, float]:
    """
    Mathematica equivalent: NIntegrate[f[x], {x, a, b}]

    Returns
    -------
    (result, error_estimate)

    Example
    -------
    # Mathematica: NIntegrate[Exp[-x^2], {x, 0, Infinity}]
    >>> result, err = nintegrate(lambda x: np.exp(-x**2), 0, np.inf)
    >>> print(result)  # ≈ 0.8862 (= sqrt(pi)/2)
    """
    result, error = integrate.quad(f, lower, upper, epsabs=tol, limit=limit)
    return result, error


def nintegrate_2d(
    f: Callable,
    x_lower: float,
    x_upper: float,
    y_lower: Callable,
    y_upper: Callable,
) -> Tuple[float, float]:
    """
    Mathematica equivalent: NIntegrate[f[x, y], {x, a, b}, {y, c, d}]

    Example
    -------
    # Mathematica: NIntegrate[x*y, {x, 0, 1}, {y, 0, 1}]
    >>> result, err = nintegrate_2d(lambda y, x: x * y, 0, 1, lambda x: 0, lambda x: 1)
    """
    result, error = integrate.dblquad(f, x_lower, x_upper, y_lower, y_upper)
    return result, error


# ---------------------------------------------------------------------------
# FindRoot  —  Numerically find zeros/roots
# ---------------------------------------------------------------------------

def find_root(
    f: Callable[[float], float],
    x0: Union[float, Sequence[float]],
    method: str = "hybr",
    tol: float = 1e-10,
) -> np.ndarray:
    """
    Mathematica equivalent: FindRoot[f[x] == 0, {x, x0}]

    For a bracketed 1D root, pass x0 as (a, b) to use Brent's method.
    For multi-dimensional systems, pass a vector x0.

    Examples
    --------
    # Mathematica: FindRoot[Cos[x] == x, {x, 1}]
    >>> root = find_root(lambda x: np.cos(x) - x, x0=1.0)
    >>> print(root)  # [0.7390851...]

    # Bracketed root
    >>> root = find_root(lambda x: x**3 - x - 2, x0=(1, 2), method="brentq")
    """
    if method == "brentq" and hasattr(x0, "__len__") and len(x0) == 2:
        return np.array([optimize.brentq(f, x0[0], x0[1], xtol=tol)])

    result = optimize.fsolve(f, x0, full_output=False, xtol=tol)
    return np.atleast_1d(result)


# ---------------------------------------------------------------------------
# FixedPoint  —  Iterate until convergence
# ---------------------------------------------------------------------------

def fixed_point(
    f: Callable,
    x0: float,
    tol: float = 1e-10,
    max_iter: int = 1000,
) -> float:
    """
    Mathematica equivalent: FixedPoint[f, x0]

    Iterates x_{n+1} = f(x_n) until |x_{n+1} - x_n| < tol.

    Example
    -------
    # Mathematica: FixedPoint[Cos, 1.0]
    >>> result = fixed_point(np.cos, 1.0)
    >>> print(result)  # Dottie number ≈ 0.7390851332
    """
    x = x0
    for _ in range(max_iter):
        x_new = f(x)
        if abs(x_new - x) < tol:
            return x_new
        x = x_new
    raise RuntimeError(f"FixedPoint did not converge after {max_iter} iterations")


# ---------------------------------------------------------------------------
# InterpolatingFunction  —  Construct interpolant from data
# ---------------------------------------------------------------------------

def interpolating_function(
    x_data: Sequence[float],
    y_data: Sequence[float],
    kind: str = "cubic",
):
    """
    Mathematica equivalent: Interpolation[{{x1,y1}, {x2,y2}, ...}]

    Returns a callable interpolant f(x).

    Parameters
    ----------
    x_data : array of x values
    y_data : array of y values
    kind   : 'linear', 'quadratic', 'cubic', 'nearest'

    Example
    -------
    >>> f = interpolating_function([0, 1, 2, 3], [0, 1, 4, 9])
    >>> f(1.5)  # ≈ 2.25
    """
    return interpolate.interp1d(x_data, y_data, kind=kind, fill_value="extrapolate")


# ---------------------------------------------------------------------------
# NSum  —  Numerical infinite series summation
# ---------------------------------------------------------------------------

def nsum(
    f: Callable[[int], float],
    n_start: int = 0,
    n_end: int = 10_000,
) -> float:
    """
    Mathematica equivalent: NSum[f[n], {n, n_start, Infinity}]

    Truncates at n_end (check for convergence by increasing n_end).

    Example
    -------
    # Mathematica: NSum[1/n^2, {n, 1, Infinity}]  → pi^2/6
    >>> result = nsum(lambda n: 1/n**2, n_start=1)
    >>> print(result)  # ≈ 1.6449 ≈ pi^2/6
    """
    return sum(f(n) for n in range(n_start, n_end + 1))


# ---------------------------------------------------------------------------
# Range / Table helpers
# ---------------------------------------------------------------------------

def mathematica_range(start: float, stop: float, step: float = 1.0) -> np.ndarray:
    """
    Mathematica equivalent: Range[start, stop, step]

    Note: Mathematica Range is inclusive on both ends.

    Example
    -------
    # Mathematica: Range[1, 10, 2]
    >>> mathematica_range(1, 10, 2)
    array([1, 3, 5, 7, 9])
    """
    return np.arange(start, stop + step * 0.5, step)


def table(f: Callable, *ranges) -> np.ndarray:
    """
    Mathematica equivalent: Table[f[i, j, ...], {i, ...}, {j, ...}]

    Example
    -------
    # Mathematica: Table[i^2 + j, {i, 1, 3}, {j, 1, 3}]
    >>> table(lambda i, j: i**2 + j, range(1,4), range(1,4))
    """
    import itertools
    indices = list(itertools.product(*ranges))
    results = [f(*idx) for idx in indices]
    shape = tuple(len(r) for r in ranges)
    return np.array(results).reshape(shape)
