"""
core/symbolic.py
================
Symbolic mathematics conversions — Mathematica → Python (SymPy).

Mathematica Reference → Python Equivalent
------------------------------------------
Integrate[f, x]              → sympy.integrate(f, x)
D[f, x]                      → sympy.diff(f, x)
Limit[f, x -> a]             → sympy.limit(f, x, a)
Series[f, {x, 0, n}]         → sympy.series(f, x, 0, n)
Solve[eq, x]                 → sympy.solve(eq, x)
DSolve[ode, y, x]            → sympy.dsolve(ode, y(x))
Simplify[expr]               → sympy.simplify(expr)
FullSimplify[expr]           → sympy.simplify(expr, full=True)
Factor[expr]                 → sympy.factor(expr)
Expand[expr]                 → sympy.expand(expr)
Apart[expr]                  → sympy.apart(expr)
Together[expr]               → sympy.together(expr)
TrigExpand[expr]             → sympy.expand_trig(expr)
TrigSimplify[expr]           → sympy.trigsimp(expr)
PowerExpand[expr]            → sympy.powsimp(expr)
MatrixExp[A]                 → sympy.exp(A)  or scipy.linalg.expm
"""

from __future__ import annotations
import sympy as sp
from sympy import symbols, Function
from typing import Union, Optional


# ---------------------------------------------------------------------------
# Differentiation  —  Mathematica: D[f, x]
# ---------------------------------------------------------------------------

def differentiate(
    expr: Union[str, sp.Expr],
    var: str = "x",
    order: int = 1,
) -> sp.Expr:
    """
    Mathematica equivalent: D[f, {x, n}]

    Parameters
    ----------
    expr  : symbolic expression (string or SymPy Expr)
    var   : variable to differentiate with respect to
    order : differentiation order (default 1)

    Returns
    -------
    sp.Expr — derivative

    Example
    -------
    >>> differentiate("x**3 + sin(x)", "x")
    3*x**2 + cos(x)

    >>> differentiate("exp(x)*cos(x)", "x", order=2)
    -2*exp(x)*sin(x)
    """
    x = sp.Symbol(var)
    f = sp.sympify(expr) if isinstance(expr, str) else expr
    return sp.diff(f, x, order)


# ---------------------------------------------------------------------------
# Integration  —  Mathematica: Integrate[f, x] / Integrate[f, {x, a, b}]
# ---------------------------------------------------------------------------

def symbolic_integrate(
    expr: Union[str, sp.Expr],
    var: str = "x",
    lower: Optional[float] = None,
    upper: Optional[float] = None,
) -> sp.Expr:
    """
    Mathematica equivalents:
      Indefinite: Integrate[f, x]
      Definite:   Integrate[f, {x, a, b}]

    Example
    -------
    >>> symbolic_integrate("x**2 * sin(x)", "x")
    2*x*sin(x) + (2 - x**2)*cos(x)

    >>> symbolic_integrate("exp(-x**2)", "x", lower=0, upper=sp.oo)
    sqrt(pi)/2
    """
    x = sp.Symbol(var)
    f = sp.sympify(expr) if isinstance(expr, str) else expr
    if lower is not None and upper is not None:
        return sp.integrate(f, (x, lower, upper))
    return sp.integrate(f, x)


# ---------------------------------------------------------------------------
# Limits  —  Mathematica: Limit[f, x -> a]
# ---------------------------------------------------------------------------

def limit(
    expr: Union[str, sp.Expr],
    var: str = "x",
    point: Union[float, sp.Expr] = 0,
    direction: str = "+",
) -> sp.Expr:
    """
    Mathematica equivalent: Limit[f, x -> a]

    direction: '+' (right), '-' (left)

    Example
    -------
    >>> limit("sin(x)/x", "x", 0)
    1

    >>> limit("1/x", "x", 0, direction="+")
    oo
    """
    x = sp.Symbol(var)
    f = sp.sympify(expr) if isinstance(expr, str) else expr
    return sp.limit(f, x, point, direction)


# ---------------------------------------------------------------------------
# Taylor / Laurent Series  —  Mathematica: Series[f, {x, x0, n}]
# ---------------------------------------------------------------------------

def series_expansion(
    expr: Union[str, sp.Expr],
    var: str = "x",
    point: float = 0,
    order: int = 6,
) -> sp.Expr:
    """
    Mathematica equivalent: Series[f, {x, x0, n}]

    Example
    -------
    >>> series_expansion("exp(x)", "x", 0, 5)
    1 + x + x**2/2 + x**3/6 + x**4/24 + x**5/120 + O(x**6)
    """
    x = sp.Symbol(var)
    f = sp.sympify(expr) if isinstance(expr, str) else expr
    return sp.series(f, x, point, order)


# ---------------------------------------------------------------------------
# Algebraic Solver  —  Mathematica: Solve[expr == 0, x]
# ---------------------------------------------------------------------------

def solve(
    equations: Union[str, list],
    variables: Union[str, list] = "x",
) -> list:
    """
    Mathematica equivalent: Solve[{eq1, eq2, ...}, {x, y, ...}]

    Example
    -------
    >>> solve("x**2 - 5*x + 6", "x")
    [{x: 2}, {x: 3}]

    >>> solve(["x + y - 3", "x - y - 1"], ["x", "y"])
    [{x: 2, y: 1}]
    """
    if isinstance(variables, str):
        syms = [sp.Symbol(variables)]
    else:
        syms = [sp.Symbol(v) for v in variables]

    if isinstance(equations, str):
        eqs = [sp.sympify(equations)]
    else:
        eqs = [sp.sympify(e) for e in equations]

    return sp.solve(eqs, syms, dict=True)


# ---------------------------------------------------------------------------
# ODE Solver  —  Mathematica: DSolve[y'[x] == f, y, x]
# ---------------------------------------------------------------------------

def dsolve(
    ode_str: str,
    func_name: str = "y",
    var: str = "x",
) -> sp.Expr:
    """
    Mathematica equivalent: DSolve[ode, y, x]

    The ODE is provided as a SymPy-parseable string using f(x) notation.

    Example
    -------
    >>> dsolve("Derivative(1, y)(x) + 2*y(x)", "y", "x")
    Eq(y(x), C1*exp(-2*x))
    """
    x = sp.Symbol(var)
    y = Function(func_name)
    ode = sp.sympify(ode_str, locals={var: x, func_name: y(x)})
    return sp.dsolve(ode, y(x))


# ---------------------------------------------------------------------------
# Simplification  —  Mathematica: Simplify / FullSimplify / Factor / Expand
# ---------------------------------------------------------------------------

def simplify(expr: Union[str, sp.Expr]) -> sp.Expr:
    """Mathematica: Simplify[expr]"""
    f = sp.sympify(expr) if isinstance(expr, str) else expr
    return sp.simplify(f)


def factor(expr: Union[str, sp.Expr]) -> sp.Expr:
    """Mathematica: Factor[expr]"""
    f = sp.sympify(expr) if isinstance(expr, str) else expr
    return sp.factor(f)


def expand(expr: Union[str, sp.Expr]) -> sp.Expr:
    """Mathematica: Expand[expr]"""
    f = sp.sympify(expr) if isinstance(expr, str) else expr
    return sp.expand(f)


def apart(expr: Union[str, sp.Expr], var: str = "x") -> sp.Expr:
    """Mathematica: Apart[expr, x]  — partial fraction decomposition"""
    x = sp.Symbol(var)
    f = sp.sympify(expr) if isinstance(expr, str) else expr
    return sp.apart(f, x)


def together(expr: Union[str, sp.Expr]) -> sp.Expr:
    """Mathematica: Together[expr]  — combine fractions"""
    f = sp.sympify(expr) if isinstance(expr, str) else expr
    return sp.together(f)


def trig_simplify(expr: Union[str, sp.Expr]) -> sp.Expr:
    """Mathematica: TrigSimplify[expr]"""
    f = sp.sympify(expr) if isinstance(expr, str) else expr
    return sp.trigsimp(f)


def trig_expand(expr: Union[str, sp.Expr]) -> sp.Expr:
    """Mathematica: TrigExpand[expr]"""
    f = sp.sympify(expr) if isinstance(expr, str) else expr
    return sp.expand_trig(f)


# ---------------------------------------------------------------------------
# Laplace Transform  —  Mathematica: LaplaceTransform[f, t, s]
# ---------------------------------------------------------------------------

def laplace_transform(
    expr: Union[str, sp.Expr],
    t_var: str = "t",
    s_var: str = "s",
) -> sp.Expr:
    """
    Mathematica equivalent: LaplaceTransform[f[t], t, s]

    Example
    -------
    >>> laplace_transform("exp(-a*t)", "t", "s")
    (1/(a + s), -a, True)
    """
    t = sp.Symbol(t_var, positive=True)
    s = sp.Symbol(s_var)
    f = sp.sympify(expr, locals={t_var: t}) if isinstance(expr, str) else expr
    return sp.laplace_transform(f, t, s)


def inverse_laplace_transform(
    expr: Union[str, sp.Expr],
    s_var: str = "s",
    t_var: str = "t",
) -> sp.Expr:
    """
    Mathematica equivalent: InverseLaplaceTransform[F[s], s, t]
    """
    s = sp.Symbol(s_var)
    t = sp.Symbol(t_var, positive=True)
    f = sp.sympify(expr, locals={s_var: s}) if isinstance(expr, str) else expr
    return sp.inverse_laplace_transform(f, s, t)
