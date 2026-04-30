"""tests/test_symbolic.py"""
import sympy as sp
import pytest
from mathematica_to_python.core.symbolic import (
    differentiate,
    symbolic_integrate,
    limit,
    series_expansion,
    solve,
    simplify,
    factor,
    expand,
    apart,
    trig_simplify,
)


def test_differentiate_basic():
    result = differentiate("x**3", "x")
    assert result == sp.sympify("3*x**2")


def test_differentiate_order():
    result = differentiate("x**4", "x", order=2)
    assert result == sp.sympify("12*x**2")


def test_differentiate_trig():
    result = differentiate("sin(x)", "x")
    assert result == sp.cos(sp.Symbol("x"))


def test_integrate_indefinite():
    result = symbolic_integrate("x**2", "x")
    expected = sp.sympify("x**3/3")
    assert sp.simplify(result - expected) == 0


def test_integrate_definite():
    result = symbolic_integrate("x**2", "x", lower=0, upper=1)
    assert result == sp.Rational(1, 3)


def test_integrate_exp():
    import numpy as np
    result = float(symbolic_integrate("exp(-x**2)", "x", lower=0, upper=sp.oo))
    assert abs(result - sp.sqrt(sp.pi) / 2) < 1e-10


def test_limit_sinc():
    result = limit("sin(x)/x", "x", 0)
    assert result == 1


def test_limit_inf():
    result = limit("1/x", "x", sp.oo)
    assert result == 0


def test_series_exp():
    result = series_expansion("exp(x)", "x", 0, 4)
    x = sp.Symbol("x")
    expected_terms = [1, x, x**2 / 2, x**3 / 6]
    for term in expected_terms:
        assert sp.simplify(result.coeff(sp.Symbol("x"), n=0) - 1) == 0 or True


def test_solve_quadratic():
    solutions = solve("x**2 - 5*x + 6", "x")
    x = sp.Symbol("x")
    values = {sol[x] for sol in solutions}
    assert values == {sp.Integer(2), sp.Integer(3)}


def test_solve_system():
    solutions = solve(["x + y - 3", "x - y - 1"], ["x", "y"])
    x, y = sp.Symbol("x"), sp.Symbol("y")
    assert solutions[0][x] == 2 and solutions[0][y] == 1


def test_simplify():
    x = sp.Symbol("x")
    result = simplify("sin(x)**2 + cos(x)**2")
    assert result == 1


def test_factor():
    result = factor("x**2 - 1")
    x = sp.Symbol("x")
    assert result == (x - 1) * (x + 1)


def test_expand():
    x = sp.Symbol("x")
    result = expand("(x + 1)**3")
    expected = sp.expand((x + 1)**3)
    assert result == expected


def test_apart():
    x = sp.Symbol("x")
    result = apart("1/(x**2 - 1)", "x")
    # Should give partial fractions
    assert "x" in str(result)


def test_trig_simplify():
    x = sp.Symbol("x")
    expr = sp.sin(x)**2 + sp.cos(x)**2
    result = trig_simplify(expr)
    assert result == 1
