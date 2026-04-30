"""tests/test_numerical.py"""
import numpy as np
import pytest
from mathematica_to_python.core.numerical import (
    ndsolve,
    nintegrate,
    find_root,
    fixed_point,
    interpolating_function,
    nsum,
    mathematica_range,
    table,
)


def test_ndsolve_exponential_decay():
    """y'(t) = -2y, y(0) = 1  →  y(t) = exp(-2t)"""
    t, y = ndsolve(lambda t, y: [-2 * y[0]], y0=[1.0], t_span=(0, 5))
    analytical = np.exp(-2 * t)
    np.testing.assert_allclose(y[0], analytical, rtol=1e-4)


def test_ndsolve_system_lotka_volterra():
    """Lotka-Volterra: verify solution stays positive."""
    def lv(t, z):
        x, y = z
        return [1.5 * x - x * y, -3 * y + x * y]

    t, sol = ndsolve(lv, y0=[10, 5], t_span=(0, 15))
    assert np.all(sol[0] > 0), "Prey must stay positive"
    assert np.all(sol[1] > 0), "Predator must stay positive"


def test_nintegrate_gaussian():
    """NIntegrate[Exp[-x^2], {x, 0, Inf}] = sqrt(pi)/2"""
    result, err = nintegrate(lambda x: np.exp(-x**2), 0, np.inf)
    expected = np.sqrt(np.pi) / 2
    assert abs(result - expected) < 1e-6


def test_nintegrate_polynomial():
    """NIntegrate[x^3, {x, 0, 2}] = 4"""
    result, err = nintegrate(lambda x: x**3, 0, 2)
    assert abs(result - 4.0) < 1e-10


def test_find_root_cubic():
    """FindRoot[x^3 - x - 2, {x, 1.5}] ≈ 1.5213797"""
    root = find_root(lambda x: x**3 - x - 2, x0=(1, 2), method="brentq")
    assert abs(root[0] - 1.5213797068) < 1e-7


def test_find_root_trig():
    """FindRoot[Cos[x] - x, {x, 1}]"""
    root = find_root(lambda x: np.cos(x) - x, x0=1.0)
    assert abs(np.cos(root[0]) - root[0]) < 1e-10


def test_fixed_point_cosine():
    """FixedPoint[Cos, 1.0] = Dottie number"""
    result = fixed_point(np.cos, 1.0)
    assert abs(result - 0.7390851332) < 1e-8


def test_interpolating_function_linear():
    f = interpolating_function([0, 1, 2, 3], [0, 1, 4, 9], kind="linear")
    assert abs(f(1.5) - 2.5) < 1e-6


def test_interpolating_function_cubic():
    f = interpolating_function([0, 1, 2, 3], [0, 1, 4, 9], kind="cubic")
    # Cubic through x^2 points should be nearly exact
    assert abs(f(1.5) - 2.25) < 0.1


def test_nsum_pi_squared():
    """NSum[1/n^2, {n, 1, Inf}] = pi^2/6"""
    result = nsum(lambda n: 1 / n**2, n_start=1, n_end=100_000)
    expected = np.pi**2 / 6
    assert abs(result - expected) < 1e-4


def test_mathematica_range():
    """Range[1, 5]  →  [1, 2, 3, 4, 5]"""
    result = mathematica_range(1, 5, 1)
    np.testing.assert_array_equal(result, [1, 2, 3, 4, 5])


def test_mathematica_range_step():
    result = mathematica_range(0, 1, 0.25)
    np.testing.assert_allclose(result, [0, 0.25, 0.5, 0.75, 1.0])


def test_table_2d():
    """Table[i + j, {i, 1, 2}, {j, 1, 2}]  →  [[2,3],[3,4]]"""
    result = table(lambda i, j: i + j, range(1, 3), range(1, 3))
    expected = np.array([[2, 3], [3, 4]])
    np.testing.assert_array_equal(result, expected)
