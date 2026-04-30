"""tests/test_linear_algebra.py"""
import numpy as np
import pytest
from mathematica_to_python.core.linear_algebra import (
    eigenvalues,
    eigenvectors,
    eigensystem,
    svd,
    cholesky,
    lu_decomposition,
    qr_decomposition,
    determinant,
    inverse,
    matrix_rank,
    null_space,
    linear_solve,
    least_squares,
    matrix_exp,
    matrix_power,
    norm,
    cross_product,
    dot_product,
    kronecker_product,
    trace,
)

A2x2 = [[1, 2], [3, 4]]
I2 = [[1, 0], [0, 1]]
sym_pos = [[4, 2], [2, 3]]  # symmetric positive definite


def test_eigenvalues_2x2():
    vals = eigenvalues(A2x2)
    expected = np.linalg.eigvals(A2x2)
    np.testing.assert_allclose(sorted(vals.real), sorted(expected.real), atol=1e-10)


def test_eigenvectors_shape():
    vecs = eigenvectors(A2x2)
    assert vecs.shape == (2, 2)


def test_determinant():
    det = determinant(A2x2)
    assert abs(det - (-2.0)) < 1e-10


def test_inverse():
    inv = inverse(A2x2)
    product = np.array(A2x2) @ inv
    np.testing.assert_allclose(product, np.eye(2), atol=1e-12)


def test_inverse_identity():
    inv = inverse(I2)
    np.testing.assert_allclose(inv, np.eye(2), atol=1e-12)


def test_matrix_rank_full():
    assert matrix_rank(A2x2) == 2


def test_matrix_rank_singular():
    assert matrix_rank([[1, 2], [2, 4]]) == 1


def test_null_space_singular():
    ns = null_space([[1, 2], [2, 4]])
    assert ns.shape[1] == 1  # one-dimensional null space


def test_svd():
    U, s, Vh = svd(A2x2)
    reconstructed = U @ np.diag(s) @ Vh
    np.testing.assert_allclose(reconstructed, A2x2, atol=1e-12)


def test_cholesky():
    L = cholesky(sym_pos)
    np.testing.assert_allclose(L @ L.T, sym_pos, atol=1e-12)


def test_lu():
    P, L, U = lu_decomposition(A2x2)
    np.testing.assert_allclose(P @ L @ U, A2x2, atol=1e-12)


def test_qr():
    Q, R = qr_decomposition(A2x2)
    np.testing.assert_allclose(Q @ R, A2x2, atol=1e-12)


def test_linear_solve():
    A = [[2, 1], [5, 7]]
    b = [11, 13]
    x = linear_solve(A, b)
    np.testing.assert_allclose(np.array(A) @ x, b, atol=1e-10)


def test_matrix_exp_identity():
    """exp(0) = I"""
    result = matrix_exp([[0, 0], [0, 0]])
    np.testing.assert_allclose(result, np.eye(2), atol=1e-12)


def test_matrix_power():
    result = matrix_power(A2x2, 0)
    np.testing.assert_allclose(result, np.eye(2), atol=1e-12)

    result2 = matrix_power(A2x2, 2)
    expected = np.array(A2x2) @ np.array(A2x2)
    np.testing.assert_allclose(result2, expected, atol=1e-10)


def test_norm_euclidean():
    v = [3, 4]
    assert abs(norm(v) - 5.0) < 1e-12


def test_norm_l1():
    v = [1, 2, 3]
    assert abs(norm(v, order=1) - 6.0) < 1e-12


def test_cross_product():
    u = [1, 0, 0]
    v = [0, 1, 0]
    result = cross_product(u, v)
    np.testing.assert_array_equal(result, [0, 0, 1])


def test_dot_product_vectors():
    result = dot_product([1, 2, 3], [4, 5, 6])
    assert abs(result - 32.0) < 1e-12


def test_kronecker_product():
    A = [[1, 0], [0, 1]]
    B = [[1, 2], [3, 4]]
    result = kronecker_product(A, B)
    expected = np.kron(A, B)
    np.testing.assert_array_equal(result, expected)


def test_trace():
    assert abs(trace(A2x2) - 5.0) < 1e-12
