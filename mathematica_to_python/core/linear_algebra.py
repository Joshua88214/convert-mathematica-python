"""
core/linear_algebra.py
======================
Linear algebra conversions — Mathematica → Python (NumPy / SciPy).

Mathematica Reference → Python Equivalent
------------------------------------------
Eigenvalues[A]            → numpy.linalg.eigvals(A)
Eigenvectors[A]           → numpy.linalg.eig(A)[1]
Eigensystem[A]            → numpy.linalg.eig(A)
Det[A]                    → numpy.linalg.det(A)
Inverse[A]                → numpy.linalg.inv(A)
Transpose[A]              → numpy.transpose(A)  /  A.T
MatrixRank[A]             → numpy.linalg.matrix_rank(A)
NullSpace[A]              → scipy.linalg.null_space(A)
RowReduce[A]              → sympy.Matrix(A).rref()
LinearSolve[A, b]         → numpy.linalg.solve(A, b)
LeastSquares[A, b]        → numpy.linalg.lstsq(A, b)
SingularValueDecomposition→ numpy.linalg.svd(A)
CholeskyDecomposition[A]  → numpy.linalg.cholesky(A)
MatrixExp[A]              → scipy.linalg.expm(A)
MatrixPower[A, n]         → numpy.linalg.matrix_power(A, n)
Norm[v]                   → numpy.linalg.norm(v)
Cross[u, v]               → numpy.cross(u, v)
Dot[A, B]                 → numpy.dot(A, B)  /  A @ B
KroneckerProduct[A, B]    → numpy.kron(A, B)
Tr[A]                     → numpy.trace(A)
"""

from __future__ import annotations
import numpy as np
from scipy import linalg
import sympy as sp
from typing import Sequence, Tuple, Union

ArrayLike = Union[Sequence, np.ndarray]


# ---------------------------------------------------------------------------
# Basic matrix constructors
# ---------------------------------------------------------------------------

def identity_matrix(n: int) -> np.ndarray:
    """Mathematica: IdentityMatrix[n]"""
    return np.eye(n)


def diagonal_matrix(diag: ArrayLike) -> np.ndarray:
    """Mathematica: DiagonalMatrix[{d1, d2, ...}]"""
    return np.diag(diag)


def zero_matrix(rows: int, cols: int) -> np.ndarray:
    """Mathematica: ConstantArray[0, {m, n}]"""
    return np.zeros((rows, cols))


def ones_matrix(rows: int, cols: int) -> np.ndarray:
    """Mathematica: ConstantArray[1, {m, n}]"""
    return np.ones((rows, cols))


# ---------------------------------------------------------------------------
# Eigenvalues / Eigenvectors  —  Mathematica: Eigenvalues / Eigenvectors
# ---------------------------------------------------------------------------

def eigenvalues(A: ArrayLike) -> np.ndarray:
    """
    Mathematica equivalent: Eigenvalues[A]

    Example
    -------
    >>> eigenvalues([[1, 2], [3, 4]])
    array([-0.37228132,  5.37228132])
    """
    return np.linalg.eigvals(np.array(A, dtype=float))


def eigenvectors(A: ArrayLike) -> np.ndarray:
    """
    Mathematica equivalent: Eigenvectors[A]

    Returns columns as eigenvectors (matches SciPy convention).
    Note: Mathematica returns rows; transpose if needed.
    """
    _, vecs = np.linalg.eig(np.array(A, dtype=float))
    return vecs


def eigensystem(A: ArrayLike) -> Tuple[np.ndarray, np.ndarray]:
    """
    Mathematica equivalent: Eigensystem[A]

    Returns
    -------
    (eigenvalues, eigenvectors_as_columns)
    """
    vals, vecs = np.linalg.eig(np.array(A, dtype=float))
    return vals, vecs


# ---------------------------------------------------------------------------
# Matrix decompositions
# ---------------------------------------------------------------------------

def svd(A: ArrayLike, full_matrices: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Mathematica equivalent: SingularValueDecomposition[A]

    Returns
    -------
    (U, singular_values, Vh)  where A ≈ U @ diag(s) @ Vh
    """
    return np.linalg.svd(np.array(A, dtype=float), full_matrices=full_matrices)


def cholesky(A: ArrayLike) -> np.ndarray:
    """
    Mathematica equivalent: CholeskyDecomposition[A]

    Returns lower triangular L such that A = L @ L.T
    """
    return np.linalg.cholesky(np.array(A, dtype=float))


def lu_decomposition(A: ArrayLike) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Mathematica equivalent: LUDecomposition[A]

    Returns (P, L, U) such that A = P @ L @ U
    """
    return linalg.lu(np.array(A, dtype=float))


def qr_decomposition(A: ArrayLike) -> Tuple[np.ndarray, np.ndarray]:
    """
    Mathematica equivalent: QRDecomposition[A]

    Returns (Q, R)
    """
    return np.linalg.qr(np.array(A, dtype=float))


# ---------------------------------------------------------------------------
# Matrix operations
# ---------------------------------------------------------------------------

def determinant(A: ArrayLike) -> float:
    """Mathematica: Det[A]"""
    return np.linalg.det(np.array(A, dtype=float))


def inverse(A: ArrayLike) -> np.ndarray:
    """Mathematica: Inverse[A]"""
    return np.linalg.inv(np.array(A, dtype=float))


def matrix_rank(A: ArrayLike) -> int:
    """Mathematica: MatrixRank[A]"""
    return np.linalg.matrix_rank(np.array(A, dtype=float))


def null_space(A: ArrayLike, tol: float = 1e-10) -> np.ndarray:
    """
    Mathematica equivalent: NullSpace[A]

    Returns an orthonormal basis for the null space of A.
    """
    return linalg.null_space(np.array(A, dtype=float), rcond=tol)


def row_reduce(A: ArrayLike) -> Tuple[sp.Matrix, tuple]:
    """
    Mathematica equivalent: RowReduce[A]  (Reduced Row Echelon Form)

    Returns
    -------
    (rref_matrix, pivot_columns)
    """
    M = sp.Matrix(A)
    return M.rref()


def linear_solve(A: ArrayLike, b: ArrayLike) -> np.ndarray:
    """
    Mathematica equivalent: LinearSolve[A, b]

    Solves A x = b exactly (A must be square and non-singular).
    """
    return np.linalg.solve(np.array(A, dtype=float), np.array(b, dtype=float))


def least_squares(A: ArrayLike, b: ArrayLike) -> Tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """
    Mathematica equivalent: LeastSquares[A, b]

    Returns (solution, residuals, rank, singular_values)
    """
    return np.linalg.lstsq(np.array(A, dtype=float), np.array(b, dtype=float), rcond=None)


# ---------------------------------------------------------------------------
# Matrix functions
# ---------------------------------------------------------------------------

def matrix_exp(A: ArrayLike) -> np.ndarray:
    """
    Mathematica equivalent: MatrixExp[A]

    Computes e^A (matrix exponential, NOT element-wise).
    """
    return linalg.expm(np.array(A, dtype=float))


def matrix_power(A: ArrayLike, n: int) -> np.ndarray:
    """Mathematica: MatrixPower[A, n]"""
    return np.linalg.matrix_power(np.array(A, dtype=float), n)


def matrix_log(A: ArrayLike) -> np.ndarray:
    """Mathematica: MatrixLog[A]"""
    return linalg.logm(np.array(A, dtype=float))


# ---------------------------------------------------------------------------
# Vector operations
# ---------------------------------------------------------------------------

def norm(v: ArrayLike, order: Union[int, float, None] = None) -> float:
    """
    Mathematica equivalent: Norm[v, p]

    order: None → Frobenius/Euclidean, 1 → L1, np.inf → L∞
    """
    return np.linalg.norm(np.array(v, dtype=float), ord=order)


def cross_product(u: ArrayLike, v: ArrayLike) -> np.ndarray:
    """Mathematica: Cross[u, v]"""
    return np.cross(np.array(u), np.array(v))


def dot_product(A: ArrayLike, B: ArrayLike) -> np.ndarray:
    """Mathematica: Dot[A, B]  /  A.B"""
    return np.dot(np.array(A), np.array(B))


def kronecker_product(A: ArrayLike, B: ArrayLike) -> np.ndarray:
    """Mathematica: KroneckerProduct[A, B]"""
    return np.kron(np.array(A), np.array(B))


def trace(A: ArrayLike) -> float:
    """Mathematica: Tr[A]"""
    return np.trace(np.array(A, dtype=float))
