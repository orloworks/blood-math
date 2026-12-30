"""Dense row-major linear algebra. Inputs are converted to real float64."""

from ._core import apply, array, matrix
import numpy as np


def cholesky(a):
    a = matrix(a, square=True)
    return apply("cholesky", a.shape, a, len(a))


def solve(a, b):
    a, b = matrix(a, square=True), array(b)
    if b.ndim == 0 or len(a) != len(b):
        raise ValueError("Incompatible right-hand side")
    return apply("solve", b.shape, a, b, len(a))


def solve_spd(a, b):
    a, b = matrix(a, square=True), array(b)
    if b.shape != (len(a),):
        raise ValueError("Expected one right-hand side")
    return apply("solve_spd", b.shape, a, b)


def inv(a):
    a = matrix(a, square=True)
    return solve(a, np.eye(len(a)))


def qr(a):
    """Reduced Householder factors Q, R."""
    a = matrix(a)
    m, n = a.shape
    k = min(m, n)
    z = apply("qr", ((m + n) * k,), a, n)
    return z[: m * k].reshape(m, k), z[m * k :].reshape(k, n)


def eigh(a):
    """Eigenvalues in increasing order and eigenvectors as columns."""
    a = matrix(a, square=True)
    n = len(a)
    z = apply("eigh", (n + n * n,), a, n)
    return z[:n], z[n:].reshape(n, n)


def svd(a, full_matrices=False):
    """Thin singular value decomposition U, s, Vh."""
    if full_matrices:
        raise ValueError("Only thin SVD is implemented")
    a = matrix(a)
    m, n = a.shape
    k = min(m, n)
    z = apply("svd", (k * (m + n + 1),), a, n)
    return z[: m * k].reshape(m, k), z[m * k : m * k + k], z[m * k + k :].reshape(k, n)


def least_squares(a, b, rcond=None):
    """Return (minimum-norm solution, numerical rank) for a vector b."""
    a, b = matrix(a), array(b)
    if b.shape != (len(a),):
        raise ValueError("Expected one right-hand side")
    if rcond is None:
        rcond = np.finfo(np.float64).eps * max(a.shape)
    n = a.shape[1]
    result = apply("least_squares", (n + 1,), a, b, n, rcond)
    return result[:n], int(result[n])


def norm(x, axis=None, keepdims=False):
    """Euclidean norm along an axis, or Frobenius norm of a whole matrix."""
    from . import _reduce

    return _reduce(x, axis, 8, 0, keepdims)
