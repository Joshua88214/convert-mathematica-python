"""
core/statistics.py
==================
Statistics & probability conversions — Mathematica → Python (NumPy / SciPy).

Mathematica Reference → Python Equivalent
------------------------------------------
Mean[data]                    → numpy.mean(data)
Median[data]                  → numpy.median(data)
Variance[data]                → numpy.var(data, ddof=1)
StandardDeviation[data]       → numpy.std(data, ddof=1)
Skewness[data]                → scipy.stats.skew(data)
Kurtosis[data]                → scipy.stats.kurtosis(data)
Quantile[data, q]             → numpy.quantile(data, q)
Total[data]                   → numpy.sum(data)
Max[data]                     → numpy.max(data)
Min[data]                     → numpy.min(data)
RandomVariate[dist, n]        → scipy.stats.<dist>.rvs(size=n)
PDF[NormalDistribution[mu,s], x] → scipy.stats.norm.pdf(x, mu, s)
CDF[dist, x]                  → scipy.stats.<dist>.cdf(x)
PearsonCorrelationTest        → scipy.stats.pearsonr
SpearmanRankTest              → scipy.stats.spearmanr
Histogram[data]               → matplotlib / numpy.histogram
"""

from __future__ import annotations
import numpy as np
from scipy import stats
from typing import Sequence, Optional, Tuple, Union

ArrayLike = Union[Sequence[float], np.ndarray]


# ---------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------

def mean(data: ArrayLike) -> float:
    """Mathematica: Mean[data]"""
    return float(np.mean(data))


def median(data: ArrayLike) -> float:
    """Mathematica: Median[data]"""
    return float(np.median(data))


def variance(data: ArrayLike, population: bool = False) -> float:
    """
    Mathematica equivalent: Variance[data]

    Mathematica uses sample variance (ddof=1) by default.
    Set population=True for population variance (ddof=0).
    """
    return float(np.var(data, ddof=0 if population else 1))


def standard_deviation(data: ArrayLike, population: bool = False) -> float:
    """Mathematica: StandardDeviation[data]"""
    return float(np.std(data, ddof=0 if population else 1))


def skewness(data: ArrayLike) -> float:
    """Mathematica: Skewness[data]"""
    return float(stats.skew(data))


def kurtosis(data: ArrayLike) -> float:
    """
    Mathematica equivalent: Kurtosis[data]

    Mathematica returns the excess kurtosis + 3 (non-excess).
    SciPy returns excess kurtosis. We add 3 to match Mathematica.
    """
    return float(stats.kurtosis(data)) + 3.0


def quantile(data: ArrayLike, q: Union[float, Sequence[float]]) -> np.ndarray:
    """
    Mathematica equivalent: Quantile[data, q]

    Example
    -------
    >>> quantile([1,2,3,4,5], 0.25)  # First quartile
    """
    return np.quantile(data, q)


def geometric_mean(data: ArrayLike) -> float:
    """Mathematica: GeometricMean[data]"""
    return float(stats.gmean(data))


def harmonic_mean(data: ArrayLike) -> float:
    """Mathematica: HarmonicMean[data]"""
    return float(stats.hmean(data))


def moving_average(data: ArrayLike, window: int) -> np.ndarray:
    """
    Mathematica equivalent: MovingAverage[data, r]

    Uses simple uniform window (same as Mathematica default).
    """
    arr = np.array(data, dtype=float)
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")


# ---------------------------------------------------------------------------
# Distributions — RandomVariate / PDF / CDF
# ---------------------------------------------------------------------------

class NormalDistribution:
    """
    Mathematica: NormalDistribution[mu, sigma]

    Usage
    -----
    dist = NormalDistribution(0, 1)
    dist.pdf(1.5)
    dist.cdf(1.96)
    dist.random_variate(100)
    """

    def __init__(self, mu: float = 0.0, sigma: float = 1.0):
        self.mu = mu
        self.sigma = sigma
        self._dist = stats.norm(loc=mu, scale=sigma)

    def pdf(self, x: Union[float, ArrayLike]) -> np.ndarray:
        """Mathematica: PDF[NormalDistribution[mu, sigma], x]"""
        return self._dist.pdf(x)

    def cdf(self, x: Union[float, ArrayLike]) -> np.ndarray:
        """Mathematica: CDF[NormalDistribution[mu, sigma], x]"""
        return self._dist.cdf(x)

    def random_variate(self, n: int = 1, seed: Optional[int] = None) -> np.ndarray:
        """Mathematica: RandomVariate[NormalDistribution[mu, sigma], n]"""
        rng = np.random.default_rng(seed)
        return rng.normal(self.mu, self.sigma, n)

    def mean(self) -> float:
        return self._dist.mean()

    def variance(self) -> float:
        return self._dist.var()


class UniformDistribution:
    """Mathematica: UniformDistribution[{a, b}]"""

    def __init__(self, a: float = 0.0, b: float = 1.0):
        self.a = a
        self.b = b
        self._dist = stats.uniform(loc=a, scale=b - a)

    def pdf(self, x: Union[float, ArrayLike]) -> np.ndarray:
        return self._dist.pdf(x)

    def cdf(self, x: Union[float, ArrayLike]) -> np.ndarray:
        return self._dist.cdf(x)

    def random_variate(self, n: int = 1, seed: Optional[int] = None) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.uniform(self.a, self.b, n)


class ExponentialDistribution:
    """Mathematica: ExponentialDistribution[lambda]"""

    def __init__(self, lam: float = 1.0):
        self.lam = lam
        self._dist = stats.expon(scale=1.0 / lam)

    def pdf(self, x: Union[float, ArrayLike]) -> np.ndarray:
        return self._dist.pdf(x)

    def cdf(self, x: Union[float, ArrayLike]) -> np.ndarray:
        return self._dist.cdf(x)

    def random_variate(self, n: int = 1, seed: Optional[int] = None) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.exponential(1.0 / self.lam, n)


class PoissonDistribution:
    """Mathematica: PoissonDistribution[mu]"""

    def __init__(self, mu: float = 1.0):
        self.mu = mu
        self._dist = stats.poisson(mu)

    def pmf(self, k: Union[int, ArrayLike]) -> np.ndarray:
        """Mathematica: PDF[PoissonDistribution[mu], k]"""
        return self._dist.pmf(k)

    def cdf(self, k: Union[int, ArrayLike]) -> np.ndarray:
        return self._dist.cdf(k)

    def random_variate(self, n: int = 1, seed: Optional[int] = None) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.poisson(self.mu, n)


# ---------------------------------------------------------------------------
# Hypothesis tests
# ---------------------------------------------------------------------------

def pearson_correlation_test(x: ArrayLike, y: ArrayLike) -> Tuple[float, float]:
    """
    Mathematica equivalent: PearsonCorrelationTest[{x, y}]

    Returns
    -------
    (correlation_coefficient, p_value)
    """
    return stats.pearsonr(x, y)


def spearman_rank_test(x: ArrayLike, y: ArrayLike) -> Tuple[float, float]:
    """
    Mathematica equivalent: SpearmanRankTest[{x, y}]

    Returns
    -------
    (rho, p_value)
    """
    result = stats.spearmanr(x, y)
    return result.statistic, result.pvalue


def student_t_test(
    x: ArrayLike,
    y: Optional[ArrayLike] = None,
    popmean: float = 0.0,
) -> Tuple[float, float]:
    """
    Mathematica equivalent: TTest[data] or TTest[{x, y}]

    One-sample (y=None) or two-sample test.

    Returns (t_statistic, p_value)
    """
    if y is None:
        return stats.ttest_1samp(x, popmean)
    return stats.ttest_ind(x, y)


def ks_test(data: ArrayLike, dist: str = "norm") -> Tuple[float, float]:
    """
    Mathematica equivalent: KolmogorovSmirnovTest[data, dist]

    Returns (statistic, p_value)
    """
    return stats.kstest(data, dist)


# ---------------------------------------------------------------------------
# Covariance / correlation matrices
# ---------------------------------------------------------------------------

def covariance_matrix(data: ArrayLike) -> np.ndarray:
    """
    Mathematica equivalent: Covariance[data]

    data: shape (n_observations, n_variables)
    Returns the sample covariance matrix.
    """
    return np.cov(np.array(data).T, ddof=1)


def correlation_matrix(data: ArrayLike) -> np.ndarray:
    """
    Mathematica equivalent: Correlation[data]

    Returns the Pearson correlation matrix.
    """
    return np.corrcoef(np.array(data).T)
