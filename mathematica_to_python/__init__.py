"""
mathematica_to_python
=====================
Professional toolkit for converting Wolfram Mathematica code to idiomatic Python.

Modules
-------
core.symbolic         - Symbolic mathematics (SymPy)
core.numerical        - Numerical ODE/PDE solvers (SciPy)
core.linear_algebra   - Matrix operations (NumPy / SciPy)
core.statistics       - Probability & statistics
core.signal_processing- FFT, filters, and transforms
core.optimization     - Minimization and root-finding

Author : Joshua <>
License: MIT
"""

__version__ = "1.0.0"
__author__ = "Joshua"
__email__ = ""

from mathematica_to_python.core import (
    symbolic,
    numerical,
    linear_algebra,
    statistics,
    signal_processing,
    optimization,
)

__all__ = [
    "symbolic",
    "numerical",
    "linear_algebra",
    "statistics",
    "signal_processing",
    "optimization",
]
