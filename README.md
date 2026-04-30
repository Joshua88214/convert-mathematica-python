# 🔄 Mathematica → Python Conversion Toolkit

**Author:** Joshua  
**Repository:** [joshua88214/convert-mathematica-python](https://github.com/joshua88214/convert-mathematica-python)  
**Contact:** 

---

A professional, production-ready reference toolkit for translating **Wolfram Mathematica** (`.nb` / `.wl`) code into idiomatic **Python**, covering symbolic mathematics, numerical methods, linear algebra, signal processing, data visualization, and more.

> ✅ Designed for researchers, engineers, and data scientists migrating legacy Mathematica workflows into the Python ecosystem.

---

## 📦 Features

| Domain | Mathematica | Python Equivalent |
|---|---|---|
| Symbolic Math | `Integrate`, `DSolve`, `Simplify` | `sympy` |
| Numerical ODE | `NDSolve` | `scipy.integrate.solve_ivp` |
| Linear Algebra | `Eigenvalues`, `MatrixExp` | `numpy.linalg`, `scipy.linalg` |
| Statistics | `Mean`, `StandardDeviation`, `RandomVariate` | `numpy`, `scipy.stats` |
| Plotting | `Plot`, `ListPlot`, `ContourPlot` | `matplotlib`, `plotly` |
| Signal Processing | `Fourier`, `InverseFourier` | `numpy.fft`, `scipy.signal` |
| String / Pattern | `StringMatchQ`, `Cases` | `re`, list comprehensions |
| Optimization | `FindMinimum`, `NMinimize` | `scipy.optimize` |

---

## 📁 Project Structure

```
convert-mathematica-python/
├── mathematica_to_python/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── symbolic.py          # Symbolic math conversions
│   │   ├── numerical.py         # Numerical methods
│   │   ├── linear_algebra.py    # Matrix & linear algebra ops
│   │   ├── statistics.py        # Probability & statistics
│   │   ├── signal_processing.py # FFT, filters, transforms
│   │   └── optimization.py      # FindMinimum, NMinimize
│   ├── examples/
│   │   ├── __init__.py
│   │   ├── ode_examples.py
│   │   ├── plotting_examples.py
│   │   └── pattern_matching.py
│   └── utils/
│       ├── __init__.py
│       └── helpers.py
├── tests/
│   ├── test_symbolic.py
│   ├── test_numerical.py
│   ├── test_linear_algebra.py
│   └── test_signal_processing.py
├── notebooks/
│   └── conversion_walkthrough.ipynb  # Interactive Jupyter demo
├── docs/
│   └── CONVERSION_GUIDE.md
├── requirements.txt
├── setup.py
├── pyproject.toml
└── README.md
```

---

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/joshua88214/convert-mathematica-python.git
cd convert-mathematica-python
pip install -e .
```

### Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🧪 Usage Examples

### Symbolic Integration

```mathematica
(* Mathematica *)
Integrate[x^2 * Sin[x], x]
```

```python
# Python (SymPy)
from mathematica_to_python.core.symbolic import symbolic_integrate
result = symbolic_integrate("x**2 * sin(x)", "x")
print(result)  # 2*x*sin(x) + (2 - x**2)*cos(x)
```

---

### Solving an ODE

```mathematica
(* Mathematica *)
NDSolve[{y'[t] == -2 y[t], y[0] == 1}, y, {t, 0, 5}]
```

```python
# Python (SciPy)
from mathematica_to_python.core.numerical import ndsolve
t, y = ndsolve(ode=lambda t, y: [-2 * y[0]], y0=[1.0], t_span=(0, 5))
```

---

### Eigenvalues

```mathematica
(* Mathematica *)
Eigenvalues[{{1, 2}, {3, 4}}]
```

```python
# Python (NumPy)
from mathematica_to_python.core.linear_algebra import eigenvalues
vals = eigenvalues([[1, 2], [3, 4]])
```

---

### Fourier Transform

```mathematica
(* Mathematica *)
Fourier[{1, 2, 3, 4}]
```

```python
# Python (NumPy FFT)
from mathematica_to_python.core.signal_processing import fourier
result = fourier([1, 2, 3, 4])
```

---

## 🗺️ Conversion Cheat Sheet

See [`docs/CONVERSION_GUIDE.md`](docs/CONVERSION_GUIDE.md) for a full side-by-side reference of 80+ Mathematica functions mapped to their Python equivalents.

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

---

## 📓 Interactive Notebook

Launch the Jupyter notebook for a guided walkthrough:

```bash
jupyter notebook notebooks/conversion_walkthrough.ipynb
```

---

## 📌 Dependencies

| Package | Purpose |
|---|---|
| `sympy` | Symbolic mathematics |
| `numpy` | Numerical arrays & FFT |
| `scipy` | ODE solvers, optimization, signal processing |
| `matplotlib` | 2D/3D plotting |
| `plotly` | Interactive plots |
| `pandas` | Tabular data (DataSet equivalent) |
| `pytest` | Testing |

---

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss the proposed conversion logic.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
