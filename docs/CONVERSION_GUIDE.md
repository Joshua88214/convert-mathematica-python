# Mathematica → Python Conversion Guide

**Author:** Joshua | **Repo:** joshua88214/convert-mathematica-python

A comprehensive, side-by-side reference of 100+ Mathematica functions and their Python equivalents.

---

## Table of Contents

1. [Arithmetic & Constants](#arithmetic--constants)
2. [Symbolic Mathematics](#symbolic-mathematics)
3. [Calculus](#calculus)
4. [Differential Equations](#differential-equations)
5. [Linear Algebra](#linear-algebra)
6. [Statistics & Probability](#statistics--probability)
7. [Signal Processing](#signal-processing)
8. [Optimization](#optimization)
9. [List / Array Operations](#list--array-operations)
10. [Functional Programming](#functional-programming)
11. [String Operations](#string-operations)
12. [Plotting & Visualization](#plotting--visualization)
13. [I/O & Data](#io--data)
14. [Control Flow](#control-flow)

---

## Arithmetic & Constants

| Mathematica | Python |
|---|---|
| `Pi` | `math.pi` / `numpy.pi` / `sympy.pi` |
| `E` | `math.e` / `numpy.e` / `sympy.E` |
| `Infinity` | `math.inf` / `numpy.inf` / `sympy.oo` |
| `I` (imaginary) | `1j` / `sympy.I` |
| `Sqrt[x]` | `math.sqrt(x)` / `numpy.sqrt(x)` / `sympy.sqrt(x)` |
| `Abs[x]` | `abs(x)` / `numpy.abs(x)` |
| `Mod[a, b]` | `a % b` |
| `Floor[x]` | `math.floor(x)` / `numpy.floor(x)` |
| `Ceiling[x]` | `math.ceil(x)` / `numpy.ceil(x)` |
| `Round[x]` | `round(x)` / `numpy.round(x)` |
| `Sign[x]` | `numpy.sign(x)` |
| `GCD[a,b]` | `math.gcd(a, b)` |
| `LCM[a,b]` | `math.lcm(a, b)` |
| `Factorial[n]` | `math.factorial(n)` / `scipy.special.factorial(n)` |
| `Binomial[n,k]` | `math.comb(n, k)` / `scipy.special.comb(n, k)` |
| `N[expr]` | `float(sympy_expr)` |
| `N[expr, digits]` | `sympy.N(expr, digits)` |

---

## Symbolic Mathematics

| Mathematica | Python (SymPy) |
|---|---|
| `x` (symbolic) | `x = sympy.Symbol('x')` |
| `{x, y, z}` | `x, y, z = sympy.symbols('x y z')` |
| `Assuming[x > 0, ...]` | `sympy.Symbol('x', positive=True)` |
| `Simplify[expr]` | `sympy.simplify(expr)` |
| `FullSimplify[expr]` | `sympy.simplify(expr)` |
| `Expand[expr]` | `sympy.expand(expr)` |
| `Factor[expr]` | `sympy.factor(expr)` |
| `Together[expr]` | `sympy.together(expr)` |
| `Apart[expr, x]` | `sympy.apart(expr, x)` |
| `Cancel[expr]` | `sympy.cancel(expr)` |
| `PowerExpand[expr]` | `sympy.powsimp(expr)` |
| `TrigSimplify[expr]` | `sympy.trigsimp(expr)` |
| `TrigExpand[expr]` | `sympy.expand_trig(expr)` |
| `ExpToTrig[expr]` | `sympy.rewrite(expr, sympy.sin)` |
| `TrigToExp[expr]` | `sympy.rewrite(expr, sympy.exp)` |
| `ComplexExpand[expr]` | `sympy.expand_complex(expr)` |
| `Collect[expr, x]` | `sympy.collect(expr, x)` |
| `Numerator[expr]` | `sympy.fraction(expr)[0]` |
| `Denominator[expr]` | `sympy.fraction(expr)[1]` |
| `Coefficient[expr, x, n]` | `expr.coeff(x, n)` |
| `Exponent[expr, x]` | `sympy.degree(expr, x)` |
| `Variables[expr]` | `expr.free_symbols` |

---

## Calculus

| Mathematica | Python (SymPy / SciPy) |
|---|---|
| `D[f, x]` | `sympy.diff(f, x)` |
| `D[f, {x, n}]` | `sympy.diff(f, x, n)` |
| `D[f, x, y]` | `sympy.diff(f, x, y)` |
| `Integrate[f, x]` | `sympy.integrate(f, x)` |
| `Integrate[f, {x,a,b}]` | `sympy.integrate(f, (x, a, b))` |
| `NIntegrate[f, {x,a,b}]` | `scipy.integrate.quad(f, a, b)` |
| `NIntegrate[f, {x,a,b},{y,c,d}]` | `scipy.integrate.dblquad(f, a, b, c, d)` |
| `Limit[f, x -> a]` | `sympy.limit(f, x, a)` |
| `Limit[f, x -> a, Dir -> -1]` | `sympy.limit(f, x, a, '-')` |
| `Series[f, {x,x0,n}]` | `sympy.series(f, x, x0, n)` |
| `Normal[series]` | `series.removeO()` |
| `LaplaceTransform[f,t,s]` | `sympy.laplace_transform(f, t, s)` |
| `InverseLaplaceTransform[F,s,t]` | `sympy.inverse_laplace_transform(F, s, t)` |
| `FourierTransform[f,t,w]` | `sympy.fourier_transform(f, t, w)` |
| `Grad[f, {x,y,z}]` | `[sympy.diff(f,x), sympy.diff(f,y), sympy.diff(f,z)]` |
| `Div[{fx,fy}, {x,y}]` | `sympy.diff(fx,x) + sympy.diff(fy,y)` |

---

## Differential Equations

| Mathematica | Python |
|---|---|
| `DSolve[y'[x]==f, y, x]` | `sympy.dsolve(ode, y(x))` |
| `DSolve[{ode, y[0]==1}, y, x]` | `sympy.dsolve(ode, y(x), ics={y(0): 1})` |
| `NDSolve[{ode, ic}, y, {t,0,T}]` | `scipy.integrate.solve_ivp(f, [0,T], y0)` |
| Stiff ODE (Mathematica: BDF) | `solve_ivp(..., method='Radau')` |
| `ParametricNDSolveValue[...]` | `scipy.integrate.solve_ivp` (rerun per param) |

**ODE method mapping:**

| Mathematica Method | SciPy method= |
|---|---|
| `"ExplicitRungeKutta"` | `"RK45"` |
| `"ImplicitRungeKutta"` | `"Radau"` |
| `"StiffnessSwitching"` | `"LSODA"` |
| `"BDF"` | `"BDF"` |

---

## Linear Algebra

| Mathematica | Python (NumPy / SciPy) |
|---|---|
| `{{a,b},{c,d}}` | `numpy.array([[a,b],[c,d]])` |
| `IdentityMatrix[n]` | `numpy.eye(n)` |
| `DiagonalMatrix[v]` | `numpy.diag(v)` |
| `Transpose[A]` | `A.T` / `numpy.transpose(A)` |
| `Dot[A,B]` / `A.B` | `A @ B` / `numpy.dot(A,B)` |
| `Det[A]` | `numpy.linalg.det(A)` |
| `Inverse[A]` | `numpy.linalg.inv(A)` |
| `Tr[A]` | `numpy.trace(A)` |
| `Norm[v]` | `numpy.linalg.norm(v)` |
| `Norm[v, p]` | `numpy.linalg.norm(v, ord=p)` |
| `Eigenvalues[A]` | `numpy.linalg.eigvals(A)` |
| `Eigenvectors[A]` | `numpy.linalg.eig(A)[1]` |
| `Eigensystem[A]` | `numpy.linalg.eig(A)` |
| `SingularValueDecomposition[A]` | `numpy.linalg.svd(A)` |
| `CholeskyDecomposition[A]` | `numpy.linalg.cholesky(A)` |
| `QRDecomposition[A]` | `numpy.linalg.qr(A)` |
| `LUDecomposition[A]` | `scipy.linalg.lu(A)` |
| `MatrixRank[A]` | `numpy.linalg.matrix_rank(A)` |
| `NullSpace[A]` | `scipy.linalg.null_space(A)` |
| `RowReduce[A]` | `sympy.Matrix(A).rref()` |
| `LinearSolve[A,b]` | `numpy.linalg.solve(A,b)` |
| `LeastSquares[A,b]` | `numpy.linalg.lstsq(A,b)` |
| `MatrixExp[A]` | `scipy.linalg.expm(A)` |
| `MatrixLog[A]` | `scipy.linalg.logm(A)` |
| `MatrixPower[A,n]` | `numpy.linalg.matrix_power(A,n)` |
| `Cross[u,v]` | `numpy.cross(u,v)` |
| `KroneckerProduct[A,B]` | `numpy.kron(A,B)` |
| `Outer[Times, u, v]` | `numpy.outer(u,v)` |

---

## Statistics & Probability

| Mathematica | Python |
|---|---|
| `Mean[data]` | `numpy.mean(data)` |
| `Median[data]` | `numpy.median(data)` |
| `Variance[data]` | `numpy.var(data, ddof=1)` |
| `StandardDeviation[data]` | `numpy.std(data, ddof=1)` |
| `Skewness[data]` | `scipy.stats.skew(data)` |
| `Kurtosis[data]` | `scipy.stats.kurtosis(data) + 3` |
| `Quantile[data,q]` | `numpy.quantile(data, q)` |
| `Quartiles[data]` | `numpy.quantile(data, [0.25, 0.5, 0.75])` |
| `MovingAverage[data,r]` | `numpy.convolve(data, numpy.ones(r)/r, 'valid')` |
| `Covariance[data]` | `numpy.cov(data.T, ddof=1)` |
| `Correlation[data]` | `numpy.corrcoef(data.T)` |
| `NormalDistribution[μ,σ]` | `scipy.stats.norm(loc=μ, scale=σ)` |
| `UniformDistribution[{a,b}]` | `scipy.stats.uniform(loc=a, scale=b-a)` |
| `ExponentialDistribution[λ]` | `scipy.stats.expon(scale=1/λ)` |
| `PoissonDistribution[μ]` | `scipy.stats.poisson(μ)` |
| `BinomialDistribution[n,p]` | `scipy.stats.binom(n, p)` |
| `PDF[dist, x]` | `dist.pdf(x)` |
| `CDF[dist, x]` | `dist.cdf(x)` |
| `RandomVariate[dist, n]` | `dist.rvs(size=n)` |
| `TTest[data]` | `scipy.stats.ttest_1samp(data, 0)` |
| `KolmogorovSmirnovTest[data]` | `scipy.stats.kstest(data, 'norm')` |
| `PearsonCorrelationTest[x,y]` | `scipy.stats.pearsonr(x, y)` |

---

## Signal Processing

| Mathematica | Python |
|---|---|
| `Fourier[data]` | `numpy.fft.fft(data) / sqrt(n)` |
| `InverseFourier[data]` | `numpy.fft.ifft(data) * sqrt(n)` |
| `ListConvolve[ker,data]` | `numpy.convolve(data, ker)` |
| `LowpassFilter[data,fc]` | `scipy.signal.butter` + `filtfilt` (btype='low') |
| `HighpassFilter[data,fc]` | `scipy.signal.butter` + `filtfilt` (btype='high') |
| `BandpassFilter[data,{f1,f2}]` | `scipy.signal.butter` + `filtfilt` (btype='band') |
| `Periodogram[data]` | `scipy.signal.periodogram(data)` |
| `SpectrogramArray[data]` | `scipy.signal.spectrogram(data)` |
| `PeakDetect[data]` | `scipy.signal.find_peaks(data)` |
| `Autocorrelation[data]` | `scipy.signal.correlate(data, data)` |
| `DiscreteWaveletTransform[data]` | `pywt.wavedec(data, 'db4')` |

---

## Optimization

| Mathematica | Python |
|---|---|
| `FindMinimum[f, {x,x0}]` | `scipy.optimize.minimize(f, x0)` |
| `FindMaximum[f, {x,x0}]` | `scipy.optimize.minimize(lambda x: -f(x), x0)` |
| `NMinimize[f, {x}]` | `scipy.optimize.differential_evolution(f, bounds)` |
| `NMaximize[f, {x}]` | `scipy.optimize.differential_evolution(-f, bounds)` |
| `FindRoot[f==0, {x,x0}]` | `scipy.optimize.fsolve(f, x0)` |
| `FindRoot[f==0, {x,{a,b}}]` | `scipy.optimize.brentq(f, a, b)` |
| `LinearProgramming[c,A,b]` | `scipy.optimize.linprog(c, A_ub=A, b_ub=b)` |
| `FindFit[data, model, p, x]` | `scipy.optimize.curve_fit(model, x, y, p0)` |
| `NonlinearModelFit[...]` | `scipy.optimize.curve_fit(...)` |

---

## List / Array Operations

| Mathematica | Python |
|---|---|
| `{1, 2, 3}` | `[1, 2, 3]` / `numpy.array([1,2,3])` |
| `Range[n]` | `list(range(1, n+1))` / `numpy.arange(1, n+1)` |
| `Range[a, b, step]` | `numpy.arange(a, b+step/2, step)` |
| `Length[list]` | `len(lst)` |
| `First[list]` | `lst[0]` |
| `Last[list]` | `lst[-1]` |
| `Rest[list]` | `lst[1:]` |
| `Most[list]` | `lst[:-1]` |
| `Take[list, n]` | `lst[:n]` |
| `Drop[list, n]` | `lst[n:]` |
| `list[[2;;5]]` | `lst[1:5]` (0-indexed) |
| `Append[list, x]` | `lst.append(x)` / `lst + [x]` |
| `Prepend[list, x]` | `[x] + lst` |
| `Join[A, B]` | `A + B` / `numpy.concatenate([A,B])` |
| `Flatten[list]` | `list(itertools.chain.from_iterable(lst))` |
| `Transpose[list]` | `list(zip(*lst))` |
| `Reverse[list]` | `lst[::-1]` / `reversed(lst)` |
| `Sort[list]` | `sorted(lst)` |
| `Union[list]` | `sorted(set(lst))` |
| `Intersection[A,B]` | `sorted(set(A) & set(B))` |
| `Complement[A,B]` | `sorted(set(A) - set(B))` |
| `Position[lst, val]` | `[i for i,v in enumerate(lst) if v==val]` |
| `Count[lst, val]` | `lst.count(val)` |
| `Total[list]` | `sum(lst)` / `numpy.sum(lst)` |
| `Max[list]` | `max(lst)` / `numpy.max(lst)` |
| `Min[list]` | `min(lst)` / `numpy.min(lst)` |
| `Tally[list]` | `collections.Counter(lst)` |
| `DeleteDuplicates[list]` | `list(dict.fromkeys(lst))` |
| `ConstantArray[v, n]` | `[v]*n` / `numpy.full(n, v)` |
| `Table[f[i], {i,1,n}]` | `[f(i) for i in range(1, n+1)]` |
| `Array[f, n]` | `[f(i) for i in range(1, n+1)]` |

---

## Functional Programming

| Mathematica | Python |
|---|---|
| `f /@ list` (Map) | `[f(x) for x in lst]` / `list(map(f, lst))` |
| `f @@ list` (Apply) | `f(*lst)` |
| `Select[list, crit]` | `[x for x in lst if crit(x)]` |
| `Nest[f, x, n]` | `functools.reduce(lambda acc, _: f(acc), range(n), x)` |
| `NestList[f, x, n]` | `list(itertools.accumulate([x]*n, lambda a,_: f(a)))` |
| `Fold[f, x0, list]` | `functools.reduce(f, lst, x0)` |
| `FoldList[f, x0, list]` | `list(itertools.accumulate([x0]+lst, f))` |
| `Function[x, body]` | `lambda x: body` |
| `#` (slot) | First lambda arg |
| `# + 1 &` | `lambda x: x + 1` |
| `FixedPoint[f, x]` | Manual loop until `abs(f(x)-x) < tol` |
| `Composition[f,g]` | `lambda x: f(g(x))` |
| `Curry` | `functools.partial` |

---

## String Operations

| Mathematica | Python |
|---|---|
| `StringLength[s]` | `len(s)` |
| `StringJoin[s1,s2]` | `s1 + s2` |
| `StringTake[s, n]` | `s[:n]` |
| `StringDrop[s, n]` | `s[n:]` |
| `StringReverse[s]` | `s[::-1]` |
| `ToUpperCase[s]` | `s.upper()` |
| `ToLowerCase[s]` | `s.lower()` |
| `StringMatchQ[s, pat]` | `bool(re.fullmatch(pat, s))` |
| `StringContainsQ[s, sub]` | `sub in s` |
| `StringCases[s, pat]` | `re.findall(pat, s)` |
| `StringReplace[s, rules]` | `re.sub(pat, repl, s)` |
| `StringSplit[s]` | `s.split()` |
| `StringSplit[s, d]` | `s.split(d)` / `re.split(d, s)` |
| `StringTrim[s]` | `s.strip()` |
| `Characters[s]` | `list(s)` |
| `CharacterCode[c]` | `ord(c)` |
| `FromCharacterCode[n]` | `chr(n)` |
| `ToString[x]` | `str(x)` |
| `ToExpression[s]` | `eval(s)` (use carefully) |
| `NumberForm[x, n]` | `f"{x:.nf}"` |
| `ScientificForm[x]` | `f"{x:.6e}"` |

---

## Plotting & Visualization

| Mathematica | Python (Matplotlib) |
|---|---|
| `Plot[f, {x,a,b}]` | `plt.plot(x, f(x))` |
| `Plot[{f,g}, ...]` | Multiple `plt.plot(...)` calls |
| `Plot3D[f, {x,...},{y,...}]` | `ax.plot_surface(X, Y, Z)` |
| `ContourPlot[f, ...]` | `ax.contourf(X, Y, Z)` |
| `ListPlot[data]` | `plt.scatter(x, y)` |
| `ListLinePlot[data]` | `plt.plot(x, y)` |
| `BarChart[data]` | `plt.bar(x, y)` |
| `Histogram[data]` | `plt.hist(data)` |
| `PieChart[data]` | `plt.pie(data)` |
| `ParametricPlot[{fx,fy},...]` | `plt.plot(fx(t), fy(t))` |
| `PolarPlot[r, {t,...}]` | `ax = plt.subplot(polar=True); ax.plot(t, r)` |
| `VectorPlot[{vx,vy},...]` | `ax.quiver(X, Y, U, V)` |
| `StreamPlot[{vx,vy},...]` | `ax.streamplot(X, Y, U, V)` |
| `MatrixPlot[A]` | `plt.imshow(A)` |
| `ArrayPlot[A]` | `plt.imshow(A, cmap='gray')` |
| `Graphics[...]` | Matplotlib patches / patches |
| `Show[g1, g2]` | Overlaying on same `ax` |
| `PlotLabel -> "..."` | `plt.title("...")` |
| `AxesLabel -> {x, y}` | `plt.xlabel / plt.ylabel` |
| `PlotLegends -> ...` | `plt.legend(...)` |
| `PlotRange -> {{x0,x1},{y0,y1}}` | `plt.xlim / plt.ylim` |
| `ImageSize -> n` | `plt.figure(figsize=(n/96, n/96))` |
| `Export["file.png", plot]` | `plt.savefig("file.png")` |

---

## I/O & Data

| Mathematica | Python |
|---|---|
| `Import["file.csv"]` | `pandas.read_csv("file.csv")` |
| `Import["file.xlsx"]` | `pandas.read_excel("file.xlsx")` |
| `Import["file.json"]` | `json.load(open("file.json"))` |
| `Export["file.csv", data]` | `df.to_csv("file.csv")` |
| `Print[x]` | `print(x)` |
| `InputForm[x]` | `repr(x)` |
| `TeXForm[expr]` | `sympy.latex(expr)` |
| `MathMLForm[expr]` | `sympy.mathml(expr)` |

---

## Control Flow

| Mathematica | Python |
|---|---|
| `If[cond, t, f]` | `t if cond else f` |
| `Which[c1,v1, c2,v2]` | `if/elif/else` chain |
| `Switch[x, p1,v1, ...]` | `match x:` (Python 3.10+) |
| `Do[body, {i,1,n}]` | `for i in range(1, n+1): body` |
| `While[cond, body]` | `while cond: body` |
| `For[init, cond, incr, body]` | `for` / `while` loop |
| `Break[]` | `break` |
| `Continue[]` | `continue` |
| `Return[x]` | `return x` |
| `Throw[x]` / `Catch[...]` | `raise` / `try/except` |
| `Module[{vars}, body]` | Function with local scope |
| `Block[{vars}, body]` | `with` block / function scope |
| `CompoundExpression[a,b]` | `a; b` (sequential statements) |

---

## Key Differences & Gotchas

### Indexing
- **Mathematica** is **1-indexed**: `list[[1]]` = first element
- **Python** is **0-indexed**: `list[0]` = first element

### Ranges
- **Mathematica** `Range[1, 5]` = `{1, 2, 3, 4, 5}` (inclusive both ends)
- **Python** `range(1, 5)` = `[1, 2, 3, 4]` (exclusive upper bound)
- Use `numpy.arange(1, 6)` or `mathematica_range(1, 5)` from this toolkit

### Matrix multiplication
- **Mathematica**: `A.B` or `Dot[A, B]`
- **Python**: `A @ B` (NOT `A * B`, which is element-wise in NumPy)

### Fourier normalization
- **Mathematica**: Uses `1/sqrt(n)` normalization by default
- **NumPy**: `numpy.fft.fft` is unnormalized; divide by `sqrt(n)` to match

### Variance
- **Mathematica** `Variance` uses **sample variance** (ddof=1)
- **NumPy** `numpy.var` defaults to **population** (ddof=0); use `ddof=1`

### Symbolic vs Numeric
- Mathematica blends symbolic and numeric seamlessly
- Python requires explicit choice: **SymPy** for symbolic, **NumPy/SciPy** for numeric
