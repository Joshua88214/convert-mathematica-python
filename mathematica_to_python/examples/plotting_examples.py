"""
examples/plotting_examples.py
==============================
Side-by-side plotting examples: Mathematica → Python (Matplotlib / Plotly).

Mathematica Reference → Python Equivalent
------------------------------------------
Plot[f, {x, a, b}]                   → matplotlib: plt.plot / ax.plot
Plot3D[f, {x,a,b}, {y,c,d}]          → matplotlib: ax.plot_surface
ContourPlot[f, {x,...}, {y,...}]      → matplotlib: ax.contourf
ListPlot[data]                        → matplotlib: plt.scatter / plt.plot
ListLinePlot[data]                    → matplotlib: plt.plot
BarChart[data]                        → matplotlib: plt.bar
Histogram[data]                       → matplotlib: plt.hist / ax.hist
PieChart[data]                        → matplotlib: plt.pie
VectorPlot[{vx, vy}, ...]             → matplotlib: ax.quiver / ax.streamplot
ParametricPlot[{fx, fy}, ...]         → matplotlib: ax.plot (parametric x,y)
PolarPlot[r, {t, a, b}]               → matplotlib: polar projection
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3D projection)


# ---------------------------------------------------------------------------
# Equivalent of  Plot[f, {x, a, b}]
# ---------------------------------------------------------------------------

def plot_1d(
    funcs,
    x_range=(-5, 5),
    n_points=500,
    labels=None,
    title="Plot",
    xlabel="x",
    ylabel="y",
    show: bool = True,
):
    """
    Mathematica equivalent: Plot[{f1, f2}, {x, a, b}]

    Parameters
    ----------
    funcs  : callable or list of callables
    x_range: (x_min, x_max)

    Example
    -------
    # Mathematica: Plot[{Sin[x], Cos[x]}, {x, -Pi, Pi}]
    >>> plot_1d([np.sin, np.cos], x_range=(-np.pi, np.pi),
    ...         labels=["sin(x)", "cos(x)"], title="Trig Functions")
    """
    if callable(funcs):
        funcs = [funcs]

    x = np.linspace(*x_range, n_points)
    fig, ax = plt.subplots(figsize=(8, 4))

    for i, f in enumerate(funcs):
        label = labels[i] if labels and i < len(labels) else f"f{i+1}(x)"
        ax.plot(x, f(x), lw=2, label=label)

    ax.axhline(0, color="gray", lw=0.8)
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if show:
        plt.show()
    return fig, ax


# ---------------------------------------------------------------------------
# Equivalent of  Plot3D[f, {x, a, b}, {y, c, d}]
# ---------------------------------------------------------------------------

def plot_3d(
    f,
    x_range=(-3, 3),
    y_range=(-3, 3),
    n_points=60,
    title="Plot3D",
    cmap="viridis",
    show: bool = True,
):
    """
    Mathematica equivalent: Plot3D[f[x,y], {x,a,b}, {y,c,d}]

    Example
    -------
    # Mathematica: Plot3D[Sin[x]*Cos[y], {x,-Pi,Pi}, {y,-Pi,Pi}]
    >>> plot_3d(lambda x, y: np.sin(x)*np.cos(y),
    ...         x_range=(-np.pi, np.pi), y_range=(-np.pi, np.pi))
    """
    x = np.linspace(*x_range, n_points)
    y = np.linspace(*y_range, n_points)
    X, Y = np.meshgrid(x, y)
    Z = f(X, Y)

    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(X, Y, Z, cmap=cmap, alpha=0.9, linewidth=0)
    fig.colorbar(surf, ax=ax, shrink=0.5)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    plt.tight_layout()
    if show:
        plt.show()
    return fig, ax


# ---------------------------------------------------------------------------
# Equivalent of  ContourPlot[f, {x,...}, {y,...}]
# ---------------------------------------------------------------------------

def contour_plot(
    f,
    x_range=(-3, 3),
    y_range=(-3, 3),
    n_points=200,
    n_levels=20,
    title="ContourPlot",
    cmap="RdBu_r",
    show: bool = True,
):
    """
    Mathematica equivalent: ContourPlot[f[x,y], {x,a,b}, {y,c,d}]

    Example
    -------
    # Mathematica: ContourPlot[x^2 - y^2, {x,-2,2}, {y,-2,2}]
    >>> contour_plot(lambda x, y: x**2 - y**2)
    """
    x = np.linspace(*x_range, n_points)
    y = np.linspace(*y_range, n_points)
    X, Y = np.meshgrid(x, y)
    Z = f(X, Y)

    fig, ax = plt.subplots(figsize=(6, 5))
    cp = ax.contourf(X, Y, Z, levels=n_levels, cmap=cmap)
    ax.contour(X, Y, Z, levels=n_levels, colors="k", linewidths=0.4, alpha=0.4)
    fig.colorbar(cp, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    plt.tight_layout()
    if show:
        plt.show()
    return fig, ax


# ---------------------------------------------------------------------------
# Equivalent of  ParametricPlot[{fx, fy}, {t, t0, t1}]
# ---------------------------------------------------------------------------

def parametric_plot(
    fx,
    fy,
    t_range=(0, 2 * np.pi),
    n_points=500,
    title="ParametricPlot",
    show: bool = True,
):
    """
    Mathematica equivalent: ParametricPlot[{fx[t], fy[t]}, {t, a, b}]

    Example
    -------
    # Mathematica: ParametricPlot[{Cos[t] + Cos[7t]/2, Sin[t] + Sin[7t]/2}, {t, 0, 2Pi}]
    >>> parametric_plot(
    ...     lambda t: np.cos(t) + np.cos(7*t)/2,
    ...     lambda t: np.sin(t) + np.sin(7*t)/2,
    ... )
    """
    t = np.linspace(*t_range, n_points)
    x = fx(t)
    y = fy(t)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(x, y, lw=1.5)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if show:
        plt.show()
    return fig, ax


# ---------------------------------------------------------------------------
# Equivalent of  PolarPlot[r, {t, 0, 2Pi}]
# ---------------------------------------------------------------------------

def polar_plot(
    r_func,
    t_range=(0, 2 * np.pi),
    n_points=1000,
    title="PolarPlot",
    show: bool = True,
):
    """
    Mathematica equivalent: PolarPlot[r[t], {t, 0, 2Pi}]

    Example
    -------
    # Mathematica: PolarPlot[1 + Cos[t], {t, 0, 2Pi}]  — Cardioid
    >>> polar_plot(lambda t: 1 + np.cos(t), title="Cardioid")
    """
    t = np.linspace(*t_range, n_points)
    r = r_func(t)

    fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(6, 6))
    ax.plot(t, r, lw=2)
    ax.set_title(title, pad=20)
    plt.tight_layout()
    if show:
        plt.show()
    return fig, ax


# ---------------------------------------------------------------------------
# Equivalent of  VectorPlot[{vx, vy}, {x,...}, {y,...}]
# ---------------------------------------------------------------------------

def vector_plot(
    vx_func,
    vy_func,
    x_range=(-2, 2),
    y_range=(-2, 2),
    n_grid=20,
    title="VectorPlot",
    stream: bool = False,
    show: bool = True,
):
    """
    Mathematica equivalent: VectorPlot[{vx, vy}, {x,a,b}, {y,c,d}]

    Set stream=True for StreamPlot (Mathematica: StreamPlot).

    Example
    -------
    # Mathematica: VectorPlot[{-y, x}, {x,-2,2}, {y,-2,2}]
    >>> vector_plot(lambda x, y: -y, lambda x, y: x)
    """
    x = np.linspace(*x_range, n_grid)
    y = np.linspace(*y_range, n_grid)
    X, Y = np.meshgrid(x, y)
    U = vx_func(X, Y)
    V = vy_func(X, Y)

    fig, ax = plt.subplots(figsize=(6, 6))
    if stream:
        speed = np.sqrt(U**2 + V**2)
        ax.streamplot(X, Y, U, V, color=speed, cmap="cool", linewidth=1.5)
    else:
        ax.quiver(X, Y, U, V, np.sqrt(U**2 + V**2), cmap="cool", alpha=0.8)

    ax.set_xlim(*x_range)
    ax.set_ylim(*y_range)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    plt.tight_layout()
    if show:
        plt.show()
    return fig, ax


# ---------------------------------------------------------------------------
# Demo: run all examples in a gallery
# ---------------------------------------------------------------------------

def run_gallery(show: bool = False):
    print("Building plot gallery (show=False, no display in CI)...")

    plot_1d(
        [np.sin, np.cos],
        x_range=(-np.pi, np.pi),
        labels=["sin(x)", "cos(x)"],
        title="Trig Functions — Mathematica: Plot[{Sin[x], Cos[x]}, {x,-Pi,Pi}]",
        show=show,
    )

    plot_3d(
        lambda x, y: np.sin(x) * np.cos(y),
        x_range=(-np.pi, np.pi),
        y_range=(-np.pi, np.pi),
        title="Sin[x]*Cos[y] — Mathematica: Plot3D",
        show=show,
    )

    contour_plot(
        lambda x, y: np.exp(-(x**2 + y**2)),
        title="Gaussian — Mathematica: ContourPlot[Exp[-x^2-y^2]]",
        show=show,
    )

    parametric_plot(
        lambda t: np.cos(t) + np.cos(7 * t) / 2,
        lambda t: np.sin(t) + np.sin(7 * t) / 2,
        title="Epicycloid — Mathematica: ParametricPlot",
        show=show,
    )

    polar_plot(
        lambda t: 1 + np.cos(t),
        title="Cardioid — Mathematica: PolarPlot[1+Cos[t]]",
        show=show,
    )

    vector_plot(
        lambda x, y: -y,
        lambda x, y: x,
        title="Rotation Field — Mathematica: VectorPlot[{-y, x}]",
        show=show,
    )

    print("Gallery complete. Pass show=True to display plots.")


if __name__ == "__main__":
    run_gallery(show=False)
