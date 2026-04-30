"""
examples/ode_examples.py
========================
Side-by-side ODE examples: Mathematica → Python.

Each function includes the original Mathematica code as a comment block,
followed by the equivalent Python implementation.
"""

import numpy as np
import matplotlib.pyplot as plt
from mathematica_to_python.core.numerical import ndsolve
from mathematica_to_python.core.symbolic import dsolve, symbolic_integrate
import sympy as sp


# ---------------------------------------------------------------------------
# Example 1: Simple exponential decay
# ---------------------------------------------------------------------------

def example_exponential_decay(plot: bool = False):
    """
    Mathematica:
        DSolve[{y'[t] == -2 y[t], y[0] == 1}, y, t]
        NDSolve[{y'[t] == -2 y[t], y[0] == 1}, y, {t, 0, 5}]

    Analytical solution: y(t) = e^(-2t)
    """
    print("=" * 60)
    print("Example 1: Exponential Decay   y'(t) = -2y,  y(0)=1")
    print("=" * 60)

    # Symbolic solution
    t, C1 = sp.symbols("t C1")
    y = sp.Function("y")
    ode = y(t).diff(t) + 2 * y(t)
    sol = sp.dsolve(ode, y(t), ics={y(0): 1})
    print(f"Symbolic solution: {sol}")

    # Numerical solution
    t_arr, y_arr = ndsolve(
        ode=lambda t, y: [-2 * y[0]],
        y0=[1.0],
        t_span=(0, 5),
    )

    print(f"Numerical y(0)   = {y_arr[0, 0]:.6f}  (expected 1.0)")
    print(f"Numerical y(2.5) ≈ {np.interp(2.5, t_arr, y_arr[0]):.6f}")
    print(f"Analytical y(2.5) = {np.exp(-5.0):.6f}")

    if plot:
        plt.figure(figsize=(8, 4))
        plt.plot(t_arr, y_arr[0], label="NDSolve (Python)", lw=2)
        plt.plot(t_arr, np.exp(-2 * t_arr), "--", label="Analytical", lw=2)
        plt.title("Exponential Decay: y'(t) = -2y")
        plt.xlabel("t")
        plt.ylabel("y(t)")
        plt.legend()
        plt.tight_layout()
        plt.show()

    return t_arr, y_arr


# ---------------------------------------------------------------------------
# Example 2: Lotka–Volterra predator-prey system
# ---------------------------------------------------------------------------

def example_lotka_volterra(
    alpha=1.5, beta=1.0, delta=3.0, gamma=1.0,
    x0=10.0, y0=5.0,
    t_end=15.0,
    plot: bool = False,
):
    """
    Mathematica:
        alpha = 1.5; beta = 1; delta = 3; gamma = 1;
        NDSolve[{
            x'[t] == alpha*x[t] - beta*x[t]*y[t],
            y'[t] == -delta*y[t] + gamma*x[t]*y[t],
            x[0] == 10, y[0] == 5
        }, {x, y}, {t, 0, 15}]
    """
    print("\n" + "=" * 60)
    print("Example 2: Lotka–Volterra System")
    print("=" * 60)

    def lv(t, z):
        x, y = z
        return [
            alpha * x - beta * x * y,
            -delta * y + gamma * x * y,
        ]

    t_arr, sol = ndsolve(lv, y0=[x0, y0], t_span=(0, t_end))

    print(f"Prey   at t=0: {sol[0, 0]:.2f}, at t={t_end}: {sol[0, -1]:.2f}")
    print(f"Pred.  at t=0: {sol[1, 0]:.2f}, at t={t_end}: {sol[1, -1]:.2f}")

    if plot:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(t_arr, sol[0], label="Prey (x)", lw=2)
        axes[0].plot(t_arr, sol[1], label="Predator (y)", lw=2)
        axes[0].set_title("Lotka–Volterra: Population vs Time")
        axes[0].set_xlabel("t")
        axes[0].legend()

        axes[1].plot(sol[0], sol[1], lw=2, color="purple")
        axes[1].set_title("Phase Portrait")
        axes[1].set_xlabel("Prey (x)")
        axes[1].set_ylabel("Predator (y)")

        plt.tight_layout()
        plt.show()

    return t_arr, sol


# ---------------------------------------------------------------------------
# Example 3: Van der Pol oscillator (stiff ODE)
# ---------------------------------------------------------------------------

def example_van_der_pol(mu: float = 10.0, plot: bool = False):
    """
    Mathematica:
        mu = 10;
        NDSolve[{
            x''[t] == mu*(1 - x[t]^2)*x'[t] - x[t],
            x[0] == 2, x'[0] == 0
        }, x, {t, 0, 30}, Method -> "StiffnessSwitching"]

    Converted to first-order system:
        x1' = x2
        x2' = mu*(1 - x1^2)*x2 - x1
    """
    print("\n" + "=" * 60)
    print(f"Example 3: Van der Pol Oscillator (mu={mu})")
    print("=" * 60)

    def vdp(t, z):
        x1, x2 = z
        return [x2, mu * (1 - x1**2) * x2 - x1]

    # Use 'Radau' for stiff problems (like Mathematica's StiffnessSwitching)
    t_arr, sol = ndsolve(vdp, y0=[2.0, 0.0], t_span=(0, 30), method="Radau")

    print(f"x(0)   = {sol[0, 0]:.4f}  (expected 2.0)")
    print(f"x(30)  ≈ {sol[0, -1]:.4f}")
    print(f"x'(0)  = {sol[1, 0]:.4f}  (expected 0.0)")

    if plot:
        plt.figure(figsize=(10, 4))
        plt.plot(t_arr, sol[0], lw=1.5, label="x(t)")
        plt.title(f"Van der Pol Oscillator  (μ = {mu})")
        plt.xlabel("t")
        plt.ylabel("x(t)")
        plt.legend()
        plt.tight_layout()
        plt.show()

    return t_arr, sol


# ---------------------------------------------------------------------------
# Example 4: Pendulum (nonlinear)
# ---------------------------------------------------------------------------

def example_pendulum(theta0: float = np.pi / 4, omega0: float = 0.0, plot: bool = False):
    """
    Mathematica:
        g = 9.81; L = 1.0;
        NDSolve[{
            theta''[t] == -(g/L)*Sin[theta[t]],
            theta[0] == Pi/4, theta'[0] == 0
        }, theta, {t, 0, 10}]
    """
    g, L = 9.81, 1.0

    def pendulum(t, z):
        theta, omega = z
        return [omega, -(g / L) * np.sin(theta)]

    t_arr, sol = ndsolve(pendulum, y0=[theta0, omega0], t_span=(0, 10))

    print("\n" + "=" * 60)
    print("Example 4: Nonlinear Pendulum")
    print("=" * 60)
    print(f"θ(0)  = {np.degrees(sol[0, 0]):.1f}°")
    print(f"θ(5)  ≈ {np.degrees(sol[0][np.searchsorted(t_arr, 5)]):.1f}°")

    if plot:
        plt.figure(figsize=(8, 4))
        plt.plot(t_arr, np.degrees(sol[0]), lw=2)
        plt.title("Nonlinear Pendulum: θ(t)")
        plt.xlabel("t (s)")
        plt.ylabel("θ (degrees)")
        plt.tight_layout()
        plt.show()

    return t_arr, sol


if __name__ == "__main__":
    example_exponential_decay(plot=False)
    example_lotka_volterra(plot=False)
    example_van_der_pol(plot=False)
    example_pendulum(plot=False)
    print("\nAll ODE examples ran successfully.")
