"""
Homework 6 - Exercise 8.8: Space Garbage

Orbit of a ball bearing around a heavy steel rod in zero gravity.

The rod (mass M, length L) lies along the z-axis, centred on the origin, and
does not move. The ball bearing moves in the xy-plane through the rod's
mid-point.

Second-order equations of motion, with r = sqrt(x^2 + y^2):

    d^2x/dt^2 = -G M x / ( r^2 sqrt(r^2 + L^2/4) )
    d^2y/dt^2 = -G M y / ( r^2 sqrt(r^2 + L^2/4) )

Introducing the velocities vx = dx/dt and vy = dy/dt turns these into four
first-order equations:

    dx/dt  = vx
    dy/dt  = vy
    dvx/dt = -G M x / ( r^2 sqrt(r^2 + L^2/4) )
    dvy/dt = -G M y / ( r^2 sqrt(r^2 + L^2/4) )

These are solved with the fourth-order Runge-Kutta (RK4) method.

With no arguments this runs the original exercise: G = 1, M = 10, L = 2,
starting at (x, y) = (1, 0) with velocity (0, 1), solved from t = 0 to t = 10.

Plots are saved in the results/ folder next to this file.

Examples:
    uv run main.py
    uv run main.py --rod-mass 20 --initial-vy 2
    uv run main.py --end-time 30 --output long_orbit.png
    uv run main.py --help
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

RESULTS_FOLDER = Path(__file__).parent / "results"


# ---------------------------------------------------------------------------
# Equations of motion
# ---------------------------------------------------------------------------
def derivatives(state, gravitational_constant, rod_mass, rod_length):
    """
    Right-hand side of the four first-order equations.

    state = [x, y, vx, vy]
    returns [dx/dt, dy/dt, dvx/dt, dvy/dt]
    """
    x, y, vx, vy = state

    r = np.sqrt(x**2 + y**2)
    acceleration_factor = (
        -gravitational_constant * rod_mass / (r**2 * np.sqrt(r**2 + 0.25 * rod_length**2))
    )

    x_acceleration = acceleration_factor * x
    y_acceleration = acceleration_factor * y

    return np.array([vx, vy, x_acceleration, y_acceleration])


def rk4_step(state, step_size, gravitational_constant, rod_mass, rod_length):
    """
    Advance `state` by one time step using fourth-order Runge-Kutta.

    The force does not depend on time, so no time argument is needed.
    """
    k1 = step_size * derivatives(state, gravitational_constant, rod_mass, rod_length)
    k2 = step_size * derivatives(state + 0.5 * k1, gravitational_constant, rod_mass, rod_length)
    k3 = step_size * derivatives(state + 0.5 * k2, gravitational_constant, rod_mass, rod_length)
    k4 = step_size * derivatives(state + k3, gravitational_constant, rod_mass, rod_length)
    return state + (k1 + 2 * k2 + 2 * k3 + k4) / 6


# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------
def solve_orbit(initial_state, gravitational_constant, rod_mass, rod_length, end_time, num_steps):
    """
    Solve the orbit from t = 0 to t = end_time in `num_steps` equal steps.

    initial_state = [x, y, vx, vy] at t = 0
    Returns an array with one row [x, y, vx, vy] per time step, including t = 0.
    """
    step_size = end_time / num_steps

    states = np.zeros((num_steps + 1, 4))
    states[0] = initial_state

    for step in range(num_steps):
        states[step + 1] = rk4_step(
            states[step], step_size, gravitational_constant, rod_mass, rod_length
        )

    return states


# ---------------------------------------------------------------------------
# Plot y against x
# ---------------------------------------------------------------------------
def plot_orbit(states, rod_mass, rod_length, end_time, output_path):
    """Plot the orbit (y against x) and save it to `output_path`."""
    x_positions = states[:, 0]
    y_positions = states[:, 1]

    plt.figure(figsize=(6, 6))
    plt.plot(x_positions, y_positions, color="#257de0", linewidth=1.5, label="Ball bearing orbit")
    plt.plot(0, 0, "o", color="#333333", markersize=8, label="Rod (seen end-on)")
    plt.plot(x_positions[0], y_positions[0], "o", color="#257de0", markersize=8,
             markeredgecolor="white", label="Start, t = 0")

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"Orbit around a rod (M = {rod_mass:g}, L = {rod_length:g}), t = 0 to {end_time:g}")
    plt.axis("equal")
    plt.grid(color="#e7e7e7", linewidth=0.8)
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Simulate a ball bearing orbiting a heavy rod in zero gravity.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Physics
    parser.add_argument("--gravitational-constant", type=float, default=1.0,
                        help="gravitational constant G (1.0 means units where G = 1)")

    # Rod
    parser.add_argument("--rod-mass", type=float, default=10.0, help="mass of the rod, M")
    parser.add_argument("--rod-length", type=float, default=2.0, help="length of the rod, L")

    # Initial conditions of the ball bearing
    parser.add_argument("--initial-x", type=float, default=1.0, help="starting x position")
    parser.add_argument("--initial-y", type=float, default=0.0, help="starting y position")
    parser.add_argument("--initial-vx", type=float, default=0.0, help="starting velocity in x")
    parser.add_argument("--initial-vy", type=float, default=1.0, help="starting velocity in y")

    # Time
    parser.add_argument("--end-time", type=float, default=10.0, help="solve from t = 0 to this time")
    parser.add_argument("--num-steps", type=int, default=10_000, help="number of RK4 steps")

    # Output
    parser.add_argument("--output", default="rod_orbit.png", help="file name for the plot, saved in results/")

    return parser.parse_args()


def main():
    args = parse_arguments()

    initial_state = [args.initial_x, args.initial_y, args.initial_vx, args.initial_vy]

    states = solve_orbit(
        initial_state,
        gravitational_constant=args.gravitational_constant,
        rod_mass=args.rod_mass,
        rod_length=args.rod_length,
        end_time=args.end_time,
        num_steps=args.num_steps,
    )

    RESULTS_FOLDER.mkdir(exist_ok=True)
    output_path = RESULTS_FOLDER / args.output

    plot_orbit(
        states,
        rod_mass=args.rod_mass,
        rod_length=args.rod_length,
        end_time=args.end_time,
        output_path=output_path,
    )

    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    main()