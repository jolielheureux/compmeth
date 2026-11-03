"""
Monte Carlo photon through a slab (HW5 Part 1)

This sends a photon into a slab of electrons and follows it as it bounces
around until it either makes it out the far side (transmitted) or comes back
out the side it started on (reflected). Each step the photon goes a random
distance (exponential, with the mean free path as the average), then scatters
in a random direction. Since I only care about how far it gets through the
slab, I just track x and mu = cos(angle with the slab direction).

It prints whether the photon got through or bounced back, and makes an
animation of its path.

Inputs (if you don't set them it just uses the hw values):
    --sigma    cross section in cm^2      (default 6.652e-25, Thomson)
    --n_e      electron density per cm^3  (default 1e20)
    --width    slab width in meters       (default 1000, so 1 km)
    --save     file name to save the animation as a gif (like path.gif)
               if you leave this off it just pops up the animation instead
    --example  transmitted or reflected, shows a saved example path instead
               of a random one (transmitted uses seed 4, reflected uses seed 7,
               these only work like that for the default hw values)

The mean free path isn't an input since it comes from sigma and n_e:
    l = 1/(n_e * sigma), then * 0.01 to go cm -> m  (~150 m for the defaults)

Normally it's random, so you get a different photon path every time you run it.

"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# runs one photon through the slab and gives back every x position it hit
# (rng is the random number generator, I pass it in so main decides if it's random or an example)
def simulate_photon(rng, mean_free_path, width):
    x = 0                    # photon starts at the left edge
    mu = 1                   # mu = cos(angle), 1 means heading straight in
    positions = [x]

    # keep going as long as the photon is still inside the slab
    while 0 <= x <= width:
        distance = rng.exponential(mean_free_path)  # how far it goes before hitting an electron
        x = x + distance * mu                       # only care about the part along the slab
        positions.append(x)
        mu = rng.uniform(-1, 1)  # new random direction (picking cos uniformly = isotropic in 3D)

    # the last step usually overshoots the edge, so just put it right on the boundary
    # so the plot looks cleaner
    if x > width:
        positions[-1] = width   # made it out the far side
    else:
        positions[-1] = 0       # bounced back out the start

    return positions


# makes the animation of the photon's path (x position vs step number)
def animate_photon(positions, width, title, save_file):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.axvline(0, color='black', linestyle='--')      # left edge of slab
    ax.axvline(width, color='black', linestyle='--')  # right edge of slab
    ax.set_xlim(-0.07 * width, 1.07 * width)  # little bit of space on both sides
    ax.set_ylim(0, len(positions))
    ax.set_xlabel("Position in slab (m)")
    ax.set_ylabel("Step number")
    ax.set_title(title)
    line, = ax.plot([], [], 'o-', markersize=4)  # starts empty, gets filled in each frame

    # each frame adds one more step to the line
    def update(frame):
        line.set_data(positions[:frame + 1], range(frame + 1))
        return line,

    animation = FuncAnimation(fig, update, frames=len(positions), interval=150, blit=True)

    if save_file:
        animation.save(save_file, writer='pillow')  # saves it as a gif
        print("Saved animation to", save_file)
    else:
        plt.show()  # no file given, so just show it in a window


def main():
    # set up the inputs, defaults are the hw values
    parser = argparse.ArgumentParser(description="Monte Carlo photon bouncing through a slab of electrons.")
    parser.add_argument("--sigma", type=float, default=6.652e-25, help="cross section in cm^2 (default is Thomson, 6.652e-25)")
    parser.add_argument("--n_e", type=float, default=1e20, help="electron density per cm^3 (default 1e20)")
    parser.add_argument("--width", type=float, default=1000, help="slab width in meters (default 1000)")
    parser.add_argument("--save", type=str, default=None, help="save the animation as a gif with this name, like path.gif")
    parser.add_argument("--example", choices=["transmitted", "reflected"], default=None,
                        help="show a saved example path instead of a random one")
    args = parser.parse_args()

    # everything's in meters except sigma and n_e (those are in cm, so I convert here)
    mean_free_path = 1 / (args.n_e * args.sigma) * 0.01  # l = 1/(n*sigma), then *0.01 to go cm -> m
    width = args.width

    print("Mean free path:", round(mean_free_path, 1), "m")
    print("Slab is", round(width / mean_free_path, 2), "mean free paths thick")

    # one photon, the one that gets animated
    # normally it's random, but the examples use seeds I know work
    # (4 makes it through, 7 bounces back, with the default hw values)
    if args.example == "transmitted":
        rng = np.random.default_rng(4)
    elif args.example == "reflected":
        rng = np.random.default_rng(7)
    else:
        rng = np.random.default_rng()  # no seed = different path every run
    positions = simulate_photon(rng, mean_free_path, width)
    if positions[-1] == width:
        result = "TRANSMITTED through the slab"
    else:
        result = "REFLECTED out of the starting side"
    print("Photon", result + "!")
    print("Number of steps:", len(positions) - 1)

    # now make the animation of its path
    animate_photon(positions, width, "Photon " + result, args.save)


# only run main if I'm running this file directly (not importing it)
if __name__ == "__main__":
    main()
