"""
Monte Carlo photon escaping the Sun (HW5 Part 2)

Step 1: run a bunch of photons (like Part 1) starting in the middle of a slab
that's n_mfp mean free paths wide on each side, and save how long each one took
to get out. Everything here is in units of the mean free path, so the mean free
path is just 1 and the time comes out in units of l/c.

Step 2: send photons out from the center of the Sun. Each step the photon
moves a fixed distance (in or out, 50/50), and I get the time for that step by
picking a random run from step 1 and scaling it to the local mean free path.

Why the scaling: in the core the mean free path is less than a millimeter, so
following every single scattering would take forever. For a random walk,
the time to get a distance d away goes like d^2, so a run that went n_mfp mean
free paths in time T means a step of d/l mean free paths takes
    T * (d / (n_mfp * l))^2   (in units of l/c)

Inputs (if you don't set them it just uses the hw values):
    --n_runs     number of runs for the step 1 table  (default 1000)
    --n_mfp      how many mean free paths the photon has to go  (default 10)
    --n_photons  how many photons to send out of the Sun  (default 100, takes a few minutes)
    --n_steps    how many steps it takes to go from the center to 0.9 R_sun
                 (default 1000, more steps = more accurate but slower)
    --save       file name to save the histograms as (like hist.png)
                 if you leave this off it just pops up the plot instead

"""

import argparse
import time
import numpy as np
import matplotlib.pyplot as plt


# constants (all in meters and seconds)
R_sun = 696340e3    # solar radius in m
c = 3e8             # speed of light in m/s
sigma = 6.652e-25   # Thomson cross section in cm^2
year = 3.156e7      # seconds in a year


# runs one photon until it gets n_mfp mean free paths away from where it started
# (either direction), and gives back how long it took
# everything is in units of the mean free path, so the mean free path is 1
def simulate_photon(rng, n_mfp):
    x = 0                       # photon starts at 0
    mu = rng.uniform(-1, 1)     # random starting direction (it's in the middle of the Sun, could be going any way)
    total_distance = 0          # total distance traveled = time in units of l/c

    # keep going until it's n_mfp away in either direction
    while abs(x) < n_mfp:
        distance = rng.exponential(1)   # how far it goes before hitting an electron
        x = x + distance * mu           # only care about the part along the slab
        total_distance = total_distance + distance
        mu = rng.uniform(-1, 1)         # new random direction

    return total_distance


# mean free path in meters at radius r (in meters), using the Bahcall fit
def mean_free_path(r):
    n_e = 2.5e26 * np.exp(-r / (0.096 * R_sun))   # electron density in cm^-3
    return 1 / (n_e * sigma) * 0.01               # l = 1/(n*sigma), then *0.01 to go cm -> m


# prints a loading bar so I can see how far along it is
def loading_bar(done, total, start_time):
    elapsed = time.time() - start_time
    filled = int(30 * done / total)
    bar = "#" * filled + "-" * (30 - filled)
    print("\r[" + bar + "]", done, "/", total, "photons,", round(elapsed), "s elapsed", end="")


# sends one photon from the center of the Sun out to 0.9 R_sun, gives back the time in seconds
def escape_sun(rng, times, n_mfp, step):
    r = 0       # start at the center
    t = 0       # total time in seconds

    while r < 0.9 * R_sun:
        l = mean_free_path(r)
        i = rng.integers(len(times))   # pick a random run from the table

        # scale that run's time to a step of size "step" at this mean free path
        # (time goes like distance^2 for a random walk), then * l/c to get seconds
        t = t + times[i] * (step / (n_mfp * l))**2 * l / c

        # move out or in, 50/50 since the photon started in the middle
        # (I don't use the table for this, because with only 1000 runs it's never
        # exactly 50/50 and that tiny bias adds up over a million steps)
        if rng.random() < 0.5:
            r = r + step
        else:
            r = r - step
        r = abs(r)   # if it goes past the center it just comes out the other side

    return t


def main():
    # set up the inputs, defaults are the hw values
    parser = argparse.ArgumentParser(description="Monte Carlo photon escaping the Sun.")
    parser.add_argument("--n_runs", type=int, default=1000, help="number of runs for the travel time table (default 1000)")
    parser.add_argument("--n_mfp", type=float, default=10, help="mean free paths the photon has to go (default 10)")
    parser.add_argument("--n_photons", type=int, default=100, help="photons to send out of the Sun (default 100)")
    parser.add_argument("--n_steps", type=int, default=1000, help="steps from the center to 0.9 R_sun (default 1000)")
    parser.add_argument("--save", type=str, default=None, help="save the histograms with this name, like hist.png")
    args = parser.parse_args()

    rng = np.random.default_rng()

    # ---- step 1: table of travel times to go n_mfp mean free paths ----
    start = time.time()
    times = []
    for run in range(args.n_runs):
        times.append(simulate_photon(rng, args.n_mfp))
    times = np.array(times)

    print("Step 1 took", round(time.time() - start, 2), "s")
    print("Average time to go", args.n_mfp, "mean free paths:", round(np.mean(times), 1), "l/c")

    # ---- step 2: photons escaping the Sun ----
    step = 0.9 * R_sun / args.n_steps   # size of each step in m
    print("\nSending", args.n_photons, "photons out of the Sun...")
    start = time.time()
    escape_times = []
    for p in range(args.n_photons):
        escape_times.append(escape_sun(rng, times, args.n_mfp, step))
        loading_bar(p + 1, args.n_photons, start)
    escape_years = np.array(escape_times) / year

    print("\nStep 2 took", round(time.time() - start, 1), "s")
    print("Average escape time:", round(np.mean(escape_years)), "years")
    print("Median escape time:", round(np.median(escape_years)), "years")

    # ---- plots: the travel time table and the escape times ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.hist(times, bins=40)
    ax1.set_xlabel("Travel time (l/c)")
    ax1.set_ylabel("Number of runs")
    ax1.set_title("Time to go " + str(args.n_mfp) + " mean free paths")
    ax2.hist(escape_years, bins=20)
    ax2.set_xlabel("Escape time (years)")
    ax2.set_ylabel("Number of photons")
    ax2.set_title("Time for a photon to escape the Sun")
    plt.tight_layout()

    if args.save:
        plt.savefig(args.save)   # saves the plot
        print("Saved plot to", args.save)
    else:
        plt.show()   # no file given, so just show it in a window


# only run main if I'm running this file directly (not importing it)
if __name__ == "__main__":
    main()
