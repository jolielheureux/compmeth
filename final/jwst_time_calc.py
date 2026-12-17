"""
jwst_time_calc.py
=============
How long would JWST (MIRI LRS) need to detect technosignature gases on an exoplanet?

You pick one of the planets below and give amounts of SF6, NF3, CFC-11 and CFC-12.
Each planet is a PSG config file (in the "config files" folder next to this script) with
JWST MIRI noise switched on and the four gases at 0.  The script:
  1. sends the config to NASA's Planetary Spectrum Generator (PSG), with and without the gases;
  2. simulates thousands of noisy JWST observations (Monte Carlo);
  3. compares direct and Fourier JSD over the full spectrum;
  4. finds the in-transit observing time where the gases are detected 90% of the time.

Examples
--------
    python jwst_time_calc.py --planet TRAPPIST-1e --CFC11 1 --CFC12 1 --units earth --plots
    python jwst_time_calc.py --planet GJ1214b --SF6 1 --noise-floor 30
    python jwst_time_calc.py --planet all --SF6 1          # every planet, one comparison table
    python jwst_time_calc.py --help

Needs:  pip install numpy scipy matplotlib requests colorednoise

Sources: Vannah, Stiehl & Gleiser (2022) arXiv:2206.13344; Vannah, Gleiser & Kaltenegger
(2023) MNRAS Letters; PSG: Villanueva et al. (2018) arXiv:1803.02008.
"""

import argparse
import os

import numpy as np                                   # arrays and maths
import requests                                      # talks to the PSG website
from scipy.fft import fft                            # Fast Fourier Transform
from scipy.spatial.distance import jensenshannon     # Jensen-Shannon distance
from scipy.optimize import brentq                    # root finding
import colorednoise as cn                            # white / pink / red noise, made in Fourier space

# ---------------------------------------------------------------------------
# Reference information
# ---------------------------------------------------------------------------
PSG_URL = "https://psg.gsfc.nasa.gov/api.php"

NICKNAMES = {"SF6": "SF6", "NF3": "NF3", "CCl3F": "CFC-11", "CCl2F2": "CFC-12"}

# Earth's present-day levels in ppb.  SF6: WMO Greenhouse Gas Bulletin No. 22 (2025 value).
# NF3: Seager et al. (2023).  CFCs: approximate recent NOAA values - check gml.noaa.gov/hats.
EARTH_LEVEL_PPB = {"SF6": 0.012, "NF3": 0.003, "CCl3F": 0.22, "CCl2F2": 0.50}

# The planets: PSG config files made on the PSG website (JWST MIRI-LRS, noise on, gases at 0).
# To change a planet (its atmosphere, other gases, ...), edit its config file.
PLANETS = {
    "GJ1214b": "psg_cfg_gj.txt",          # hot sub-Neptune, H2-rich
    "K2-18b": "psg_cfg_k2.txt",           # temperate sub-Neptune, H2-rich
    "LHS1140b": "psg_cfg_lhs.txt",        # super-Earth (this file uses a Venus-like CO2 atmosphere)
    "TRAPPIST-1e": "psg_cfg_trappist.txt",  # Earth-sized, habitable zone, Earth-like atmosphere
    "WASP-39b": "psg_cfg_wasp.txt",       # hot Saturn, H2-rich
}
CONFIG_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config files")   # next to this script

# ---------------------------------------------------------------------------
# Reading and changing a PSG config (a text file of <KEYWORD>value lines)
# ---------------------------------------------------------------------------

#searches through a configuration file for a specific keyword and returns its associated value
def get_value(config_text, keyword):
    """Value on the line starting with <keyword>, or None if there is no such line."""
    for line in config_text.splitlines():
        if line.startswith("<" + keyword + ">"):
            return line.replace("<" + keyword + ">", "")
    return None


def get_number(config_text, keyword):
    """Same as get_value, but as a number (nan if missing or empty)."""
    value = get_value(config_text, keyword)
    if value is None or value.strip() == "":
        return np.nan
    return float(value.split(",")[0])

# Changes a keyword in the configuration.
def set_value(config_text, keyword, value):
    """Change the line starting with <keyword>."""
    lines = config_text.splitlines()
    for i in range(len(lines)):
        if lines[i].startswith("<" + keyword + ">"):
            lines[i] = "<" + keyword + ">" + str(value)
    return "\n".join(lines)

#changes the abundance of a specific gas in your simulated planetary atmosphere without changing the abundances of the other gases
#Can allow someone to change abundance of each technosignature
def set_abundance(config_text, gas, value):
    """Change one gas's number in the comma-separated <ATMOSPHERE-ABUN> list."""
    gases = get_value(config_text, "ATMOSPHERE-GAS").split(",")
    abundances = get_value(config_text, "ATMOSPHERE-ABUN").split(",")
    abundances[gases.index(gas)] = str(value)
    return set_value(config_text, "ATMOSPHERE-ABUN", ",".join(abundances))

#sends planetary atmosphere configuration to the Planetary Spectrum Generator (PSG)
#retrieves the simulated spectrum, and converts the results into numerical data that Python can analyze
#uses PSG API
#Retruns column names and array of values
def run_psg(config_text):
    """Send a config to PSG and return (column names, table of numbers).
    If PSG sends back no spectrum, try once more before giving up."""
    for attempt in [1, 2]:
        response = requests.post(PSG_URL, data={"file": config_text}, timeout=600)
        response.raise_for_status()
        names = None
        for line in response.text.splitlines():
            if line.startswith("# Wave/freq"):
                names = line.replace("#", "").split()     # e.g. ['Wave/freq', 'Total', 'Noise', ...]
        if names is not None:
            return names, np.genfromtxt(response.text.splitlines())
        print("  PSG sent no spectrum (attempt", attempt, "of 2) ...")
    open("psg_failed_config.txt", "w").write(config_text)
    raise RuntimeError("PSG did not send a spectrum (status " + str(response.status_code) + ", reply length "
                       + str(len(response.text)) + "). The config was saved to psg_failed_config.txt. "
                       "PSG's reply starts:\n" + response.text[:500])


# ---------------------------------------------------------------------------
# The planet
# ---------------------------------------------------------------------------
#changes abundances in each atmospheres
def config_with(config, amounts):
    """A copy of the config with the technosignature gases at the given amounts (ppb)."""
    for gas in amounts:
        config = set_abundance(config, gas, amounts[gas])
    return config

#calculates how many hours a planet takes to pass in front of its star during one transit
#used to see how many jwst hours u would need
def transit_duration_hours(config):
    """How long one transit lasts, from the planet's orbit and sizes. Also prints warnings."""
    period_days = get_number(config, "OBJECT-PERIOD")
    a_au = get_number(config, "OBJECT-STAR-DISTANCE")
    star_radius_sun = get_number(config, "OBJECT-STAR-RADIUS")
    planet_diameter_km = get_number(config, "OBJECT-DIAMETER")
    inclination_deg = get_number(config, "OBJECT-INCLINATION")

    print("Planet:        ", get_value(config, "OBJECT-NAME"))
    print("Planet radius: ", planet_diameter_km / 2, "km")
    print("Star:          ", star_radius_sun, "x Sun radius,", get_number(config, "OBJECT-STAR-TEMPERATURE"), "K")
    print("Orbit:         ", period_days, "days,", a_au, "AU, inclination", inclination_deg, "deg")
    print("Atmosphere:    ", get_value(config, "ATMOSPHERE-DESCRIPTION"))

    for name, value in [("period", period_days), ("orbit size", a_au), ("star radius", star_radius_sun),
                        ("planet diameter", planet_diameter_km), ("inclination", inclination_deg)]:
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Invalid planetary parameter: " + name)

    star_radius_km = star_radius_sun * 695700           # 1 Sun radius = 695,700 km
    a_km = a_au * 1.496e8                               # 1 AU = 149.6 million km
    size_ratio = (planet_diameter_km / 2) / star_radius_km

    #how far planet is from the center of the star (if too far above it does not transit)
    impact_parameter = abs(a_km * np.cos(np.radians(inclination_deg)) / star_radius_km)
    if impact_parameter >= 1 + size_ratio:
        raise ValueError("The planet does not transit.")

    #Calculate transit time:
    inside = star_radius_km / a_km * np.sqrt((1 + size_ratio) ** 2 - impact_parameter ** 2) / np.sin(np.radians(inclination_deg))
    if not 0 < inside <= 1:
        raise ValueError("Invalid transit geometry.")
    return period_days * 24 / np.pi * np.arcsin(inside)

#how much light does planet block?
def transit_depth(table, names):
    """Full transit depth (ppm) = planet's solid disk + extra blocking by the atmosphere."""
    disk = 1e6 - table[:, names.index("Stellar")]
    atmosphere = table[:, names.index("Transit")]
    return disk + atmosphere


# ---------------------------------------------------------------------------
# Detectors and noise
# ---------------------------------------------------------------------------

#calculates jsd value using function for normal or fourier version
#If you input 2,000 simulated observations, you get 2,000 JSD value
#Is the difference between two spectra caused by random observational noise
#or is it large enough to indicate the presence of technosignature gases?
def jsd(reference, observations, method):
    """JSD in bits over the full spectrum, one value per observation."""
    if method == "fourier":
        reference = np.abs(fft(reference)) ** 2
        observations = np.abs(fft(observations, axis=1)) ** 2
    reference_rows = np.broadcast_to(reference, observations.shape)
    return jensenshannon(reference_rows, observations, base=2, axis=1) ** 2


def noise_size(psg_noise, noise_ref_hours, hours, floor):
    """1-sigma noise per wavelength bin after `hours` of in-transit observing (ppm).
    Photon noise shrinks as 1/sqrt(time); the noise floor never shrinks."""
    photon_noise = psg_noise * np.sqrt(noise_ref_hours / hours)
    return np.sqrt(photon_noise ** 2 + floor ** 2)

#tells you the expected standard deviation of the noise
#colorednoise library (cn) generates random Fourier coefficients
#scales their amplitudes according to the desired power law
#and applies an inverse Fourier transform to produce the noise fluctuations
def unit_noise(beta, n_draws, n_bins, seed):
    """n_draws noise spectra with power spectrum 1/f^beta (0 white, 1 pink, 2 red) and std 1."""
    return cn.powerlaw_psd_gaussian(beta, (n_draws, n_bins), random_state=seed)


# Monte Carlo and root finding

def detection_probability(s, signal, method, hours):
    sigma = noise_size(s["psg_noise"], s["noise_ref_hours"], hours, s["floor"])
    n_bins = len(s["baseline"])

    # Fixed random streams keep the draws consistent as observing time changes.
    # There is no repeated-seed search or seed option in this script.
    noise_only = s["baseline"] + unit_noise(s["beta"], s["n_draws"], n_bins, 0) * sigma
    with_gas = signal + unit_noise(s["beta"], s["n_draws"], n_bins, 1000) * sigma

    if method == "direct":
        if np.any(noise_only <= 0) or np.any(with_gas <= 0):
            return 0.0

    j0 = jsd(s["baseline"], noise_only, method)
    j1 = jsd(s["baseline"], with_gas, method)
    threshold = np.percentile(j0, 100 * (1 - s["alpha"]))
    return np.mean(j1 > threshold)


def time_needed(s, signal, method):
    """Search for the first sampled crossing of the detection target."""
    hours = np.geomspace(s["min_hours"], s["max_hours"], 16)
    p = np.array([detection_probability(s, signal, method, h) for h in hours])

    if p[0] >= s["target"]:
        return hours[0], hours, p
    if p.max() < s["target"]:
        return np.inf, hours, p

    i = np.argmax(p >= s["target"])
    fine_hours = np.geomspace(hours[i - 1], hours[i], 9)
    fine_p = np.array([detection_probability(s, signal, method, h) for h in fine_hours])
    j = np.argmax(fine_p >= s["target"])
    if j == 0:
        return fine_hours[0], hours, p

    curve = lambda log_h: np.interp(log_h, np.log(fine_hours), fine_p) - s["target"]
    answer = np.exp(brentq(curve, np.log(fine_hours[j - 1]), np.log(fine_hours[j])))
    return answer, hours, p


def read_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="Forecast how long JWST MIRI needs to detect technosignature gases on an exoplanet.",
        epilog="Example: python jwst_time_calc.py --planet TRAPPIST-1e --CFC12 1 --units earth")
    parser.add_argument("--planet", required=True, choices=list(PLANETS) + ["all"],
                        help="which planet, or 'all' to compare every planet")

    parser.add_argument("--SF6", type=float, default=0, help="amount of SF6 (default 0)")
    parser.add_argument("--NF3", type=float, default=0, help="amount of NF3 (default 0)")
    parser.add_argument("--CFC11", type=float, default=0, help="amount of CFC-11 (CCl3F) (default 0)")
    parser.add_argument("--CFC12", type=float, default=0, help="amount of CFC-12 (CCl2F2) (default 0)")
    parser.add_argument("--units", choices=["ppb", "earth"], default="ppb",
                        help="amounts in ppb, or in multiples of Earth's present level (default ppb)")

    parser.add_argument("--noise-color", type=int, choices=[0, 1, 2], default=0,
                        help="0 white, 1 pink, 2 red (correlated) noise (default 0)")
    parser.add_argument("--noise-floor", type=float, default=0,
                        help="systematic noise in ppm that never averages down (default 0)")
    parser.add_argument("--draws", type=int, default=2000, help="Monte Carlo draws per test (default 2000)")
    parser.add_argument("--alpha", type=float, default=0.01, help="false-alarm rate (default 0.01)")
    parser.add_argument("--target", type=float, default=0.90, help="detection probability wanted (default 0.90)")
    parser.add_argument("--min-hours", type=float, default=1, help="shortest time searched (default 1)")
    parser.add_argument("--max-hours", type=float, default=100000, help="longest time searched (default 100000)")
    parser.add_argument("--plots", action="store_true", help="save plots as PNG files")

    args = parser.parse_args(argv)
    if args.draws < 2:
        parser.error("--draws must be at least 2")
    if not 0 < args.alpha < 1 or not 0 < args.target <= 1:
        parser.error("--alpha must be between 0 and 1; --target must be in (0, 1]")
    if not 0 < args.min_hours < args.max_hours or not np.isfinite(args.max_hours):
        parser.error("Require 0 < min-hours < max-hours < infinity")
    if not np.isfinite(args.noise_floor) or args.noise_floor < 0:
        parser.error("--noise-floor must be finite and nonnegative")
    return args


def plot_results(label, wavelength, baseline, signal, settings, results, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Use the shorter of the two observing-time estimates.
    best_method = min(results, key=lambda method: results[method][0])
    best_hours = results[best_method][0]
    hours = best_hours if np.isfinite(best_hours) else args.max_hours
    sigma = noise_size(settings["psg_noise"], settings["noise_ref_hours"], hours, args.noise_floor)
    observed = signal + unit_noise(args.noise_color, 1, len(wavelength), 0)[0] * sigma

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
    ax1.plot(wavelength, baseline, label="Without gases")
    ax1.plot(wavelength, signal, label="With gases")
    ax1.errorbar(wavelength, observed, yerr=sigma, fmt=".", label="Simulated data")
    ax1.set_ylabel("Transit depth (ppm)")
    title = f"{label}: {hours:.3g} h ({best_method} JSD)"
    if not np.isfinite(best_hours):
        title = f"{label}: {hours:.3g} h (target not reached)"
    ax1.set_title(title)
    ax1.legend()

    ax2.plot(wavelength, signal - baseline, label="All gases")
    ax2.errorbar(wavelength, observed - baseline, yerr=sigma, fmt=".", label="Simulated data - baseline")
    ax2.axhline(0, color="gray", linestyle="--")
    ax2.set_xlabel("Wavelength (um)")
    ax2.set_ylabel("Change in transit depth (ppm)")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(label + "_time_calc_jwst_view.png", dpi=150)
    plt.close(fig)

    plt.figure()
    one_transit_noise = noise_size(settings["psg_noise"], settings["noise_ref_hours"],
                                   settings["one_transit"], args.noise_floor)
    plt.plot(wavelength, signal - baseline, label="Gas signal")
    plt.plot(wavelength, one_transit_noise, label="Noise after one transit")
    plt.xlabel("Wavelength (um)")
    plt.ylabel("ppm")
    plt.title(label + ": Signal vs. noise")
    plt.legend()
    plt.tight_layout()
    plt.savefig(label + "_time_calc_signal_vs_noise.png", dpi=150)
    plt.close()

    plt.figure()
    for method, (answer, hours, p) in results.items():
        plt.semilogx(hours, p, "o-", label=method.capitalize() + " JSD")
    plt.axhline(args.target, color="gray", linestyle="--", label="Detection target")
    plt.xlabel("In-transit observing time (hours)")
    plt.ylabel("Detection probability")
    plt.title(label)
    plt.ylim(0, 1.02)
    plt.legend()
    plt.tight_layout()
    plt.savefig(label + "_time_calc_detection_vs_time.png", dpi=150)
    plt.close()


def forecast_one(config, amounts, args, label):
    config = set_value(config, "OBJECT-SEASON", 180)
    print()
    one_transit = transit_duration_hours(config)
    print("One transit:   ", round(one_transit, 2), "hours")

    # Only two PSG spectra are needed: baseline and all selected gases together.
    no_gases = dict.fromkeys(amounts, 0)
    names0, baseline_table = run_psg(config_with(config, no_gases))
    names1, gas_table = run_psg(config_with(config, amounts))
    wavelength = baseline_table[:, 0]
    if wavelength.shape != gas_table[:, 0].shape or not np.allclose(wavelength, gas_table[:, 0]):
        raise ValueError("PSG wavelength grids do not match.")
    baseline = transit_depth(baseline_table, names0)
    signal = transit_depth(gas_table, names1)
    if "Noise" not in names0:
        raise RuntimeError("PSG did not return a Noise column.")
    psg_noise = baseline_table[:, names0.index("Noise")]
    noise_ref_hours = get_number(config, "GENERATOR-NOISETIME") * get_number(config, "GENERATOR-NOISEFRAMES") / 3600
    if not np.isfinite(noise_ref_hours) or noise_ref_hours <= 0:
        raise ValueError("Invalid PSG reference observing time.")
    if not np.all(np.isfinite(psg_noise)) or np.any(psg_noise < 0):
        raise ValueError("Invalid PSG noise values.")
    if not np.all(np.isfinite(baseline)) or not np.all(np.isfinite(signal)) or np.any(baseline <= 0) or np.any(signal <= 0):
        raise ValueError("Invalid transmission spectra for JSD.")

    settings = {"baseline": baseline, "psg_noise": psg_noise,
                "noise_ref_hours": noise_ref_hours, "floor": args.noise_floor,
                "beta": args.noise_color, "n_draws": args.draws,
                "alpha": args.alpha, "target": args.target,
                "min_hours": args.min_hours, "max_hours": args.max_hours,
                "one_transit": one_transit}

    print(f"\n{'Method':<14} {'JSD (bits)':>12} {'Time (h)':>14} {'Transits':>10}")
    results = {}
    for method in ["direct", "fourier"]:
        value = jsd(baseline, signal[None, :], method)[0]
        answer, hours, p = time_needed(settings, signal, method)
        results[method] = (answer, hours, p)

        if not np.isfinite(answer):
            time_text = f">{args.max_hours:g}"
            transits_text = "-"
        elif answer == args.min_hours:
            # Target is already met at the lower boundary; no root was found below it.
            time_text = f"<={answer:.3g}"
            transits_text = f"<={int(np.ceil(answer / one_transit))}"
        else:
            time_text = f"{answer:.3g}"
            transits_text = str(int(np.ceil(answer / one_transit)))
        print(f"{method.capitalize():<14} {value:12.3e} {time_text:>14} {transits_text:>10}")

    if args.plots:
        plot_results(label, wavelength, baseline, signal, settings, results, args)
    return results


def main(argv=None):
    args = read_arguments(argv)
    amounts = {"SF6": args.SF6, "NF3": args.NF3, "CCl3F": args.CFC11, "CCl2F2": args.CFC12}
    if not all(np.isfinite(value) and value >= 0 for value in amounts.values()):
        raise SystemExit("Gas amounts must be finite and nonnegative.")
    if args.units == "earth":
        amounts = {gas: value * EARTH_LEVEL_PPB[gas] for gas, value in amounts.items()}
    if not any(amounts.values()):
        raise SystemExit("Give at least one gas amount, e.g. --SF6 1")

    print("=== Technosignature gases ===")
    for gas, amount in amounts.items():
        if amount > 0:
            print(f"{NICKNAMES[gas]:7s}: {amount:.4g} ppb  = {amount / EARTH_LEVEL_PPB[gas]:.4g} x Earth's level")

    planets = list(PLANETS) if args.planet == "all" else [args.planet]
    for label in planets:
        try:
            with open(os.path.join(CONFIG_FOLDER, PLANETS[label])) as file:
                config = file.read()
            forecast_one(config, amounts, args, label)
        except Exception as error:
            if len(planets) == 1:
                raise SystemExit(f"{label}: {error}") from error
            print(f"{label}: {error}")


if __name__ == "__main__":
    main()
