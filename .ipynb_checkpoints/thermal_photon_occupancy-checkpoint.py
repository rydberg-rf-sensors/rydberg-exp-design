"""Thermal photon occupancy of one equilibrium cavity mode.

Requires: numpy, matplotlib
Run: python thermal_photon_occupancy.py
Outputs PNG and vector PDF alongside this script.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter

# Exact SI defining constants
H = 6.62607015e-34  # J s
KB = 1.380649e-23  # J/K
TEMPERATURES_MK = (50, 100, 200)
F_MIN_GHZ, F_MAX_GHZ = 1, 1000
Y_MIN, Y_MAX = 1e-12, 10
# Graham et al., Phys. Rev. D 109, 032009 (2024)
# https://doi.org/10.1103/PhysRevD.109.032009
# Knirck et al., Phys. Rev. Lett. 132, 131004 (2024)
# https://doi.org/10.1103/PhysRevLett.132.131004
# Liu et al., Phys. Rev. Lett. 128, 131801 (2022)
# https://doi.org/10.1103/PhysRevLett.128.131801
BANDS = [
    ("RAY (proposed)", 10, 50, "#527D9B"),
    ("GigaBREAD (published)", 10.7, 12.5, "#AD7042"),
    ("BREAD (concept)", 240, 240_000, "#7B689D"),
]

def thermal_occupation(f_hz, temperature_k):
    """Mean photons/mode. Stable for small and large h*f/(k*T).

    Very small occupations below floating-point range underflow to zero;
    these are far below the display floor.
    """
    x = H * np.asarray(f_hz, dtype=float) / (KB * temperature_k)
    with np.errstate(under="ignore"):
        return np.exp(-x) / (-np.expm1(-x))

def threshold_ghz(temperature_k):
    return KB * temperature_k * np.log(2) / H / 1e9

def make_figure():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 15,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    f_ghz = np.geomspace(F_MIN_GHZ, F_MAX_GHZ, 4000)
    fig, (bands, ax) = plt.subplots(
        2, 1, figsize=(8.4, 6.2), sharex=True,
        gridspec_kw={"height_ratios": [1.20, 5], "hspace": 0.08},
        layout=None,
    )
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.185, top=0.86)
    fig.suptitle("Thermal photon occupation of a cryogenic RF cavity",
                 fontsize=16, fontweight="semibold", y=0.967)
    fig.text(0.13, 0.91, "Equilibrium occupation per resonant mode",
             fontsize=11, color="#4B5563")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(F_MIN_GHZ, F_MAX_GHZ)
    ax.set_ylim(Y_MIN, Y_MAX)

    # Frequency reference bands in a separate, shared-x strip.
    bands.set_ylim(-0.6, 2.85)
    bands.set_yticks([])
    bands.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    for spine in bands.spines.values():
        spine.set_visible(False)
    for row, (name, lo, hi, color) in zip((2, 1, 0), BANDS):
        upper = min(hi, F_MAX_GHZ)
        bands.fill_between([lo, upper], row-0.15, row+0.15,
                           color=color, alpha=0.87, linewidth=0)
        ax.axvspan(lo, upper, color=color, alpha=0.075, lw=0, zorder=0)
        if name.startswith("BREAD"):
            bands.text(lo / 1.055, row, "BREAD concept: 0.24–240 THz",
                       ha="right", va="center", color=color, fontsize=10)
            bands.annotate("", xy=(F_MAX_GHZ, row),
                           xytext=(F_MAX_GHZ/1.22, row),
                           arrowprops={"arrowstyle": "-|>", "color": color,
                                       "lw": 1.7}, annotation_clip=False)
        else:
            label = f"{name}: {lo:g}–{hi:g} GHz"
            bands.text(hi*1.07, row, label, ha="left", va="center",
                       color=color, fontsize=10)

    colors = ("#236499", "#008477", "#B33C46")
    styles = ("--", "-", "-.")
    for temperature_mk, color, style in zip(TEMPERATURES_MK, colors, styles):
        temp = temperature_mk / 1000
        n = thermal_occupation(f_ghz * 1e9, temp)
        # Plot only values within the display floor; do not replace with
        # a constant floor, which would give a misleading flat tail.
        ax.plot(f_ghz, np.where(n > 0, n, np.nan),
                label=f"{temperature_mk} mK", lw=2.5,
                color=color, ls=style, zorder=3)
        crossing = threshold_ghz(temp)
        if F_MIN_GHZ <= crossing <= F_MAX_GHZ:
            ax.scatter(crossing, 1, color=color, s=38, zorder=5,
                       edgecolors="white", linewidths=0.7)

    ax.axhline(1, color="#343A40", lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax.text(0.985, 1.28, r"$\langle n_{\mathrm{th}}\rangle=1$",
            transform=ax.get_yaxis_transform(), ha="right", va="bottom",
            fontsize=11, color="#343A40")
    ax.text(0.985, 0.28, "Sub-unity thermal occupation",
            transform=ax.get_yaxis_transform(), ha="right", va="top",
            fontsize=10, color="#4B5563")

    ax.set_xlabel("Cavity resonant frequency (GHz)")
    ax.set_ylabel(r"Mean thermal photon occupation, $\langle n_{\mathrm{th}}\rangle$")
    ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)*0.1))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(FixedLocator([10.0**i for i in range(-12, 2, 2)] + [1]))
    ax.grid(which="major", color="#94A3B8", alpha=0.26, linewidth=0.7)
    ax.tick_params(axis="both", which="both", direction="out")
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, title="Cavity temperature")
    fig.text(0.13, 0.035,
             r"Curves below $10^{-12}$ photons/mode are outside the plotted vertical range."
             "\nReference bands show search/design frequencies, not experiment operating temperatures.",
             fontsize=9, color="#4B5563", va="bottom")
    return fig

if __name__ == "__main__":
    output_dir = Path(__file__).resolve().parent
    fig = make_figure()
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"thermal_photon_occupancy.{suffix}",
                    dpi=300, facecolor="white")
    for t in TEMPERATURES_MK:
        print(f"{t:3} mK: n=1 at {threshold_ghz(t/1000):.4f} GHz")
    plt.show()
