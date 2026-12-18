"""
Compute the lattice spacing using a range of band sizes.
"""


from matplotlib import pyplot as plt, ticker
import numpy as np
from pathlib import Path
import json

from compute_periodicity_in_axes import find_periodicity_in_axis_directions, TIFreader


PIXEL_DATA_FILE = Path("../images_12_11/pixel_measurement_calibration/F4_square_lattice_tif_261112_161304_355")
ANALYSIS_LOG_FILES = Path("./period_by_bandsize/F4")
LATTICE_NAME = "F4"
ANALYSIS_LOG_FILES.mkdir(exist_ok=True)

def get_periods(band_size):

    pixel_data = TIFreader(PIXEL_DATA_FILE)

    return find_periodicity_in_axis_directions(pixel_data,
        reduce_area_to=1,
        band_width_h=band_size,
        band_width_v=band_size,
        freq_range_x=(50,150),
        freq_range_y=(50,150),
        save_statistics = f"{ANALYSIS_LOG_FILES}/band_size_{band_size}",
        LATTICE_NAME=LATTICE_NAME
    )   


def vary_band_sizes():

    approx_period = 70
    band_sizes = list(range(approx_period, 1440//3, approx_period))

    for band in band_sizes:
        results = get_periods(band)


def plot_period_against_bandsize(axis):

    period = []
    MAD = []
    bandsize = []
    for file in ANALYSIS_LOG_FILES.glob("*.json"):
        with open(file, "r") as f:
            log = json.load(f)
            period.append(log[axis]["median_period"])
            MAD.append(log[axis]["MAD"])
            bandsize.append(log[axis]["band_width"])

    order = np.argsort(bandsize)
    bandsize = np.asarray(bandsize)[order]
    period = np.asarray(period)[order]
    MAD = np.asarray(MAD)[order]

    if axis=="horiz":
        mask = (period < 73) & (period > 72) & (bandsize < 1080 // 3)
    elif axis=="vert":
        mask = (period < 73) & (period > 72) & (bandsize < 1440 // 3)

    plt.scatter(bandsize[mask], period[mask])
    plt.ylabel("period (px)")
    plt.xlabel("band size (px)")
    plt.title(f"{"vertical, " if axis=="vert" else "horizontal, "} mean period: {np.mean(period[mask]):.5}, max. error: {np.max(MAD[mask]):.5}")

    plt.errorbar(bandsize[mask], period[mask], yerr=MAD[mask], fmt='none', ecolor='black', capsize=4, elinewidth=1.2)

    plt.tight_layout()
    plt.savefig(f"{ANALYSIS_LOG_FILES}/variation_with_band_size_{axis}.png", dpi=400)
    plt.close()


vary_band_sizes()
#plot_period_against_bandsize("vert")
#plot_period_against_bandsize("horiz")
