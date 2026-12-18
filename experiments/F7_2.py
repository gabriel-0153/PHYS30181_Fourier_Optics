"""
Compute the lattice spacing using a range of band sizes.
"""


import json
from matplotlib import pyplot as plt, ticker
import numpy as np
from pathlib import Path

from compute_periodicity_in_axes import find_periodicity_in_axis_directions, TIFreader


##################

PIXEL_DATA_FILE = "../images_12_11/F7_line_lattice_2_tif_261112_160241_311"
ANALYSIS_LOG_FILES = "./period_by_bandsize/F7_2_vert"
LATTICE_NAME = "F7_2"

RUN_CALCULATION = 1

APPROX_PERIOD = 70  # px

ALLOWED_PERIODS_H = (10, 100)  # px
ALLOWED_PERIODS_V = (10, 100)  # px

RUN_POSTPROCESS = 1

ALLOW_RESULTS_BETWEEN_H = (17, 19)
ALLOW_RESULTS_BETWEEN_V = (67, 69)

##################


Path(ANALYSIS_LOG_FILES).mkdir(exist_ok=True)

def get_periods(band_size):

    pixel_data = TIFreader(PIXEL_DATA_FILE)

    return find_periodicity_in_axis_directions(pixel_data,
        reduce_area_to=1,
        band_width_h=band_size,
        band_width_v=band_size,
        freq_range_x=ALLOWED_PERIODS_H,
        freq_range_y=ALLOWED_PERIODS_V,
        save_statistics=f"{ANALYSIS_LOG_FILES}/band_size_{band_size}",
        LATTICE_NAME=LATTICE_NAME
    )   


def vary_band_sizes():

    band_sizes = list(range(APPROX_PERIOD, 1440//3, APPROX_PERIOD))

    for band in band_sizes:
        results = get_periods(band)


def plot_period_against_bandsize(axis):

    bandsize = []
    period = []
    MAD = []
    for file in Path(ANALYSIS_LOG_FILES).glob("*.json"):
        with open(file, "r") as f:
            log = json.load(f)
            bandsize.append(log[axis]["band_width"])
            period.append(log[axis]["median_period"])
            MAD.append(log[axis]["MAD"])

    order = np.argsort(bandsize)
    bandsize = np.asarray(bandsize)[order]
    period = np.asarray(period)[order]
    MAD = np.asarray(MAD)[order]

    if axis=="horiz":
        mask = (period > ALLOW_RESULTS_BETWEEN_H[0]) & (period < ALLOW_RESULTS_BETWEEN_H[1]) & (bandsize < 1080 // 3)
    elif axis=="vert":
        mask = (period > ALLOW_RESULTS_BETWEEN_V[0]) & (period < ALLOW_RESULTS_BETWEEN_V[1]) & (bandsize < 1440 // 3)

    plt.scatter(bandsize[mask], period[mask])
    plt.ylabel("period (px)")
    plt.xlabel("band size (px)")
    plt.title(f"{"vertical, " if axis=="vert" else "horizontal, "} mean period: {np.mean(period[mask]):.5}, max. error: {np.max(MAD[mask]):.5}")

    plt.errorbar(bandsize[mask], period[mask], yerr=MAD[mask], fmt='none', ecolor='black', capsize=4, elinewidth=1.2)

    plt.tight_layout()
    plt.savefig(f"{ANALYSIS_LOG_FILES}/variation_with_band_size_{axis}.png", dpi=400)
    plt.close()


if __name__ == "__main__":
    
    if RUN_CALCULATION:
        vary_band_sizes()
    if RUN_POSTPROCESS:
        try:
            plot_period_against_bandsize("vert")
        except:
            pass
        try:
            plot_period_against_bandsize("horiz")
        except:
            pass
