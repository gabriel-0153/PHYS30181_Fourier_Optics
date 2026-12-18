import json
import matplotlib.pyplot as plt
import numpy as np

from TIFreader import TIFreader


def period_of_1D_profile_via_Fourier(
    prof: np.ndarray,  # (1,)
    pmin=50,           # minimum period in the search window
    pmax=100,          # maximum period in the search window
    pad=16             # upsample DFT by <pad> times
) -> float:
    """
    Compute the 1D DFT of a finite line profile.
    Returns the dominant period between <pmin> in <pmax>, measured in samples (pixels) per cycle.
    The Fourier transform is upsampled by <pad> times to avoid loss of precision. Further, a 
    quadratic is fit to the peak to provide sub-bin precision. A plain DFT of a 1080-pixel profile 
    only samples periods of 72.0 and 77.1 px near the period of lattice F4, and 7% is unacceptably
    low precision.
    A peak on the edge of the search is considered a slope and the next maxima returned instead.
    """

    # compute the DFT of a finite line profile
    n = len(prof)
    x = (prof - prof.mean()) * np.hanning(n)  # remove DC, taper finite edges
    spec = np.abs(np.fft.rfft(x, n * pad))    # DFT upsampled by <pad> times, discard phase
    f = np.fft.rfftfreq(n * pad)              # lookup the frequency of each bin in <spec> in cycles per sample (pixel)
    
    # restrict the search to allowed frequency values
    ok = (f > 1/pmax) & (f < 1/pmin)
    search_idx = spec[ok].argmax()
    if (search_idx == 0) or (search_idx == len(spec[ok]) - 1):  # if the peak is on the edge of the search:
        ok[np.flatnonzero(ok)[[0, -1]]] = False                 #   remove the edge
        search_idx = spec[ok].argmax()                          #   search again
    k = np.where(ok)[0][search_idx]
    
    # refine the value of the peak by fitting a parabola to the peak and its 2 neighbours
    a, b, c = spec[k-1], spec[k], spec[k+1]
    k_ref = k + 0.5 * (a - c) / (a - 2*b + c)  # k_ref has some sub-bin precision
    return 1.0 / (k_ref * (f[1] - f[0]))       # return period in samples (px) / cycle


def find_periodicity_in_axis_directions(
    pixel_data: TIFreader,
    reduce_area_to: float,          # float representing percentage: eg, 0.75 = 75%
    band_width_h: int,              # horizontal, in pixels - MUST BE EVEN
    band_width_v: int,              # vertical, in pixels   - MUST BE EVEN
    freq_range_x: tuple[float, 2],  # pixels / cycle
    freq_range_y: tuple[float, 2],  # pixels / cycle
    save_statistics: str,           # save path for generated data
    LATTICE_NAME: str = "lattice"
) -> None:
    """
    Take a multi-frame (captures over time) set of pixel rasters. Average over time, then take vertical and
    horizontal bands of pixels and average the bands over x and y respectively. Search for the dominant frequency
    within a certain frquency range using the 1D DFT in each band. Take the median over bands in each direction
    and return the median and median absolute deviation on the vertical and horizontal periods.
    The approximate period of the lattice image in pixels should be used to set the band width (slightly greater
    than the period) and the frequency range (large range around the expected frequency).
    """
    # read the TIF multi-frame into a single numpy array <stack>
    # crop the perimeter of the frames such that the area of each image is now  <reduce_area_to> * original area
    stack = np.asarray([pixel_data.get_raster(frame, reduce_area_to) for frame in range(pixel_data.n_frames)])
    
    lattice = stack.mean(axis=0)  # time average
    H, W = lattice.shape
    
    # split the domain into bands, where the middle band is centred on the image's centre
    # horizontal
    middle_start = (H - band_width_h) // 2
    h_bands = list(range(middle_start % band_width_h, H, band_width_h)) + [H]
    if h_bands[0] != 0: h_bands.insert(0, 0)
    horiz_periods = []    
    for i in range(len(h_bands)-1):
        prof = lattice[h_bands[i]:h_bands[i+1], :].mean(axis=0)
        horiz_periods.append(period_of_1D_profile_via_Fourier(prof, *freq_range_x))

    # vertical
    middle_start = (W - band_width_v) // 2
    v_bands = list(range(middle_start % band_width_v, W, band_width_v)) + [W]
    if v_bands[0] != 0: v_bands.insert(0, 0)
    vert_periods = []
    for i in range(len(v_bands)-1):
        prof = lattice[:, v_bands[i]:v_bands[i+1]].mean(axis=1)
        vert_periods.append(period_of_1D_profile_via_Fourier(prof, *freq_range_y))

    px = np.array(horiz_periods)
    py = np.array(vert_periods)

    # ERROR CALCULATION
    px_median = np.median(px)
    px_MAD = np.median(np.abs(px - px_median))  # median absolute deviation, half the bands fall within one MAD
    
    py_median = np.median(py)
    py_MAD = np.median(np.abs(py - py_median))

    p_median = np.median(np.concatenate((px, py)))
    p_MAD = np.median(np.abs(np.concatenate((px, py)) - p_median))

    RESULTS = {
        "horiz": {"median_period": px_median, "MAD": px_MAD, "band_width": band_width_h, "extent": H, "allowed_freq_range": list(freq_range_x), "periods": px.tolist()},
        "vert":  {"median_period": py_median, "MAD": py_MAD, "band_width": band_width_v, "extent": W, "allowed_freq_range": list(freq_range_y), "periods": py.tolist()},
        "all":   {"median_period": p_median,  "MAD": p_MAD},
        "image_crop": reduce_area_to
    }

    # save results
    with open(save_statistics + ".json", "w") as f:
        json.dump(RESULTS, f, indent=4)
        
    # ADDITION: add a plot to show the selected bands overlayed onto the raster
    plt.close()
    ax = pixel_data.plot_raster(raster=lattice, title=f"Splitting {LATTICE_NAME} into bands")
    ax.vlines(v_bands, ymin=0, ymax=H, color="r", linestyle="--", label=f"{band_width_v} px per v. band")
    ax.hlines(h_bands, xmin=0, xmax=W, color="y", linestyle="--", label=f"{band_width_h} px per h. band")
    ax.legend()
    plt.savefig(save_statistics + ".png", dpi=400)
    plt.close()

    return RESULTS
