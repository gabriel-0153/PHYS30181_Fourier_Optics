import numpy as np
import matplotlib.pyplot as plt

from TIFreader import TIFreader
from pixel_size_calibration_F4 import period_of_1D_profile_via_Fourier





def lattice_1():
    # generate a perfect square lattice
    lattice = np.zeros((1080, 1440))
    band_size = 100
    
    for i, band in enumerate(range(0, 1440 - band_size + 1, band_size)):
        if i % 2 == 0:
            continue
        lattice[band: band+band_size, :] = 1
        lattice[:, band: band+band_size] = 1
        
    return lattice

def lattice_2(H=1080, W=1440, period=72.5, hole_frac=0.62, phase=(0.0, 0.0),
                 ss=8, bright=200.0, dark=10.0, noise=10.0, rng=None):
    # generate a noisy square lattice
    def hole_fraction(N, ph):
        xs = (np.arange(N * ss) + 0.5) / ss              # supersampled px coords
        u = ((xs - ph) / period) % 1.0
        return (u < hole_frac).astype(float).reshape(N, ss).mean(axis=1)
    hx = hole_fraction(W, phase[0])
    hy = hole_fraction(H, phase[1])
    img = bright - (bright - dark) * np.outer(hy, hx)    # dark only where both are holes
    if rng is not None and noise > 0:
        img = img + rng.normal(0, noise, img.shape)
    return img
    
    



def test_method(lattice, band_size):

    H, W = lattice.shape
    
    horiz_periods = []
    for y0 in range(0, H - band_size + 1, band_size):
        prof = lattice[y0:y0+band_size, :].mean(axis=0)
        horiz_periods.append(period_of_1D_profile_via_Fourier(prof, 50, 150))

    vert_periods = []
    for x0 in range(0, W - band_size + 1, band_size):
        prof = lattice[:, x0:x0+band_size].mean(axis=1)
        vert_periods.append(period_of_1D_profile_via_Fourier(prof, 50, 150))

    px = np.array(horiz_periods)
    py = np.array(vert_periods)

    # ERROR CALCULATION
    px_median = np.median(px)
    px_MAD = np.median(np.abs(px - px_median))  # median absolute deviation, half the bands fall within one MAD
    px_std_dev = px_MAD / 0.6745                # for gaussian scatter, half the data lies within 0.6745σ
    px_sem = px_std_dev / np.sqrt(px.size)      # assumes that bands are independent measurements (no drift, no fisheye)
    
    py_median = np.median(py)
    py_MAD = np.median(np.abs(py - py_median))
    py_std_dev = py_MAD / 0.6745
    py_sem = py_std_dev / np.sqrt(py.size)
    
    print(f"""
Horizontal periods (pixels / cycle): 
{list(map(float, horiz_periods))}

Vertical periods (pixels / cycle): 
{list(map(float, vert_periods))}

Median horizontal period:   {px_median}
Median absolute deviation:  {px_MAD}
Standard error on the mean: {px_sem}

Median vertical period:     {py_median}
Median absolute deviation:  {py_MAD}
Standard error on the mean: {py_sem}
    """)
    
    return px_median, py_median



def plot(arr):
    fig, ax = plt.subplots(figsize=(14.4, 10.8), dpi=100)  # 1 array pixel ≈ 1 screen pixel 
    ax.imshow(arr, cmap="gray", interpolation="nearest", origin="upper")
    return fig, ax

def test_code_on_synthetic_data():
    test_method(lattice_1(), 80)
    test_method(lattice_1(), 60)
    plot(lattice_1())
    test_method(lattice_2(), 80)
    test_method(lattice_2(), 60)
    plot(lattice_2())
    
    rng = np.random.default_rng(1)
    res = []
    for _ in range(50):
        ph = rng.uniform(0, 72.5, size=2)                    # random lattice phase
        img = lattice_2(phase=ph, rng=rng)
        res.append(test_method(img, 80))
    res = np.array(res)
    bias = res.mean(axis=0) - 72.5
    print("bias x, y (px):", bias)
    print("scatter x, y  :", res.std(axis=0))
    print("x/y ratio     :", res[:, 0].mean() / res[:, 1].mean())


def test_fisheye_parabolas():
    
    #horiz_periods = np.asarray([72.63805454261296, 72.66055485845004, 72.6118832710676, 72.62143037984214, 72.60283489236554, 72.59500150094972, 72.58689556738489, 72.63911098998977, 72.64116055406603, 72.61203819824212, 72.59803716421706])
    #vert_periods = np.asarray([72.53583752009204, 72.51922136004437, 72.49865722642431, 72.49833637632392, 72.53407996573164, 72.54885712011968, 72.52028336847134, 72.59547359916992, 72.60139022815027, 72.53445807081614, 72.49337618379009, 72.50081822767258, 72.53897465696222, 72.54259839991074, 72.54263812116113])
    
    horiz_periods = np.asarray([72.631838384089, 72.65327042342177, 72.62863246345474, 72.6257464738665, 72.59658565774778, 72.60730698018536, 72.6319226303921, 72.61780479230802, 72.59723594506309])
    vert_periods = np.asarray([72.50241280945451, 72.52608227627243, 72.51324049961038, 72.50708533451287, 72.53960904325966, 72.52565335353087, 72.61780979253545, 72.53268249915908, 72.51348071292492, 72.53418248273043, 72.55310454243195, 72.54679959004488, 72.56551011495681])
    
    #horiz_periods = np.asarray([72.63781387833849, 72.64392475509285, 72.62413468740272, 72.61175524802002, 72.6025554374587, 72.63014491931659, 72.61375914995186, 72.58849210794682])
    #vert_periods = np.asarray([72.51141267034805, 72.52226726138947, 72.5078577679525, 72.5214479943056, 72.53409817646074, 72.59618798572394, 72.53547066606998, 72.51845478882326, 72.54033563673758, 72.5502604594482, 72.56242452944974])
    
    diff = vert_periods.size - horiz_periods.size
    pad = diff // 2
    
    for i in range(pad):
        horiz_periods = np.insert(horiz_periods, 0, np.nan)
        horiz_periods = np.append(horiz_periods, np.nan)


    plt.close()
    fig1, ax = plt.subplots()
    ax.plot(horiz_periods, label="horizontal", marker=".")
    ax.plot(vert_periods, label="vertical", marker=".")
    ax2 = ax.twinx()
    ax2.plot(np.abs(vert_periods-horiz_periods), label="difference", marker="^", color="r")
    
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    
    real_data = TIFreader("../images_12_11/pixel_measurement_calibration/F4_square_lattice_tif_261112_161304_355")
    fig, ax = plot(real_data.get_raster(0, 0.75))
    for i in range(12):
        ax.vlines(i*110, 0, 950)
        
    plt.show()
    




if __name__ == "__main__":
    test_fisheye_parabolas()