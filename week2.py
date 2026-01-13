# %%
import numpy as np
import matplotlib.pyplot as plt

from astropy.io import fits
from astropy.table import Table
from astropy.stats import sigma_clip
from scipy.signal import savgol_filter, medfilt

# %%
FILE = "data1.evt"

def detrend_lightcurve(
    rate,
    method,    
    mask_gaps=True,     # whether to zero-out detrended signal during empty segments
    threshold_fraction=0.05, # minimum fraction of total bins to consider as empty
    buffer=50, # time to be considered null around edges of empty region 
    **kwargs               
):
    
    def get_empty(rate, threshold_fraction=0.05):
        is_zero = rate == 0
        empty_regions = []
        start = None
        for i, val in enumerate(is_zero):
            if val:
                if start is None:
                    start = i
            else:
                if start is not None:
                    length = i - start
                    if length >= threshold_fraction * len(rate):
                        empty_regions.append((start, i))
                    start = None
        if start is not None:
            length = len(rate) - start
            if length >= threshold_fraction * len(rate):
                empty_regions.append((start, len(rate)))
        return empty_regions

    empty_regions = get_empty(rate, threshold_fraction)

    if method == "savgol":
        window_length = kwargs.get("window_length", 101)
        polyorder = kwargs.get("polyorder", 3)
        trend = savgol_filter(rate, window_length=window_length, polyorder=polyorder)
    elif method == "median":
        kernel_size = kwargs.get("kernel_size", 151)
        trend = medfilt(rate, kernel_size=kernel_size)

    detrended = rate - trend

    if mask_gaps:
        for start, end in empty_regions:
            start_clip = start - buffer
            end_clip = end + buffer + 1
            detrended[start_clip:end_clip] = 0

    return trend, detrended, empty_regions




# %% [markdown]
# ### Energy Bands (CZT)

# %%
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits

hdul = fits.open(FILE, mode="readonly")

all_times = np.concatenate([hdul[i].data["TIME"] for i in range(1, 5)])
global_start = all_times.min()
global_end = all_times.max()

bin_size = 2
global_bins = np.arange(0, global_end - global_start + bin_size, bin_size)
bin_mid = (global_bins[1:] + global_bins[:-1]) * 0.5

energy_bands = [
    (20, 50),
    (50, 100),
    (100, 300)
]
band_labels = ["20-50 keV", "50-100 keV", "100-200 keV"]
quad_labels = ["A", "B", "C", "D"]
band_colors = ["blue", "green", "red"]

def get_lightcurve(num: int, band):
    data = hdul[num].data
    times = data["TIME"]
    energies = data["ENERGY"]

    mask = (energies >= band[0]) & (energies < band[1])
    filtered_times = times[mask] - global_start

    counts, _ = np.histogram(filtered_times, bins=global_bins)
    return bin_mid, counts

fig, axs = plt.subplots(2, 2, figsize=(14, 8))

for i in range(1, 5):
    ax = axs[(i-1)//2, (i-1)%2]
    ax.set_title(f"Quadrant {quad_labels[i-1]}: CZT Lightcurves by Energy Bands")
    ax.axhline(0, color="gray", linestyle="--")
    for band, label, color in zip(energy_bands[::-1], band_labels[::-1], band_colors[::-1]):
        mids, counts = get_lightcurve(i, band)
        ax.plot(mids, counts / bin_size, linewidth=0.8, color=color, label=label)
    ax.set_xlim(0, all_times.max() - global_start)
    ax.set_ylabel("Counts/sec")
    ax.legend()

for ax in axs[-1, :]:
    ax.set_xlabel("Time (sec)")

plt.tight_layout()
plt.show()

hdul.close()

# %% [markdown]
# ### Energy Bands (Veto)

# %%
hdul = fits.open(FILE, mode="readonly")
res = hdul[5].data

GAINS = [5.591, 5.594, 5.943, 5.222]
OFFSETS = [-56.741, -41.239, -41.682, -26.528]

quad_ids = np.array(res["QuadID"]).astype(int)
times = np.array(res["Time"])
veto_specs = np.array(res["VetoSpec"])
n_channels = veto_specs.shape[1]
channel_indices = np.arange(n_channels)

all_times = times
global_start = all_times.min()
global_end = all_times.max()
bin_size = 2
global_bins = np.arange(0, global_end - global_start + bin_size, bin_size)
bin_mid = (global_bins[1:] + global_bins[:-1]) * 0.5

energy_bands = [(100, 200), (200, 500)]
quad_labels = ["A", "B", "C", "D"]
band_colors = ["blue", "green"]
band_labels = ["100-200 keV", "200-500 keV"]

def get_veto_lightcurve(quad_num: int, band):
    mask = quad_ids == quad_num
    t = times[mask] - global_start
    specs = veto_specs[mask]
    energies = channel_indices * GAINS[quad_num] + OFFSETS[quad_num]
    energy_mask = (energies >= band[0]) & (energies < band[1])
    
    counts_in_band = specs[:, energy_mask].sum(axis=1)
    if counts_in_band.size == 0:
        return bin_mid, np.zeros_like(bin_mid)
    
    counts, _ = np.histogram(t, bins=global_bins, weights=counts_in_band)
    return bin_mid, counts

fig, axs = plt.subplots(2, 2, figsize=(14, 8))

for i in range(4):
    ax = axs[(i-1)//2, (i-1)%2]
    ax.set_title(f"Quadrant {quad_labels[i]}: Veto Lightcurves by Energy Bands")
    ax.axhline(0, color="gray", linestyle="--")
    for band, label, color in zip(energy_bands[::-1], band_labels[::-1], band_colors[::-1]):
        mids, counts = get_veto_lightcurve(i, band)
        ax.plot(mids, counts / bin_size, linewidth=0.8, color=color, label=label)
    ax.set_xlim(0, all_times.max() - global_start)
    ax.set_ylabel("Counts/sec")
    ax.legend()
    
for ax in axs[-1, :]:
    ax.set_xlabel("Time (sec)")

plt.tight_layout()
plt.show()

hdul.close()

# %% [markdown]
# ### Detrending using Savitzky-Golay Filter [CZT]

# %%
hdul = fits.open(FILE, mode="readonly")

all_times = np.concatenate([hdul[i].data["TIME"] for i in range(1, 5)])
global_start = all_times.min()
global_end = all_times.max()

bin_size = 2
bins = np.arange(0, global_end - global_start + bin_size, bin_size)
bin_mid = (bins[1:] + bins[:-1]) * 0.5

quad_labels = ['A', 'B', 'C', 'D']
window_length = 151
polyorder = 3

print(f"Bin Size: {bin_size}")
print(f"Window Size: {window_length}")
print(f"Polyorder: {polyorder}")


# fig, axs = plt.subplots(4, 2, figsize=(15, 14))
# fig.suptitle("CZT Lightcurve Detrending (All Quadrants)", fontsize=20)

# for i in range(1, 5):
#     times = hdul[i].data["TIME"] - global_start
#     counts, _ = np.histogram(times, bins=bins)
#     rate = counts / bin_size

#     trend, detrended, empty_regions = detrend_lightcurve(rate=rate, method="savgol", window_length=151, polyorder=3)

#     ax1 = axs[i-1, 0]
#     ax1.plot(bin_mid, rate, color="blue", linewidth=0.8, label="Original")
#     ax1.plot(bin_mid, trend, color="red", label="Smoothed Trend", lw=2)
#     ax1.set_title(f"Quadrant {quad_labels[i-1]}: Original & Trend")
#     ax1.set_ylabel("Counts/sec")
#     ax1.set_xlabel("Time (s)")
#     ax1.grid(True)
#     ax1.set_xlim(0, all_times.max() - global_start)
#     ax1.legend(fontsize=9)

#     ax2 = axs[i-1, 1]
#     ax2.plot(bin_mid, detrended, color="green", linewidth=0.8, label="Detrended")
#     ax2.set_title(f"Quadrant {quad_labels[i-1]}: Detrended Signal")
#     ax2.set_ylabel("Counts/sec")
#     ax2.set_xlabel("Time (s)")
#     ax2.grid(True)
#     ax2.set_xlim(0, all_times.max() - global_start)
#     ax2.legend(fontsize=9)

# plt.tight_layout(rect=[0, 0, 1, 0.97])
# plt.show()

fig, axs = plt.subplots(2, 1, figsize=(12, 8))
fig.suptitle("CZT Representative Lightcurve Detrending (Savitzky-Golay Filter)", fontsize=15)

for i in range(1, 2):
    times = hdul[i].data["TIME"] - global_start
    counts, _ = np.histogram(times, bins=bins)
    rate = counts / bin_size
    trend, detrended, empty_regions = detrend_lightcurve(rate=rate, method="savgol", window_length=151, polyorder=3)\
    
    axs[0].plot(bin_mid, rate, color="blue", linewidth=0.8, label="Original")
    axs[0].plot(bin_mid, trend, color="red", label="Smoothed Trend", lw=2.5)
    axs[0].set_title(f"Quadrant {quad_labels[i-1]}: Original & Trend")
    axs[0].set_ylabel("Counts/sec")
    axs[0].set_xlabel("Time (s)")
    axs[0].grid(True)
    axs[0].set_xlim(0, all_times.max() - global_start)
    axs[0].legend(fontsize=9)

    axs[1].plot(bin_mid, detrended, color="green", linewidth=0.8, label="Detrended")
    axs[1].set_title(f"Quadrant {quad_labels[i-1]}: Detrended Signal")
    axs[1].set_ylabel("Counts/sec")
    axs[1].set_xlabel("Time (s)")
    axs[1].grid(True)
    axs[1].set_xlim(0, all_times.max() - global_start)
    axs[1].legend(fontsize=9)

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.show()

hdul.close()


# %% [markdown]
# ### Detrending using Savitzky-Golay Filter [Veto]

# %%
hdul = fits.open(FILE, mode="readonly")
res = hdul[5].data

quad_ids = np.array(res["QuadID"]).astype(int)
times = np.array(res["Time"])
veto_specs = np.array(res["VetoSpec"])
n_channels = veto_specs.shape[1]
channel_indices = np.arange(n_channels)

all_times = times
global_start = all_times.min()
global_end = all_times.max()

bin_size = 2
global_bins = np.arange(0, global_end - global_start + bin_size, bin_size)
bin_mid = (global_bins[1:] + global_bins[:-1]) * 0.5

quad_labels = ['A', 'B', 'C', 'D']
window_length = 151
polyorder = 3

print(f"Bin Size: {bin_size}")
print(f"Window Size: {window_length}")
print(f"Polyorder: {polyorder}")

# fig, axs = plt.subplots(4, 2, figsize=(14, 13))
# fig.suptitle("Veto Lightcurve Detrending (All Quadrants)", fontsize=16)

# for i in range(4):
#     mask = quad_ids == i
#     t = times[mask] - global_start
#     specs = veto_specs[mask]
    
#     counts, _ = np.histogram(t, bins=global_bins, weights=specs[:].sum(axis=1))
#     rate = counts / bin_size

#     trend, detrended, empty_regions = detrend_lightcurve(method="savgol", rate=rate, window_length=window_length, polyorder=polyorder)

#     ax1 = axs[i, 0]
#     ax1.plot(bin_mid, rate, color="blue", linewidth=0.8, label="Original")
#     ax1.plot(bin_mid, trend, color="red", label="Smoothed Trend", lw=2)
#     ax1.set_title(f"Quadrant {quad_labels[i]}: Original & Trend")
#     ax1.set_ylabel("Counts/sec")
#     ax1.set_xlabel("Time (s)")
#     ax1.grid(True)
#     ax1.set_xlim(0, all_times.max() - global_start)
#     ax1.legend(fontsize=9)

#     ax2 = axs[i, 1]
#     ax2.plot(bin_mid, detrended, color="green", linewidth=0.8, label="Detrended")
#     ax2.set_title(f"Quadrant {quad_labels[i]}: Detrended Signal")
#     ax2.set_ylabel("Counts/sec")
#     ax2.set_xlabel("Time (s)")
#     ax2.grid(True)
#     ax2.set_xlim(0, all_times.max() - global_start)
#     ax2.legend(fontsize=9)

fig, axs = plt.subplots(2, 1, figsize=(12, 7))
fig.suptitle("Veto Representative Lightcurve Detrending (Savitzky-Golay Filter)", fontsize=16)

for i in range(1):
    mask = quad_ids == i
    t = times[mask] - global_start
    specs = veto_specs[mask]
    
    counts, _ = np.histogram(t, bins=global_bins, weights=specs[:].sum(axis=1))
    rate = counts / bin_size

    trend, detrended, empty_regions = detrend_lightcurve(method="savgol", rate=rate, window_length=window_length, polyorder=polyorder)

    axs[0].plot(bin_mid, rate, color="blue", linewidth=0.8, label="Original")
    axs[0].plot(bin_mid, trend, color="red", label="Smoothed Trend", lw=2)
    axs[0].set_title(f"Quadrant {quad_labels[i]}: Original & Trend")
    axs[0].set_ylabel("Counts/sec")
    axs[0].set_xlabel("Time (s)")
    axs[0].grid(True)
    axs[0].set_xlim(0, all_times.max() - global_start)
    axs[0].legend(fontsize=9)

    axs[1].plot(bin_mid, detrended, color="green", linewidth=0.8, label="Detrended")
    axs[1].set_title(f"Quadrant {quad_labels[i]}: Detrended Signal")
    axs[1].set_ylabel("Counts/sec")
    axs[1].set_xlabel("Time (s)")
    axs[1].grid(True)
    axs[1].set_xlim(0, all_times.max() - global_start)
    axs[1].legend(fontsize=9)

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.show()

hdul.close()


# %% [markdown]
# ### N-Sigma Clipping [CZT]

# %%
hdul = fits.open(FILE, mode="readonly")

all_times = np.concatenate([hdul[i].data["TIME"] for i in range(1, 5)])
global_start = all_times.min()
global_end = all_times.max()

bin_size = 2
bins = np.arange(0, global_end - global_start + bin_size, bin_size)
bin_mid = (bins[1:] + bins[:-1]) * 0.5

quad_labels = ['A', 'B', 'C', 'D']

print(f"Bin Size: {bin_size}")

for i in range(1, 5):
    times = hdul[i].data["TIME"] - global_start
    counts, _ = np.histogram(times, bins=bins)
    rate = counts / bin_size

    """
    print(f"Standard Deviation of {i}: {np.std(rate)}")
    print(f"Average rate of {i}: {np.mean(rate)}")
    print(f"Rate (max) of {i}: {rate.max()}")
    """

    sigma_value = (rate.max() - np.mean(rate)) / np.std(rate) * 0.9
    print(f"Sigma Threshold for Quadrant {1}: {sigma_value}")

    clipped = sigma_clip(rate, sigma=sigma_value, masked=True, maxiters=5)

    trend = clipped.data.copy()
    trend[clipped.mask] = np.nan

    valid = ~np.isnan(trend)
    trend_interp = np.interp(bin_mid, bin_mid[valid], trend[valid])

    detrended = rate - trend_interp

    y_min, y_max = rate.min(), rate.max()

    fig, axs = plt.subplots(2, 1, figsize=(15, 8))
    fig.suptitle(f"Quadrant {quad_labels[i-1]} Lightcurve Detrending", fontsize=16)

    axs[0].plot(bin_mid, rate, color="blue", linewidth=0.8, label="Original")
    axs[0].plot(bin_mid, trend, color="red", linewidth=0.8, label="Smoothened Trend")
    axs[0].legend()
    axs[0].set_ylabel("Counts/sec")
    axs[0].set_title("CZT Lightcurve")

    axs[1].plot(bin_mid, detrended, color="green", linewidth=0.8)
    axs[1].set_ylabel("Counts/sec")
    axs[1].set_title("Detrended Signal")
    axs[1].set_xlabel("Time (s)")

    for ax in axs:
        ax.grid(True)
        ax.set_xlim(0, all_times.max() - global_start)

    plt.tight_layout()
    plt.show()

hdul.close()


# %% [markdown]
# ### N-Sigma Clipping [Veto]

# %%
hdul = fits.open(FILE, mode="readonly")
res = hdul[5].data

quad_ids = np.array(res["QuadID"]).astype(int)
times = np.array(res["Time"])
veto_specs = np.array(res["VetoSpec"])
n_channels = veto_specs.shape[1]
channel_indices = np.arange(n_channels)

all_times = times
global_start = all_times.min()
global_end = all_times.max()

bin_size = 2
global_bins = np.arange(0, global_end - global_start + bin_size, bin_size)
bin_mid = (global_bins[1:] + global_bins[:-1]) * 0.5

quad_labels = ['A', 'B', 'C', 'D']

for i in range(4):

    mask = quad_ids == i
    t = times[mask] - global_start
    specs = veto_specs[mask]
    
    counts, _ = np.histogram(t, bins=global_bins, weights=specs[:].sum(axis=1))
    rate = counts / bin_size
    empty, start, end = get_empty(rate, 0.1)

    sigma_value = 2.4

    clipped = sigma_clip(rate, sigma=sigma_value, masked=True)

    trend = clipped.data.copy()
    trend[clipped.mask] = np.nan

    valid = ~np.isnan(trend)
    trend_interp = np.interp(bin_mid, bin_mid[valid], trend[valid])

    detrended = rate - trend_interp
    detrended[start:end] = 0

    y_min, y_max = rate.min(), rate.max()

    fig, axs = plt.subplots(2, 1, figsize=(8, 5))
    fig.suptitle(f"Quadrant {quad_labels[i]} Lightcurve Detrending", fontsize=16)

    axs[0].plot(bin_mid, rate, color="blue", linewidth=0.8, label="Original")
    axs[0].plot(bin_mid, trend, color="red", linewidth=0.8, label="Smoothened Trend")
    axs[0].legend()
    axs[0].set_ylabel("Counts/sec")
    axs[0].set_title("Veto Lightcurve")

    axs[1].plot(bin_mid, detrended, color="green", linewidth=0.8)
    axs[1].set_ylabel("Counts/sec")
    axs[1].set_title("Detrended Signal")
    axs[1].set_xlabel("Time (s)")

    for ax in axs:
        ax.grid(True)
        ax.set_xlim(0, all_times.max() - global_start)

    plt.tight_layout()
    plt.show()

hdul.close()


# %% [markdown]
# ### Detrending using Median Filter [CZT]

# %%
hdul = fits.open(FILE, mode="readonly")

all_times = np.concatenate([hdul[i].data["TIME"] for i in range(1, 5)])
global_start = all_times.min()
global_end = all_times.max()

bin_size = 2
bins = np.arange(0, global_end - global_start + bin_size, bin_size)
bin_mid = (bins[1:] + bins[:-1]) * 0.5

quad_labels = ['A', 'B', 'C', 'D']
kernel_size = 151
print(f"Kernel Size: {kernel_size}")

for i in range(1, 2):

    times = hdul[i].data["TIME"] - global_start
    counts, _ = np.histogram(times, bins=bins)
    rate = counts / bin_size

    trend, detrended, empty_regions = detrend_lightcurve(method="median", rate=rate, kernel_size=kernel_size)

    y_min, y_max = rate.min(), rate.max()

    fig, axs = plt.subplots(2, 1, figsize=(12, 8))
    fig.suptitle("CZT Representative Lightcurve Detrending (Median Filter)", fontsize=16)

    axs[0].plot(bin_mid, rate, color="blue", linewidth=0.8, label="Original")
    axs[0].plot(bin_mid, trend, color="red", label="Smoothened Trend", lw=2.5)
    axs[0].legend()
    axs[0].set_ylabel("Counts/sec")
    axs[1].set_xlabel("Time (s)")
    axs[0].set_title("Quadrant A: Original & Trend")

    axs[1].plot(bin_mid, detrended, color="green", linewidth=0.8, label="Detrended")
    axs[1].legend()
    axs[1].set_ylabel("Counts/sec")
    axs[1].set_title("Quadrant A: Detrended Signal")
    axs[1].set_xlabel("Time (s)")

    for ax in axs:
        ax.grid(True)
        ax.set_xlim(0, all_times.max() - global_start)

    plt.tight_layout()
    plt.show()

hdul.close()


# %% [markdown]
# ### Detrending using Median Filter [Veto]

# %%
hdul = fits.open(FILE, mode="readonly")
res = hdul[5].data

quad_ids = np.array(res["QuadID"]).astype(int)
times = np.array(res["Time"])
veto_specs = np.array(res["VetoSpec"])
n_channels = veto_specs.shape[1]
channel_indices = np.arange(n_channels)

all_times = times
global_start = all_times.min()
global_end = all_times.max()

bin_size = 2
global_bins = np.arange(0, global_end - global_start + bin_size, bin_size)
bin_mid = (global_bins[1:] + global_bins[:-1]) * 0.5

quad_labels = ['A', 'B', 'C', 'D']
kernel_size = 151
print(f"Kernel Size: {kernel_size}")

for i in range(1):

    mask = quad_ids == i
    t = times[mask] - global_start
    specs = veto_specs[mask]
    
    counts, _ = np.histogram(t, bins=global_bins, weights=specs[:].sum(axis=1))
    rate = counts / bin_size

    trend, detrended, empty_regions = detrend_lightcurve(method="median", rate=rate, kernel_size=kernel_size)

    y_min, y_max = rate.min(), rate.max()

    fig, axs = plt.subplots(2, 1, figsize=(12, 7))
    fig.suptitle("Veto Representative Lightcurve Detrending (Median Filter)", fontsize=16)

    axs[0].plot(bin_mid, rate, color="blue", linewidth=0.8, label="Original")
    axs[0].plot(bin_mid, trend, color="red", label="Smoothened Trend")
    axs[0].legend()
    axs[0].set_ylabel("Counts/sec")
    axs[0].set_title(f"Quadrant {quad_labels[i]}: Original & Trend")

    axs[1].plot(bin_mid, detrended, color="green", linewidth=0.8, label="Detrended")
    axs[1].legend()
    axs[1].set_ylabel("Counts/sec")
    axs[1].set_title(f"Quadrant {quad_labels[i]}: Detrended Signal")
    axs[1].set_xlabel("Time (s)")

    for ax in axs:
        ax.grid(True)
        ax.set_xlim(0, all_times.max() - global_start)

    plt.tight_layout()
    plt.show()

hdul.close()



