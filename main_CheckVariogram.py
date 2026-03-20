import numpy as np
from scipy.ndimage import distance_transform_edt
import matplotlib.pyplot as plt

def compute_isotropic_variogram_binary(
    volume,
    lag_values=None,
    n_pairs=50_000,
    lag_tolerance=1.0,
    random_state=None,
):
    """
    Compute an isotropic experimental variogram for a 3D binary volume (0/1),
    using random sampling of voxel pairs.

    IMPORTANT: here the lags (lag_values) are in voxel units, independent of rmax.
    rmax is only used later to normalize the x-axis when plotting.

    Parameters
    ----------
    volume : np.ndarray, shape (Z, Y, X)
        3D binary array (0 = solid, 1 = pore, for example).
    lag_values : array-like or None
        Lag distances in voxel units, e.g. [1, 2, 3, ...].
        If None, a default set up to ~1/3 of the max grid distance is used.
    n_pairs : int
        Number of random voxel pairs to sample for the variogram.
    lag_tolerance : float
        Half-width of the lag bin in voxel units; pairs with |d - h| <= lag_tolerance
        are used for lag h.
    random_state : int or None
        Seed for reproducible random sampling.

    Returns
    -------
    lags_vox : np.ndarray
        Lag distances in voxel units.
    semivariance : np.ndarray
        Experimental semivariance γ(h) at each lag.
    rmax : float
        Maximum value of the distance transform edt(volume>0).
    """
    rng = np.random.default_rng(random_state)

    # Ensure binary float array
    vol = (volume != 0).astype(np.float32)

    # Distance transform on pore space (to compute rmax ONLY)
    edt = distance_transform_edt(vol > 0)
    rmax = float(edt.max())
    if rmax == 0:
        raise ValueError("rmax == 0 (no positive distance transform; volume might be all solid).")

    # Grid shape and max possible distance
    nz, ny, nx = vol.shape
    max_dist = np.sqrt((nz - 1)**2 + (ny - 1)**2 + (nx - 1)**2)

    # If no lags provided, build a default set in voxel units
    if lag_values is None:
        # Example: 15 lags from 1 voxel up to ~1/3 of max_dist
        lag_values = np.linspace(1, max_dist / 3.0, 15)

    lags_vox = np.asarray(lag_values, dtype=float)
    # Clip lags to valid distances
    lags_vox = np.clip(lags_vox, 0, max_dist)

    # Random voxel pairs
    total_voxels = nz * ny * nx
    n_pairs = int(n_pairs)

    idx_i = rng.integers(0, total_voxels, size=n_pairs)
    idx_j = rng.integers(0, total_voxels, size=n_pairs)

    zi, yi, xi = np.unravel_index(idx_i, vol.shape)
    zj, yj, xj = np.unravel_index(idx_j, vol.shape)

    vi = vol[zi, yi, xi]
    vj = vol[zj, yj, xj]

    # Euclidean distances between voxel centers
    dz = zi - zj
    dy = yi - yj
    dx = xi - xj
    dists = np.sqrt(dx * dx + dy * dy + dz * dz).astype(np.float32)

    semivars = []
    for h in lags_vox:
        mask = np.abs(dists - h) <= lag_tolerance
        if not np.any(mask):
            semivars.append(np.nan)
        else:
            diff = vi[mask] - vj[mask]
            semivars.append(np.mean(diff * diff))

    semivars = np.asarray(semivars, dtype=float)
    return lags_vox, semivars, rmax

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

def set_formal_style():
    """
    Configure a clean, formal Matplotlib style:
    - Times New Roman
    - Subtle figure/axes background
    - Slightly larger fonts for publication
    """
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif":  [
            "Times New Roman",   # if available
            "Liberation Serif",  # common on Linux
            "DejaVu Serif",      # Matplotlib default serif
            "serif",             # generic fallback
        ],
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 10,
        "figure.titlesize": 14,
        "axes.edgecolor": "#333333",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "axes.grid": False,
    })


def plot_variograms_from_binary_volumes(
    volumes,
    labels=None,
    lag_values=None,
    n_pairs=50_000,
    lag_tolerance=0.5,
    random_state=None,
):
    """
    Compute and plot experimental variograms for multiple 3D binary volumes.

    The variogram is computed in voxel units (lag_values), then the x-axis is
    normalized by rmax for each volume: x = h / rmax.
    """
    max_xnorm = 0
    set_formal_style()

    if labels is None:
        labels = [f"Sample {i}" for i in range(len(volumes))]

    # Create figure and axis with a subtle background
    fig, ax = plt.subplots(
        figsize=(6.0, 4.5),
        dpi=300,
    )
    ax.set_facecolor("#ffffff")  # white axes background (clean for papers)

    # Color cycle from a colormap (cool, but not too flashy)
    colors = plt.cm.tab10(np.linspace(0, 1, len(volumes)))

    for (vol, lab, color) in zip(volumes, labels, colors):
        lags_vox, gamma, rmax = compute_isotropic_variogram_binary(
            vol,
            lag_values=lag_values,
            n_pairs=n_pairs,
            lag_tolerance=lag_tolerance,
            random_state=random_state,
        )

        # Keep only valid points
        valid = ~np.isnan(gamma)
        if not np.any(valid):
            print(f"[WARN] No valid pairs for any lag in {lab}")
            continue

        # Normalize lags by rmax
        x_norm = lags_vox[valid] / rmax
        if np.max(x_norm)> max_xnorm: max_xnorm=np.max(x_norm)
        
        ax.plot(
            x_norm,
            gamma[valid],
            marker="o",
            markersize=4,
            linewidth=1.3,
            markeredgecolor="#222222",
            markerfacecolor=color,
            color=color,
            label=f"Sample {lab} (r_max = {rmax:.2f})",
        )
    
    ax.axvline(x=1, color="black", linestyle="--", linewidth=1.2)
    
    # Axes labels and title
    ax.set_xlabel(r"Pairwise Distance / $r_{\max}$")
    ax.set_ylabel(r"Pairwise Mean Variance $\gamma(h)$")
    ax.set_title("Experimental Isotropic Variograms of Binary Porous Media")

    # Subtle grid, only on y, behind the lines
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.6, label=r"Lag = $r_{\max}$")
    
    ax.set_xticks(np.arange(0, int(max_xnorm)+1, 1))
    ax.set_xticklabels([str(i) for i in range(int(max_xnorm)+1)])

    # Make spines a bit more formal
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_linewidth(1.0)

    # Legend with light frame
    legend = ax.legend(frameon=True)
    legend.get_frame().set_edgecolor("#dddddd")
    legend.get_frame().set_linewidth(0.8)
    legend.get_frame().set_facecolor("#f9fafb")

    fig.tight_layout()
    plt.show()
    fig.savefig("Variogram.png", dpi=300, bbox_inches="tight")

    
    
import os
import re
from typing import List, Tuple
import numpy as np
import pyvista as pv
from   scipy.ndimage import distance_transform_edt
import pandas as pd
import random

# -------------------------------------------------------------------
# 1) Helpers for folder / file discovery
# -------------------------------------------------------------------

def list_sample_dirs(base_dir: str) -> List[str]:
    """
    List all directories named 'DeePore_Sample_XXXXX' inside base_dir,
    sorted by the numeric suffix (e.g. 00010 -> 10).

    Returns a list of folder names (not full paths).
    """
    pattern = re.compile(r"^DeePore_Sample_(\d+)$")

    samples: List[Tuple[int, str]] = []
    for name in os.listdir(base_dir):
        full_path = os.path.join(base_dir, name)
        if not os.path.isdir(full_path):
            continue

        m = pattern.match(name)
        if m:
            num_part = int(m.group(1))
            samples.append((num_part, name))

    samples.sort(key=lambda t: t[0])
    return [name for _, name in samples]


def get_raw_path(sample_dir: str, raw_filename: str) -> str:
    """
    Return the full path to the raw file (e.g. domain.raw) inside the sample_dir.
    """
    raw_path = os.path.join(sample_dir, raw_filename)
    if not os.path.isfile(raw_path):
        raise FileNotFoundError(f"Raw file not found: {raw_path}")
    return raw_path


def get_latest_vis_summary_path(sample_dir: str) -> str:
    """
    Inside sample_dir, find all subdirectories named 'visY' where Y is an integer.
    Select the highest Y and return the path to 'summary.pvti' inside it.
    """
    vis_pattern = re.compile(r"^vis(\d+)$")
    vis_candidates: List[Tuple[int, str]] = []

    for name in os.listdir(sample_dir):
        full_path = os.path.join(sample_dir, name)
        if not os.path.isdir(full_path):
            continue

        m = vis_pattern.match(name)
        if m:
            y = int(m.group(1))
            vis_candidates.append((y, full_path))

    if not vis_candidates:
        raise RuntimeError(f"No 'visY' subdirectories found in: {sample_dir}")

    # Pick highest Y
    vis_candidates.sort(key=lambda t: t[0])
    _, latest_vis_dir = vis_candidates[-1]

    summary_path = os.path.join(latest_vis_dir, "summary.pvti")
    if not os.path.isfile(summary_path):
        raise FileNotFoundError(f"'summary.pvti' not found in: {latest_vis_dir}")

    return summary_path


# -------------------------------------------------------------------
# 2) Reading the raw volume and the pvti
# -------------------------------------------------------------------

def read_raw_volume(
    raw_path: str,
    shape: Tuple[int, int, int],
    dtype: np.dtype,
    order: str = "C",
) -> np.ndarray:
    """
    Read a .raw file as a 3D NumPy array with the given shape and dtype.

    Parameters
    ----------
    raw_path : str
        Full path to the .raw file.
    shape : (nx, ny, nz)
        Shape of the 3D volume.
    dtype : np.dtype
        Data type stored in the raw file (e.g. np.uint8, np.float32).
    order : {'C', 'F'}
        Memory order used when reshaping.

    Returns
    -------
    np.ndarray
        3D array with the specified shape and dtype.
    """
    flat = np.fromfile(raw_path, dtype=dtype)
    expected_size = int(np.prod(shape))
    if flat.size != expected_size:
        raise ValueError(
            f"Raw file size mismatch for {raw_path}: "
            f"found {flat.size} elements, expected {expected_size} "
            f"for shape {shape}"
        )

    return flat.reshape(shape, order=order)


def read_summary_pvti(summary_path: str) -> pv.DataSet:
    """
    Read a summary.pvti file as a PyVista object.
    """
    return pv.read(summary_path)


# -------------------------------------------------------------------
# 3) Main high-level functions
# -------------------------------------------------------------------

def load_sample_raw_and_pvti(
    base_dir: str,
    sample_dir_name: str,
    raw_filename: str,
    raw_shape: Tuple[int, int, int],
    raw_dtype: np.dtype,
    raw_order: str = "C",
):
    """
    For a single sample:

    - Go to {base_dir}/{sample_dir_name}
    - Load raw_filename (e.g. domain.raw) as a 3D array
    - Find the highest visY folder inside the sample and read summary.pvti

    Returns
    -------
    (raw_volume, pvti_mesh)
      raw_volume : np.ndarray
      pvti_mesh  : pyvista.DataSet
    """

    sample_dir = os.path.join(base_dir, sample_dir_name)
    if not os.path.isdir(sample_dir):
        raise FileNotFoundError(f"Sample folder not found: {sample_dir}")

    # domain.raw dentro do sample
    raw_path = get_raw_path(sample_dir, raw_filename)

    raw_volume = read_raw_volume(
        raw_path,
        shape=raw_shape,
        dtype=raw_dtype,
        order=raw_order,
    )

    # summary.pvti na maior visY dentro do sample
    summary_path = get_latest_vis_summary_path(sample_dir)
    pvti_mesh    = read_summary_pvti(summary_path)

    return raw_volume, pvti_mesh

# True if everything is okay
def sanity_check(vol, vel, solid_value=0):
    solid_mask = (vol == solid_value)
    return not np.any(vel[solid_mask] != 0)


raw_filename    = "domain.raw"
raw_shape       = (256, 256, 256)               # adjust to your volume
raw_dtype       = np.uint8                      # or np.float32, etc.
base_dir        = os.getcwd()+"/DeePore_Samples" # current folder
N_samples       = 6
# Get all sample numbers present
sample_dirs     = list_sample_dirs(base_dir)
sample_dirs     = random.sample(sample_dirs, N_samples)
sample_names = [int(re.search(r"(\d+)$", p).group(1)) for p in sample_dirs]
volumes = []
for sample_name in sample_dirs:

    try:
        raw_vol, mesh = load_sample_raw_and_pvti(
            base_dir=base_dir,
            sample_dir_name=sample_name,
            raw_filename=raw_filename,
            raw_shape=raw_shape,
            raw_dtype=raw_dtype,
        )
        
        vol         = raw_vol.reshape(raw_shape)
        volumes.append(vol)
    except:
        print(f"Error loading {sample_name}")
    
lag_values = np.concatenate([
    np.linspace(1, 25, 50, endpoint=False),  # 15 points between 1 and 20
    np.linspace(25, 100, 25)                  # 10 points between 20 and 80
])
plot_variograms_from_binary_volumes(
    volumes,
    lag_values=lag_values,
    n_pairs=2000000,      # or increase if needed
    lag_tolerance=1.0,   # slightly wider bin for more pairs
    random_state=42,
    labels=sample_names
)