#!/usr/bin/env python3
"""
Plot Stokes I and linear polarization vectors from ipole .h5 files.

This script mimics the visualization style of ``ehtim/imaging/pol_imager_utils.py``
(`plot_m`) but operates directly on ipole image output stored in HDF5 files.
Each input file produces two panels: the left panel shows brightness temperature
with polarization vectors overlaid, and the right panel shows fractional linear
polarization (m) with the same vector overlay.

Usage
-----
1) Basic usage with one or more .h5 files:
   $ python plot_pol.py img1.h5 img2.h5

2) Optional arguments:
   --output POL.png    Name of the saved figure (default: ipole_pol.png)
   --fwhm 20           Blur the Stokes images with a Gaussian FWHM in microas
   --pcut 0.05         Only draw polarization vectors where I > pcut * I_max
   --nvec 15           Approximate number of polarization vectors across the image
"""

import argparse
import sys
from math import log, sqrt
from pathlib import Path

import h5py
import matplotlib
import numpy as np
from scipy.ndimage import gaussian_filter

matplotlib.use("agg")
import matplotlib.pyplot as plt  # noqa: E402 (matplotlib backend must be set first)

CLIGHT_CGS = 2.99792458e10  # cm/s
KB_CGS = 1.380649e-16  # erg/K
RAD_PER_UAS = 4.84813681109536e-12  # radians in one microarcsecond

FOV_UNITS = "muas"  # can be set to "muas" or "M" (case sensitive)
EVPA_CONV = "EofN"


def fov_unit_tex(units: str) -> str:
    """Return a LaTeX-ready unit string for FOV units."""
    if units == "muas":
        return r"$\mu$as"
    if units == "M":
        return r"$M$"
    return units


def ticks(axisdim, psize, nticks=8):
    """Return matplotlib tick locations (in pixels) and labels (in psize units)."""
    axisdim = int(axisdim)
    nticks = int(nticks)
    if not axisdim % 2:
        axisdim += 1
    if nticks % 2:
        nticks -= 1
    tickspacing = float((axisdim - 1)) / nticks
    ticklocs = np.arange(0, axisdim + 1, tickspacing) - 0.5
    ticklabels = np.around(
        psize * np.arange((axisdim - 1) / 2.0, -(axisdim) / 2.0, -tickspacing),
        decimals=1,
    )
    return ticklocs, ticklabels


def format_spin(spin):
    """Format spin value for subplot titles."""
    a_text = "a=?"
    if spin is not None:
        a_text = f"a={spin:g}"
    return a_text


def dataset_label(data):
    """Return a human-friendly label for a dataset including its spin."""
    fname = Path(data["fname"]).name
    spin_text = format_spin(data.get("a"))
    return f"{fname} | {spin_text}"


def colorbar(mappable, label):
    """Colorbar helper that mirrors the axes_grid1 pattern used elsewhere."""
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    ax = mappable.axes
    fig = ax.figure
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    cb = fig.colorbar(mappable, cax=cax)
    cb.set_label(label)
    return cb


def load_stokes(fname):
    hfp = h5py.File(fname, "r")
    dx = float(hfp["header"]["camera"]["dx"][()])
    dsource = float(hfp["header"]["dsource"][()])
    lunit = float(hfp["header"]["units"]["L_unit"][()])
    scale = float(hfp["header"]["scale"][()])
    spin_param = float(hfp["header"]["a"][()]) if "a" in hfp["header"] else None

    if "freqcgs" not in hfp["header"]:
        hfp.close()
        raise KeyError("freqcgs not found in header; cannot compute brightness temperature.")
    freq_hz = float(hfp["header"]["freqcgs"][()])
    if freq_hz <= 0.0:
        hfp.close()
        raise ValueError("header/freqcgs must be positive to compute brightness temperature.")

    evpa_0 = "W"
    if "evpa_0" in hfp["header"]:
        evpa_0 = hfp["header"]["evpa_0"][()]

    unpol = np.copy(hfp["unpol"]).transpose((1, 0))
    imagep = np.copy(hfp["pol"]).transpose((1, 0, 2))
    hfp.close()

    I = imagep[:, :, 0]
    Q = imagep[:, :, 1]
    U = imagep[:, :, 2]
    V = imagep[:, :, 3]

    fov_rad = dx / dsource * lunit
    npix_x = I.shape[1]
    psize_rad = fov_rad / npix_x
    fov_muas = fov_rad / RAD_PER_UAS

    tb_factor = (CLIGHT_CGS**2) / (2.0 * KB_CGS * (freq_hz**2))

    return {
        "fname": fname,
        "I": I,
        "Q": Q,
        "U": U,
        "V": V,
        "unpol": unpol,
        "scale": scale,
        "tb_factor": tb_factor,
        "psize_rad": psize_rad,
        "evpa_0": evpa_0,
        "fov_muas": fov_muas,
        "a": spin_param,
    }


def summarize_stokes(data):
    I = data["I"]
    Q = data["Q"]
    U = data["U"]
    V = data["V"]
    scale = data["scale"]
    unpol = data["unpol"]
    evpa_0 = data["evpa_0"]

    print(f"Flux [Jy]:    {I.sum() * scale:g} {unpol.sum() * scale:g}")
    print(f"I,Q,U,V [Jy]: {I.sum() * scale:g} {Q.sum() * scale:g} {U.sum() * scale:g} {V.sum() * scale:g}")
    print(f"LP [%]:       {100.0 * np.sqrt(Q.sum() ** 2 + U.sum() ** 2) / I.sum():g}")
    print(f"CP [%]:       {100.0 * V.sum() / I.sum():g}")
    print(f"Spin:         {format_spin(data.get('a'))}")
    evpatot = 180.0 / np.pi * 0.5 * np.arctan2(U.sum(), Q.sum())
    if evpa_0 == "W":
        evpatot += 90.0
        if evpatot > 90.0:
            evpatot -= 180
    if EVPA_CONV == "NofW":
        evpatot += 90.0
        if evpatot > 90.0:
            evpatot -= 180
    print(f"EVPA [deg]:   {evpatot:g}")


def blur_image(I, psize_rad, fwhm_muas):
    if fwhm_muas <= 0:
        return I.copy()
    fwhm_rad = fwhm_muas * RAD_PER_UAS
    fwhm_pix = fwhm_rad / psize_rad
    sigma_pix = fwhm_pix / (2.0 * sqrt(2.0 * log(2.0)))
    if sigma_pix <= 0:
        return I.copy()
    return gaussian_filter(I, sigma=sigma_pix)


def polarization_vectors(I, Q, U, pcut, nvec):
    """Return subsampled coordinates and vector components for quiver plots."""
    ny, nx = I.shape
    thin = max(1, int(round(nx / float(nvec))))
    mask = I > pcut * np.nanmax(I)
    if not np.any(mask):
        return np.array([]), np.array([]), np.array([]), np.array([]), thin

    yy_idx, xx_idx = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    # polarization angle chi = 0.5 * arg(Q + iU)
    chi = 0.5 * np.angle(Q + 1j * U)
    a = -np.sin(chi)
    b = np.cos(chi)

    mask_sparse = mask[::thin, ::thin]
    x = xx_idx[::thin, ::thin][mask_sparse]
    y = yy_idx[::thin, ::thin][mask_sparse]
    a = a[::thin, ::thin][mask_sparse]
    b = b[::thin, ::thin][mask_sparse]
    return x, y, a, b, thin


def fractional_linear_polarization(I, Q, U):
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.abs(Q + 1j * U) / I
    m[~np.isfinite(m)] = 0.0
    return m


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h5_files", nargs="+", help="ipole .h5 image files")
    parser.add_argument("--output", default="ipole_pol.png", help="name of the saved figure")
    parser.add_argument(
        "--fwhm", type=float, default=0.0, help="Gaussian blur FWHM in microarcseconds (default: no blur)"
    )
    parser.add_argument(
        "--pcut",
        type=float,
        default=0.05,
        help="draw vectors where I > pcut * I_max (applied after smoothing, default: 0.05)",
    )
    parser.add_argument(
        "--nvec", type=int, default=15, help="approximate number of polarization vectors across the image width"
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv or sys.argv[1:])
    h5_files = [Path(f) for f in args.h5_files if str(f).endswith(".h5")]
    if not h5_files:
        print("No .h5 files provided.", file=sys.stderr)
        return 1

    datasets = []
    for fname in h5_files:
        if not fname.exists():
            print(f"! file not found: {fname}", file=sys.stderr)
            continue
        print(f"plotting {fname}")
        data = load_stokes(fname)
        summarize_stokes(data)
        datasets.append(data)

    if not datasets:
        print("No valid .h5 files to process.", file=sys.stderr)
        return 1

    nfiles = len(datasets)
    fig, axes = plt.subplots(nfiles, 2, figsize=(8, 4 * nfiles), squeeze=False)

    for row, data in enumerate(datasets):
        I_blur = blur_image(data["I"], data["psize_rad"], args.fwhm)
        Q = data["Q"]
        U = data["U"]
        I_tb = I_blur * data["tb_factor"]
        pol_frac = fractional_linear_polarization(I_blur, Q, U)

        x, y, a, b, thin = polarization_vectors(I_blur, Q, U, args.pcut, args.nvec)
        psize_muas = data["psize_rad"] / RAD_PER_UAS
        xticks, xlabels = ticks(I_blur.shape[1], psize_muas)
        yticks, ylabels = ticks(I_blur.shape[0], psize_muas)
        unit_tex = fov_unit_tex(FOV_UNITS)

        ax_I = axes[row, 0]
        im_I = ax_I.imshow(I_tb, cmap="afmhot", origin="lower")
        ax_I.quiver(
            x,
            y,
            a,
            b,
            headaxislength=20,
            headwidth=1,
            headlength=0.01,
            minlength=0,
            minshaft=1,
            width=0.01 * I_blur.shape[1],
            units="x",
            pivot="mid",
            color="k",
            angles="uv",
            scale=1.0 / thin if thin else 1.0,
        )
        ax_I.quiver(
            x,
            y,
            a,
            b,
            headaxislength=20,
            headwidth=1,
            headlength=0.01,
            minlength=0,
            minshaft=1,
            width=0.005 * I_blur.shape[1],
            units="x",
            pivot="mid",
            color="w",
            angles="uv",
            scale=1.1 / thin if thin else 1.0,
        )
        ax_I.set_xticks(xticks)
        ax_I.set_xticklabels(xlabels)
        ax_I.set_yticks(yticks)
        ax_I.set_yticklabels(ylabels)
        ax_I.set_xlabel(f"Relative RA ({unit_tex})")
        ax_I.set_ylabel(f"Relative Dec ({unit_tex})")
        ax_I.set_title("Stokes I (TB)")
        colorbar(im_I, r"Brightness Temperature [$\mathrm{K}$]")

        ax_m = axes[row, 1]
        im_m = ax_m.imshow(pol_frac, cmap="winter", origin="lower", vmin=0, vmax=1)
        ax_m.quiver(
            x,
            y,
            a,
            b,
            headaxislength=20,
            headwidth=1,
            headlength=0.01,
            minlength=0,
            minshaft=1,
            width=0.01 * I_blur.shape[1],
            units="x",
            pivot="mid",
            color="k",
            angles="uv",
            scale=1.0 / thin if thin else 1.0,
        )
        ax_m.quiver(
            x,
            y,
            a,
            b,
            headaxislength=20,
            headwidth=1,
            headlength=0.01,
            minlength=0,
            minshaft=1,
            width=0.005 * I_blur.shape[1],
            units="x",
            pivot="mid",
            color="w",
            angles="uv",
            scale=1.1 / thin if thin else 1.0,
        )
        ax_m.set_xticks(xticks)
        ax_m.set_xticklabels(xlabels)
        ax_m.set_yticks(yticks)
        ax_m.set_yticklabels(ylabels)
        ax_m.set_xlabel(f"Relative RA ({unit_tex})")
        ax_m.set_ylabel(f"Relative Dec ({unit_tex})")
        ax_m.set_title(f"m above {int(args.pcut * 100)}% of I_max")
        colorbar(im_m, "m = sqrt(Q^2 + U^2) / I")

        label_text = dataset_label(data)
        for ax in (axes[row, 0], axes[row, 1]):
            ax.text(
                0.02,
                0.95,
                label_text,
                transform=ax.transAxes,
                va="top",
                ha="left",
                bbox=dict(facecolor="white", alpha=0.5, edgecolor="none"),
            )

    fig.tight_layout()
    fig.savefig(args.output, dpi=200)
    plt.close(fig)
    print(f"Saved figure to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
