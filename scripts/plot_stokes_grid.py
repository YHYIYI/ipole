#!/usr/bin/env python3
"""Plot Stokes I, V, fractional LP, and fractional CP from ipole .h5 files.

Each HDF5 file contributes a single row of four panels laid out as
``[I | V | LP | CP]``. The I panel shows brightness temperature with
polarization ticks drawn wherever both the total intensity and linear
polarization fractions exceed user-specified thresholds. The same quiver
overlay is replicated on the LP panel. The CP panel displays V/I using the
same mask to highlight where circular polarization is significant.

Example usage
-------------
    $ python plot_ivlp_cp.py im001.h5 --pcut 0.05 --mcut 0.01 --nvec 20

"""

from __future__ import annotations

import argparse
import sys
from math import log, sqrt
from pathlib import Path
from typing import Iterable, Tuple

import h5py
import matplotlib
import numpy as np
from scipy.ndimage import gaussian_filter


CLIGHT_CGS = 2.99792458e10  # cm/s
KB_CGS = 1.380649e-16  # erg/K
RAD_PER_UAS = 4.84813681109536e-12  # radians in one microarcsecond

FOV_UNITS = "muas"  # can be set to "muas" or "M" (case sensitive)
SMALL = 1e-30


def format_spin(spin: float | None) -> str:
    """Return a concise string representation of the spin parameter."""

    if spin is None:
        return "a=?"
    if np.isclose(spin, 0.0):
        return "a=0"
    return f"a={spin:g}"


def dataset_label(data: dict) -> str:
    """Return a label combining filename and spin for plot annotations."""

    fname = Path(data["fname"]).name
    return f"{fname} | {format_spin(data.get('a'))}"


def fov_unit_tex(units: str) -> str:
    """Return a LaTeX-ready unit string for FOV units."""

    if units == "muas":
        return r"$\mu$as"
    if units == "M":
        return r"$M$"
    return units


def ticks(axisdim: int, psize: float, nticks: int = 8) -> Tuple[np.ndarray, np.ndarray]:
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
    formatted = np.array([_format_tick_label(val) for val in ticklabels], dtype=object)
    return ticklocs, formatted


def _format_tick_label(value: float) -> str:
    """Format tick labels without trailing decimals when unnecessary."""

    if np.isclose(value, 0.0):
        return "0"
    text = f"{value:.1f}".rstrip("0").rstrip(".")
    return text or "0"



def colorbar(mappable, label: str | None = None):
    """Colorbar helper mirroring the axes_grid1 pattern with optional labeling."""

    from mpl_toolkits.axes_grid1 import make_axes_locatable

    ax = mappable.axes
    fig = ax.figure
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    cb = fig.colorbar(mappable, cax=cax)
    if label is not None:
        cb.set_label(label)
    return cb


def load_stokes(fname: Path) -> dict:
    """Read Stokes parameters and metadata from an ipole .h5 file."""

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
        "fov_muas": fov_muas,
        "a": spin_param,
    }


def blur_image(I: np.ndarray, psize_rad: float, fwhm_muas: float) -> np.ndarray:
    """Apply Gaussian blur with FWHM specified in microarcseconds."""

    if fwhm_muas <= 0:
        return I.copy()
    fwhm_rad = fwhm_muas * RAD_PER_UAS
    fwhm_pix = fwhm_rad / psize_rad
    sigma_pix = fwhm_pix / (2.0 * sqrt(2.0 * log(2.0)))
    if sigma_pix <= 0:
        return I.copy()
    return gaussian_filter(I, sigma=sigma_pix)


def fractional_linear_polarization(I: np.ndarray, Q: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Return |P| / I with NaNs replaced by zeros."""

    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.abs(Q + 1j * U) / I
    m[~np.isfinite(m)] = 0.0
    return m


def fractional_circular_polarization(I: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Return V / I with NaNs replaced by zeros."""

    with np.errstate(divide="ignore", invalid="ignore"):
        cp = V / I
    cp[~np.isfinite(cp)] = 0.0
    return cp


def polarization_vectors(
    I: np.ndarray,
    Q: np.ndarray,
    U: np.ndarray,
    mask: np.ndarray,
    nvec: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Return subsampled coordinates and vector components for quiver plots."""

    ny, nx = I.shape
    if nvec <= 0:
        thin = max(1, nx)
    else:
        thin = max(1, nx // nvec)
    if not np.any(mask):
        return np.array([]), np.array([]), np.array([]), np.array([]), thin

    yy_idx, xx_idx = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    chi = 0.5 * np.angle(Q + 1j * U)
    a = -np.sin(chi)
    b = np.cos(chi)

    mask_sparse = mask[::thin, ::thin]
    if not np.any(mask_sparse):
        return np.array([]), np.array([]), np.array([]), np.array([]), thin
    x = xx_idx[::thin, ::thin][mask_sparse]
    y = yy_idx[::thin, ::thin][mask_sparse]
    a = a[::thin, ::thin][mask_sparse]
    b = b[::thin, ::thin][mask_sparse]
    return x, y, a, b, thin


def draw_quiver_overlay(ax, x, y, a, b, thin, side: str = "white"):
    """Draw double-layered polarization ticks for clarity."""

    if x.size == 0:
        return
    base_width = 0.01 if side == "white" else 0.015
    width = base_width * ax.images[0].get_array().shape[1]
    colors = ["k", "w"] if side == "white" else ["w", "k"]
    widths = [width, width * 0.5]
    scales = [1.0 / thin if thin else 1.0, 1.1 / thin if thin else 1.0]
    for color, w, scale in zip(colors, widths, scales):
        ax.quiver(
            x,
            y,
            a,
            b,
            headaxislength=20,
            headwidth=1,
            headlength=0.01,
            minlength=0,
            minshaft=1,
            width=w,
            units="x",
            pivot="mid",
            color=color,
            angles="uv",
            scale=scale,
        )


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "h5_inputs",
        nargs="+",
        help="ipole .h5 image files or directories containing .h5 files",
    )
    parser.add_argument("--output", default="ivlp_cp.png", help="name of the saved figure")
    parser.add_argument(
        "--fwhm",
        type=float,
        default=0.0,
        help="Gaussian blur FWHM in microarcseconds (applied to all Stokes maps)",
    )
    parser.add_argument(
        "--pcut",
        type=float,
        default=0.05,
        help="draw vectors where I > pcut * I_max (applied after smoothing)",
    )
    parser.add_argument(
        "--mcut",
        type=float,
        default=0.01,
        help="draw vectors where |P|/I > mcut in addition to the I cut",
    )
    parser.add_argument(
        "--nvec",
        type=int,
        default=20,
        help="approximate number of polarization vectors across the image width",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="display the generated figure interactively in addition to saving",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="search directories recursively for .h5 files",
    )
    return parser.parse_args(argv)


def gather_h5_files(inputs: Iterable[Path], recursive: bool) -> list[Path]:
    """Expand provided paths into a sorted list of .h5 files."""

    h5_files: list[Path] = []
    seen: set[Path] = set()
    for supplied in inputs:
        if not supplied.exists():
            print(f"! input not found: {supplied}", file=sys.stderr)
            continue
        if supplied.is_dir():
            pattern = "**/*.h5" if recursive else "*.h5"
            matches = sorted(supplied.glob(pattern))
            if not matches:
                print(f"! no .h5 files found in directory: {supplied}", file=sys.stderr)
            for match in matches:
                resolved = match.resolve()
                if resolved not in seen:
                    h5_files.append(resolved)
                    seen.add(resolved)
            continue

        if supplied.suffix.lower() != ".h5":
            print(f"! skipping non-.h5 input: {supplied}", file=sys.stderr)
            continue

        resolved = supplied.resolve()
        if resolved in seen:
            continue
        h5_files.append(resolved)
        seen.add(resolved)

    return h5_files


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    if not args.show:
        matplotlib.use("agg")
    import matplotlib.pyplot as plt  # nosec B403 - needed after backend selection

    inputs = [Path(path) for path in args.h5_inputs]
    h5_files = gather_h5_files(inputs, args.recursive)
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
        print(f"  spin parameter: {format_spin(data.get('a'))}")
        datasets.append(data)

    if not datasets:
        print("No valid .h5 files to process.", file=sys.stderr)
        return 1

    nfiles = len(datasets)
    fig, axes = plt.subplots(nfiles, 4, figsize=(16, 4 * nfiles), squeeze=False)

    for row, data in enumerate(datasets):
        label_text = dataset_label(data)
        I_blur = blur_image(data["I"], data["psize_rad"], args.fwhm)
        Q_blur = blur_image(data["Q"], data["psize_rad"], args.fwhm)
        U_blur = blur_image(data["U"], data["psize_rad"], args.fwhm)
        V_blur = blur_image(data["V"], data["psize_rad"], args.fwhm)

        lin_frac = fractional_linear_polarization(I_blur, Q_blur, U_blur)
        circ_frac = fractional_circular_polarization(I_blur, V_blur)
        mask = (I_blur > args.pcut * np.nanmax(I_blur)) & (lin_frac > args.mcut)

        x, y, a, b, thin = polarization_vectors(I_blur, Q_blur, U_blur, mask, args.nvec)

        psize_muas = data["psize_rad"] / RAD_PER_UAS
        xticks, xlabels = ticks(I_blur.shape[1], psize_muas)
        yticks, ylabels = ticks(I_blur.shape[0], psize_muas)
        unit_tex = fov_unit_tex(FOV_UNITS)

        # Panel 1: Stokes I brightness temperature with quivers
        ax_I = axes[row, 0]
        I_tb = I_blur * data["tb_factor"]
        Ivmax = I_tb.max() / np.sqrt(1.5)
        im_I = ax_I.imshow(I_tb, cmap="afmhot",vmin=0.0,vmax=50e9,origin="lower")
        draw_quiver_overlay(ax_I, x, y, a, b, thin)

        ax_I.set_xticks(xticks)
        ax_I.set_xticklabels(xlabels)
        ax_I.set_yticks(yticks)
        ax_I.set_yticklabels(ylabels)
        ax_I.set_xlabel(f"Relative RA ({unit_tex})")
        ax_I.set_ylabel(f"-Relative Dec ({unit_tex})")
        ax_I.set_title("Stokes I (T$_b$)")
        colorbar(im_I, r"Brightness Temperature [$\mathrm{K}$]")

        # Panel 2: Stokes V (masked where LP is weak)
        ax_V = axes[row, 1]
        V_tb = V_blur * data["tb_factor"]
        V_masked = V_tb.copy()
        V_masked[~mask] = np.nan
        im_V = ax_V.imshow(V_masked, cmap="bwr", vmin=-10e9,vmax=10e9,origin="lower")
        ax_V.set_xticks([])
        ax_V.set_yticks([])
        ax_V.set_title("Stokes V")
        colorbar(im_V, r"Brightness Temperature [$\mathrm{K}$]")

        total_I = float(np.nansum(data["I"]))
        total_V = float(np.nansum(data["V"]))
        total_abs_V = float(np.nansum(np.abs(data["V"])))
        if (
            np.isfinite(total_I)
            and np.isfinite(total_V)
            and np.isfinite(total_abs_V)
            and np.abs(total_I) > SMALL
        ):
            abs_v_pct = 100.0 * total_abs_V / total_I
            v_net_pct = 100.0 * total_V / total_I
            cp_stats = (
                rf"$\langle |v| \rangle = {abs_v_pct:.3g}\,\%$\n"
                rf"$v_{{\mathrm{{net}}}} = {v_net_pct:.3g}\,\%$"
            )
        else:
            cp_stats = r"$\langle |v| \rangle,\ v_{\mathrm{net}} = \mathrm{N/A}$"
        ax_V.text(
            0.02,
            0.02,
            cp_stats,
            transform=ax_V.transAxes,
            ha="left",
            va="bottom",
            color="w",
            fontsize=10,
            bbox=dict(facecolor="black", alpha=0.45, edgecolor="none", pad=2),
        )

        # Panel 3: Fractional linear polarization with vectors
        ax_LP = axes[row, 2]
        lin_frac_masked = lin_frac.copy()
        lin_frac_masked[~mask] = np.nan
        im_LP = ax_LP.imshow(lin_frac_masked, cmap='jet', origin="lower", vmin=0, vmax=1)
        # draw_quiver_overlay(ax_LP, x, y, a, b, thin)
        ax_LP.set_xticks([])
        ax_LP.set_yticks([])
        ax_LP.set_title("LP")
        colorbar(im_LP)

        # Panel 4: Fractional circular polarization V/I
        ax_CP = axes[row, 3]
        circ_frac_masked = circ_frac.copy()
        circ_frac_masked[~mask] = np.nan
        im_CP = ax_CP.imshow(circ_frac_masked, cmap="seismic", origin="lower", vmin=-1, vmax=1)
        ax_CP.set_xticks([])
        ax_CP.set_yticks([])
        ax_CP.set_title("CP")
        colorbar(im_CP)

        for ax in axes[row, :]:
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
    if args.show:
        plt.show()
    plt.close(fig)
    print(f"Saved figure to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
