#!/usr/bin/env python3
"""
Quick viewer for optical depth (tau) saved in ipole HDF5 outputs.

Usage:
  python scripts/show_tau.py path/to/output.h5 [--save tau.png] [--no-show]

It prints basic statistics and (optionally) shows/saves an image of tau.
"""
import argparse
import pathlib
import sys

import h5py
import numpy as np


def load_tau(h5path: pathlib.Path) -> np.ndarray:
    with h5py.File(h5path, "r") as f:
        if "tau" not in f:
            raise KeyError(f"Dataset 'tau' not found in {h5path}")
        tau = f["tau"][...]
    return tau


def summarize_tau(tau: np.ndarray, label: str = "tau") -> None:
    # Flatten ignoring NaNs if any
    flat = tau[np.isfinite(tau)].ravel()
    if flat.size == 0:
        print("All tau values are non-finite; nothing to summarize.")
        return
    p = np.percentile(flat, [0, 5, 50, 95, 100])
    mean = flat.mean()
    gt01 = (flat > 0.1).mean() * 100.0
    gt1 = (flat > 1.0).mean() * 100.0
    gt10 = (flat > 10.0).mean() * 100.0
    print(f"{label} shape={tau.shape} min/5%/med/95%/max=\n  {p[0]:.3g}  {p[1]:.3g}  {p[2]:.3g}  {p[3]:.3g}  {p[4]:.3g}")
    print(f"mean={mean:.3g}  frac(>0.1)={gt01:.2f}%  frac(>1)={gt1:.2f}%  frac(>10)={gt10:.2f}%")


def maybe_plot_tau(tau: np.ndarray, save: pathlib.Path | None, show: bool, title: str) -> None:
    try:
        import matplotlib.pyplot as plt  # Lazy import so script works without MPL
    except Exception as e:
        if save or show:
            print(f"matplotlib not available ({e}); skipping plotting.")
        return

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(tau.T, origin="lower", cmap="viridis")
    ax.set_title(title)
    ax.set_xlabel("pixel i")
    ax.set_ylabel("pixel j")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("tau")
    fig.tight_layout()

    if save is not None:
        fig.savefig(save, dpi=200)
        print(f"Saved tau image to: {save}")
    if show:
        plt.show()
    plt.close(fig)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("h5", type=pathlib.Path, help="Path to ipole output .h5 file")
    ap.add_argument("--save", type=pathlib.Path, default=None, help="Optional path to save a PNG of tau")
    ap.add_argument("--no-show", action="store_true", help="Do not display a window (useful on headless systems)")
    args = ap.parse_args(argv)

    tau = load_tau(args.h5)
    summarize_tau(tau, label=f"tau@{args.h5}")
    maybe_plot_tau(tau, save=args.save, show=not args.no_show, title=f"tau: {args.h5.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

