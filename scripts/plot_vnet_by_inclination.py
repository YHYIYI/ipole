#!/usr/bin/env python3
"""Visualize v_net across spins, inclinations, and magnetic geometries.

Given a directory (or list of files/patterns), this script scans for ipole
outputs (.h5), computes the net circular polarization

    v_net = 100 * sum(V) / sum(I)   [%]

and arranges panels by inclination angle.  Within each panel, the y-axis
lists spin values (-0.94 ... +0.94), the x-axis is v_net (percent), and each
magnetic geometry is plotted as a separate line/marker so you can compare
how v_net varies with spin for that inclination.

Example:
    python scripts/plot_vnet_by_inclination.py data/riaf/full_rt/a+0.94_h0.5_i*_sub_aligned
"""

from __future__ import annotations

import argparse
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import h5py
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


GEOMETRY_BY_STEM = {
    "c": "combined",
    "d": "dipole",
    "p": "parabolic",
    "q": "quadrupole",
    "r": "radial",
    "t": "toroidal",
    "v": "vertical",
}

# Use a consistent order + color per geometry for readability.
GEOMETRY_ORDER = ["combined", "dipole", "parabolic", "quadrupole", "radial", "toroidal", "vertical"]
GEOMETRY_COLORS = {
    "combined": "#1f77b4",
    "dipole": "#ff7f0e",
    "parabolic": "#2ca02c",
    "quadrupole": "#d62728",
    "radial": "#9467bd",
    "toroidal": "#8c564b",
    "vertical": "#e377c2",
}

SPIN_ORDER = [-0.94, -0.5, 0.0, 0.5, 0.94]
SGRA_VNET_LIMIT = (-1.5, -0.92)  # percent


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="+",
        help="files/directories/globs to scan for .h5 outputs",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="search directories recursively (default: only depth=1)",
    )
    parser.add_argument(
        "--columns",
        type=int,
        default=3,
        help="number of subplot columns (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        default="vnet_by_inclination.png",
        help="where to save the composite figure (default: %(default)s)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="display the figure window instead of closing immediately",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def gather_files(paths: list[str], recursive: bool) -> list[Path]:
    results: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        p = Path(raw).expanduser()
        matches: list[Path] = []
        if p.is_dir():
            pattern = "**/*.h5" if recursive else "*.h5"
            matches = sorted(p.glob(pattern))
        elif p.is_file():
            matches = [p]
        else:
            matches = sorted(Path(".").glob(raw))
            matches = [m for m in matches if m.suffix == ".h5"]
        for m in matches:
            resolved = m.resolve()
            if resolved not in seen:
                seen.add(resolved)
                results.append(resolved)
    return results


def parse_spin_inclination(path: Path) -> tuple[float | None, float | None]:
    text = str(path)
    spin = None
    inc = None
    spin_match = re.search(r"/a([+-]?)([0-9.]+)_h", text)
    if spin_match:
        sign = -1.0 if spin_match.group(1) == "-" else 1.0
        value = float(spin_match.group(2))
        spin = sign * value
    inc_match = re.search(r"_i([0-9.]+)", text)
    if inc_match:
        inc = float(inc_match.group(1))
    return spin, inc


def infer_geometry(path: Path) -> str | None:
    stem = path.stem.lower()
    return GEOMETRY_BY_STEM.get(stem)


def compute_vnet(path: Path) -> float:
    with h5py.File(path, "r") as hfp:
        pol = np.array(hfp["pol"], dtype=np.float64)
    if pol.ndim != 3 or pol.shape[2] < 4:
        raise ValueError(f"{path} has unexpected 'pol' dataset shape {pol.shape}")
    # Match scripts/plot_v_only.py: transpose to (nx, ny, stokes)
    imagep = pol.transpose((1, 0, 2))
    I_map = imagep[:, :, 0]
    V_map = imagep[:, :, 3]
    I_sum = float(np.nansum(I_map))
    V_sum = float(np.nansum(V_map))
    if not np.isfinite(I_sum) or abs(I_sum) == 0.0:
        raise ValueError(f"{path}: invalid I_sum = {I_sum}")
    # Same definition as CPfrac = 100 * Vtot / Ftot printed by src/main.c
    vnet_pct = 100 *V_sum / I_sum
    return vnet_pct


def prepare_data(files: list[Path]) -> dict[float, dict[str, dict[float, float]]]:
    data: dict[float, dict[str, dict[float, float]]] = defaultdict(lambda: defaultdict(dict))
    for file in files:
        try:
            spin, inc = parse_spin_inclination(file)
            geom = infer_geometry(file)
            if spin is None or inc is None or geom is None:
                print(f"! 跳过（无法解析自旋/倾角/磁场几何）: {file}")
                continue
            vnet = compute_vnet(file)
        except Exception as exc:
            print(f"! 处理 {file} 时出错: {exc}")
            continue
        data[inc][geom][spin] = vnet
    return data


def plot_grid(
    data: dict[float, dict[str, dict[float, float]]],
    columns: int,
    output: str,
    show: bool,
    max_abs_vnet: float,
) -> None:
    if not data:
        print("未收集到任何 v_net 数据。")
        return
    inclinations = sorted(data.keys())
    ncols = max(1, columns)
    nrows = math.ceil(len(inclinations) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows), sharex=True, sharey=True)
    if nrows == 1 and ncols == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = np.array([axes])
    elif ncols == 1:
        axes = axes[:, np.newaxis]

    for idx, inc in enumerate(inclinations):
        r = idx // ncols
        c = idx % ncols
        ax = axes[r, c]
        inc_data = data[inc]
        for geom in GEOMETRY_ORDER:
            if geom not in inc_data:
                continue
            geom_data = inc_data[geom]
            spins = [s for s in SPIN_ORDER if s in geom_data]
            if not spins:
                continue
            y = spins
            x = [geom_data[s] for s in spins]
            color = GEOMETRY_COLORS.get(geom)
            ax.plot(x, y, marker="o", label=geom, color=color, linewidth=1.6)
        # shade observed Sgr A* constraint
        ax.axvspan(SGRA_VNET_LIMIT[0], SGRA_VNET_LIMIT[1], color="gray", alpha=0.2)
        ax.axvline(0.0, color="black", linestyle=":", linewidth=0.8, alpha=0.6)
        ax.set_title(rf"$i = {inc:g}^\circ$")
        ax.set_xlabel(r"$v_{\mathrm{net}}$ [%]")
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
        ax.set_yticks(SPIN_ORDER)
        ax.set_ylim(min(SPIN_ORDER) - 0.1, max(SPIN_ORDER) + 0.1)
        if max_abs_vnet > 0:
            ax.set_xlim(-max_abs_vnet, max_abs_vnet)
    # hide unused axes
    total = nrows * ncols
    for idx in range(len(inclinations), total):
        r = idx // ncols
        c = idx % ncols
        axes[r, c].set_visible(False)

    axes[0, 0].set_ylabel("spin a")
    handles = []
    labels = []
    for geom in GEOMETRY_ORDER:
        handles.append(plt.Line2D([0], [0], color=GEOMETRY_COLORS.get(geom, "gray"), marker="o"))
        labels.append(geom)
    handles.append(Patch(facecolor="gray", alpha=0.2))
    labels.append("Sgr A* constraint (-1.5% to -0.92%)")
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(output, dpi=150)
    print(f"图像已保存: {output}")
    if show:
        plt.show()
    plt.close(fig)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    files = gather_files(args.paths, args.recursive)
    if not files:
        print("未找到任何 .h5 文件。")
        return 1
    data = prepare_data(files)
    max_abs_vnet = max(
        (abs(v) for incl in data.values() for geom in incl.values() for v in geom.values()),
        default=0.0,
    )
    plot_grid(data, args.columns, args.output, args.show, max_abs_vnet or 1.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
