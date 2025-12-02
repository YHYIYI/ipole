#!/usr/bin/env python3
"""Plot v_net and CPabsfrac vs spin for each magnetic geometry, colored by disk_h.

Reads .h5 outputs, computes:
  v_net      = 100 * sum(V) / sum(I)
  CPabsfrac  = 100 * sum(|V|) / sum(I)

Layout: columns = geometries (combined/dipole/.../vertical), rows = metrics
  Row 1: v_net vs spin (a)
  Row 2: CPabsfrac vs spin (a)
Lines/markers: different colors for disk_h (H) values (e.g., 0.5, 0.3, 0.1).
If multiple files share the same (geometry, disk_h, spin), their metrics are averaged.

Example:
  python scripts/plot_vnet_by_geometry_h.py data/riaf/full_rt/h0.* --recursive --show
"""

from __future__ import annotations

import argparse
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

GEOMETRY_ORDER = ["combined", "dipole", "parabolic", "quadrupole", "radial", "toroidal", "vertical"]
SPIN_ORDER = [-0.94, -0.5, 0.0, 0.5, 0.94]
SGRA_VNET_LIMIT = (-1.5, -0.92)  # percent

H_COLORS = {
    0.5: "#1f77b4",
    0.3: "#ff7f0e",
    0.1: "#2ca02c",
}

SPIN_RE = re.compile(r"/a([+-]?)(\d+(?:\.\d+)?)")
H_RE = re.compile(r"h(\d+(?:\.\d+)?)")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="files/directories/globs to scan for .h5 outputs")
    parser.add_argument("--recursive", action="store_true", help="search directories recursively")
    parser.add_argument("--output", default="vnet_by_geom_h.png", help="output figure path")
    parser.add_argument("--show", action="store_true", help="display the figure after saving")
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
        elif p.is_file() and p.suffix == ".h5":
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


def parse_spin_and_h(path: Path) -> tuple[float | None, float | None]:
    text = str(path)
    spin = None
    h_val = None
    spin_match = SPIN_RE.search(text)
    if spin_match:
        sign = -1.0 if spin_match.group(1) == "-" else 1.0
        spin = sign * float(spin_match.group(2))
    h_match = H_RE.search(text)
    if h_match:
        h_val = float(h_match.group(1))
    return spin, h_val


def infer_geometry(path: Path) -> str | None:
    return GEOMETRY_BY_STEM.get(path.stem.lower())


def compute_metrics(path: Path) -> tuple[float, float]:
    with h5py.File(path, "r") as hfp:
        pol = np.array(hfp["pol"], dtype=np.float64)
    if pol.ndim != 3 or pol.shape[2] < 4:
        raise ValueError(f"{path} has unexpected 'pol' dataset shape {pol.shape}")
    # transpose to (nx, ny, stokes) to match other plotting utilities
    imagep = pol.transpose((1, 0, 2))
    I_map = imagep[:, :, 0]
    V_map = imagep[:, :, 3]
    I_sum = float(np.nansum(I_map))
    V_sum = float(np.nansum(V_map))
    Vabs_sum = float(np.nansum(np.abs(V_map)))
    if not np.isfinite(I_sum) or abs(I_sum) == 0.0:
        raise ValueError(f"{path}: invalid I_sum = {I_sum}")
    vnet = 100.0 * V_sum / I_sum
    cpabs = 100.0 * Vabs_sum / I_sum
    return vnet, cpabs


def prepare_data(files: list[Path]) -> dict[str, dict[float, dict[float, list[tuple[float, float]]]]]:
    # geometry -> h -> spin -> list of (vnet, cpabs)
    data: dict[str, dict[float, dict[float, list[tuple[float, float]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for file in files:
        geom = infer_geometry(file)
        if geom is None:
            continue
        spin, h_val = parse_spin_and_h(file)
        if spin is None or h_val is None:
            print(f"! 跳过（无法解析自旋/盘厚度）: {file}")
            continue
        try:
            vnet, cpabs = compute_metrics(file)
        except Exception as exc:
            print(f"! 处理 {file} 时出错: {exc}")
            continue
        data[geom][h_val][spin].append((vnet, cpabs))
    return data


def aggregate(data: dict[str, dict[float, dict[float, list[tuple[float, float]]]]]
              ) -> dict[str, dict[float, dict[float, tuple[float, float]]]]:
    agg: dict[str, dict[float, dict[float, tuple[float, float]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for geom, h_map in data.items():
        for h_val, spin_map in h_map.items():
            for spin, vals in spin_map.items():
                if not vals:
                    continue
                vnet_mean = float(np.mean([v for v, _ in vals]))
                cpabs_mean = float(np.mean([c for _, c in vals]))
                agg[geom][h_val][spin] = (vnet_mean, cpabs_mean)
    return agg


def plot_grid(agg: dict[str, dict[float, dict[float, tuple[float, float]]]], output: str, show: bool) -> None:
    if not agg:
        print("未收集到任何数据。")
        return
    geoms = [g for g in GEOMETRY_ORDER if g in agg]
    ncols = len(geoms)
    nrows = 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows), sharey=False, sharex=True)
    for col, geom in enumerate(geoms):
        top_ax = axes[0, col] if ncols > 1 else axes[0]
        bot_ax = axes[1, col] if ncols > 1 else axes[1]
        h_map = agg[geom]
        for h_val in sorted(h_map.keys()):
            color = H_COLORS.get(h_val, None)
            spins = [s for s in SPIN_ORDER if s in h_map[h_val]]
            if not spins:
                continue
            vnet_vals = [h_map[h_val][s][0] for s in spins]
            cpabs_vals = [h_map[h_val][s][1] for s in spins]
            label = f"H={h_val:g}"
            top_ax.plot(spins, vnet_vals, marker="o", label=label, color=color)
            bot_ax.plot(spins, cpabs_vals, marker="o", label=label, color=color)

        top_ax.axhline(0.0, color="black", linestyle=":", linewidth=0.8, alpha=0.6)
        top_ax.axhspan(SGRA_VNET_LIMIT[0], SGRA_VNET_LIMIT[1], color="gray", alpha=0.2)
        top_ax.set_title(geom)
        top_ax.set_ylabel(r"$v_{\mathrm{net}}$ [%]")
        bot_ax.set_xlabel("spin a")
        bot_ax.set_ylabel(r"$\langle |v| \rangle$ [%]")
        top_ax.set_ylim(-4, 4)
        bot_ax.set_ylim(0, 5)
        top_ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
        bot_ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    # shared legend (all h values)
    handles = []
    labels = []
    for h_val in sorted({h for geom in agg.values() for h in geom.keys()}):
        handles.append(plt.Line2D([0], [0], color=H_COLORS.get(h_val, "gray"), marker="o"))
        labels.append(f"H={h_val:g}")
    handles.append(Patch(facecolor="gray", alpha=0.2))
    labels.append("Sgr A* constraint (-1.5% to -0.92%)")
    fig.legend(handles, labels, loc="upper center", ncol=min(3, len(labels)), bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    fig.savefig(output, dpi=150, bbox_inches="tight")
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
    raw = prepare_data(files)
    agg = aggregate(raw)
    plot_grid(agg, args.output, args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
