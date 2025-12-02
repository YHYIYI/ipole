#!/usr/bin/env python3
"""
Compute CPabsfrac for every .h5 file inside a directory tree.

CPabsfrac = 100 * sum(|V|) / sum(I), where I and V are the Stokes parameters
stored in the `pol` dataset produced by ipole.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np


SMALL = 1e-30


def iter_h5_files(targets: Iterable[Path]) -> Iterable[Path]:
    """
    Yield every .h5 file referenced by `targets`, where a target may be
    either a file or a directory. Duplicates are suppressed.
    """
    seen = set()
    for target in targets:
        if not target.exists():
            print(f"! path does not exist: {target}")
            continue

        if target.is_file():
            if target.suffix != ".h5":
                print(f"! skipping non-h5 file: {target}")
                continue
            resolved = target.resolve()
            if resolved not in seen:
                seen.add(resolved)
                yield resolved
            continue

        # Directory: collect all .h5 files recursively
        for h5_path in sorted(target.resolve().rglob("*.h5")):
            if h5_path not in seen:
                seen.add(h5_path)
                yield h5_path


def compute_cpabsfrac(h5_path: Path) -> float:
    """Return CPabsfrac (%) computed from the Stokes I and V images."""
    with h5py.File(h5_path, "r") as h5_file:
        pol = np.array(h5_file["pol"], dtype=np.float64)

    I = pol[..., 0]
    V = pol[..., 3]
    total_I = np.sum(I, dtype=np.float64)
    if np.abs(total_I) < SMALL:
        return np.nan
    total_abs_V = np.sum(np.abs(V), dtype=np.float64)
    return 100.0 * total_abs_V / total_I


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute CPabsfrac for every .h5 file under a directory."
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="One or more directories or .h5 files to scan.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    files_found = False
    for h5_path in iter_h5_files(args.paths):
        files_found = True
        cpabsfrac = compute_cpabsfrac(h5_path)
        if np.isnan(cpabsfrac):
            print(f"{h5_path}: CPabsfrac undefined (total I is ~0)")
        else:
            print(f"{h5_path}: CPabsfrac = {cpabsfrac:.6g}%")

    if not files_found:
        print("No .h5 files found in the provided paths.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
