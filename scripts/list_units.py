#!/usr/bin/env python3
"""List Ne_unit and Te_unit metadata from ipole .h5 files under a path."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import h5py


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="+",
        help="files or directories to scan for .h5 outputs",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="search directories recursively (default: only top level)",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def gather_files(paths: Iterable[str], recursive: bool) -> list[Path]:
    """Expand supplied paths into a sorted list of .h5 files."""

    results: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        p = Path(raw).expanduser()
        if not p.exists():
            print(f"! path not found: {p}", file=sys.stderr)
            continue
        if p.is_dir():
            pattern = "**/*.h5" if recursive else "*.h5"
            for match in sorted(p.glob(pattern)):
                resolved = match.resolve()
                if resolved not in seen:
                    results.append(resolved)
                    seen.add(resolved)
            continue
        if p.suffix.lower() != ".h5":
            print(f"! skipping non-.h5 input: {p}", file=sys.stderr)
            continue
        resolved = p.resolve()
        if resolved in seen:
            continue
        results.append(resolved)
        seen.add(resolved)
    return results


def read_units(path: Path) -> tuple[float | None, float | None]:
    """Return (Ne_unit, Te_unit) from header/units/, None if missing."""

    with h5py.File(path, "r") as hfp:
        units = hfp.get("header/units")
        if units is None:
            return None, None
        ne_val = units.get("Ne_unit")
        te_val = units.get("Te_unit")
        ne = float(ne_val[()]) if ne_val is not None else None
        te = float(te_val[()]) if te_val is not None else None
        return ne, te


def format_value(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:g}"


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    files = gather_files(args.paths, args.recursive)
    if not files:
        print("No .h5 files found.", file=sys.stderr)
        return 1

    print("file,Ne_unit,Te_unit")
    for h5file in files:
        try:
            ne_unit, te_unit = read_units(h5file)
        except OSError as err:
            print(f"{h5file},ERROR:{err},ERROR:{err}", file=sys.stderr)
            continue
        print(f"{h5file},{format_value(ne_unit)},{format_value(te_unit)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
