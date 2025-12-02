#!/usr/bin/env python3
"""Batch helper to generate reversed-B RIAF runs with the supplied scalings.

Reads the aligned outputs to grab each geometry's (Ne_unit, Te_unit) pair and
invokes ipole with reverse_b_field enabled so the results land in the
``data/.../sub_reversed`` tree.

Example:
    ./scripts/run_riaf_reversed.py --dry-run
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import h5py


ROOT = Path(__file__).resolve().parents[1]

# Mapping between output file stem and magnetic field geometry.
GEOMETRY_BY_STEM = {
    "c": "combined",
    "d": "dipole",
    "p": "parabolic",
    "q": "quadrupole",
    "r": "radial",
    "t": "toroidal",
    "v": "vertical",
}


@dataclass(frozen=True)
class RunConfig:
    """Container for a single ipole run."""

    stem: str
    geometry: str
    ne_unit: float
    te_unit: float
    source: Path
    output: Path


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ipole",
        default="./ipole",
        help="path to the ipole executable (default: ./ipole relative to repo root)",
    )
    parser.add_argument(
        "--par",
        default="model/riaf/example.par",
        help="parameter file to use as baseline (default: model/riaf/example.par)",
    )
    parser.add_argument(
        "--source-dir",
        default="data/riaf/full_rt/a+0.94_h0.5_i150_sub_aligned",
        help="directory containing the aligned .h5 files to copy units from",
    )
    parser.add_argument(
        "--output-dir",
        default="data/riaf/full_rt/a+0.94_h0.5_i150_sub_reversed",
        help="destination directory for reversed-B outputs",
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        metavar="STEM",
        help="limit to specific file stems (choices: %(choices)s)",
        choices=sorted(GEOMETRY_BY_STEM),
        type=str.lower,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print commands without invoking ipole",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="re-run cases even if the output file already exists",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print progress information for each case",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def resolve_path(raw: str, base: Path) -> Path:
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path
    return (base / path).resolve()


def read_units(path: Path) -> tuple[float, float]:
    with h5py.File(path, "r") as hfp:
        units = hfp.get("header/units")
        if units is None:
            raise RuntimeError(f"{path} missing header/units group")
        try:
            ne_raw = units["Ne_unit"][()]
            te_raw = units["Te_unit"][()]
        except KeyError as exc:
            raise RuntimeError(f"{path} missing {exc.args[0]}") from exc
        return float(ne_raw), float(te_raw)


def collect_configs(args: argparse.Namespace) -> list[RunConfig]:
    source_dir = resolve_path(args.source_dir, ROOT)
    output_dir = resolve_path(args.output_dir, ROOT)
    stems = args.cases if args.cases is not None else list(GEOMETRY_BY_STEM)

    configs: list[RunConfig] = []
    for stem in stems:
        geometry = GEOMETRY_BY_STEM[stem]
        source_file = source_dir / f"{stem}.h5"
        if not source_file.exists():
            raise FileNotFoundError(f"source file missing: {source_file}")
        ne_unit, te_unit = read_units(source_file)
        output_file = output_dir / f"{stem}.h5"
        configs.append(
            RunConfig(
                stem=stem,
                geometry=geometry,
                ne_unit=ne_unit,
                te_unit=te_unit,
                source=source_file,
                output=output_file,
            )
        )
    return configs


def format_value(value: float) -> str:
    return f"{value:g}"


def format_command(cmd: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in cmd)


def run_case(
    config: RunConfig,
    *,
    ipole_path: Path,
    par_file: Path,
    cwd: Path,
    dry_run: bool,
    overwrite: bool,
    verbose: bool,
) -> None:
    if config.output.exists() and not overwrite:
        if verbose:
            print(f"[{config.stem}] skipping existing {config.output}")
        return

    config.output.parent.mkdir(parents=True, exist_ok=True)
    overrides = {
        "outfile": str(config.output),
        "reverse_b_field": "1",
        "b_geometry": config.geometry,
        "Ne_unit": format_value(config.ne_unit),
        "Te_unit": format_value(config.te_unit),
    }

    cmd = [str(ipole_path), "-par", str(par_file)]
    cmd.extend(f"--{key}={value}" for key, value in overrides.items())

    if dry_run or verbose:
        print(f"[{config.stem}] {format_command(cmd)}")
    if dry_run:
        return

    subprocess.run(cmd, cwd=cwd, check=True)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        configs = collect_configs(args)
    except (FileNotFoundError, RuntimeError) as err:
        print(f"error: {err}")
        return 1

    ipole_path = resolve_path(args.ipole, ROOT)
    par_file = resolve_path(args.par, ROOT)

    for config in configs:
        try:
            run_case(
                config,
                ipole_path=ipole_path,
                par_file=par_file,
                cwd=ROOT,
                dry_run=args.dry_run,
                overwrite=args.overwrite,
                verbose=args.verbose,
            )
        except subprocess.CalledProcessError as err:
            print(f"[{config.stem}] ipole exited with {err.returncode}")
            return err.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
