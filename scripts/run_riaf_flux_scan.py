#!/usr/bin/env python3
"""Tune Ne_unit per spin/geometry combo so ipole outputs ~2.4 Jy total flux.

For each requested (spin, magnetic geometry), this script:

1. Chooses an initial Ne_unit guess (default values taken from aligned runs).
2. Runs ipole with reverse_b_field disabled, thetacam=10deg (configurable),
   Te_unit fixed at 3e11 (configurable), and writes to the aligned directory
   `data/riaf/full_rt/a{spin}_h0.5_i10_sub_aligned/{stem}.h5` by default.
3. Reads the reported `Ftot` Jy from ipole stdout and rescales Ne_unit until
   the flux is within ±5% of 2.4 Jy (all options configurable).

Example:
    ./scripts/run_riaf_flux_scan.py --geometries combined dipole --dry-run
"""

from __future__ import annotations

import argparse
import math
import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


ROOT = Path(__file__).resolve().parents[1]

GEOMETRY_TO_STEM = {
    "combined": "c",
    "dipole": "d",
    "parabolic": "p",
    "quadrupole": "q",
    "radial": "r",
    "toroidal": "t",
    "vertical": "v",
}

# Initial guesses (Ne_unit) gleaned from existing aligned runs.
DEFAULT_NE_BY_GEOM = {
    "combined": 3.7e7,
    "dipole": 2.0e7,
    "parabolic": 3.0e7,
    "quadrupole": 5.0e7,
    "radial": 5.0e7,
    "toroidal": 1.7e7,
    "vertical": 1.9e7,
}

DEFAULT_SPINS = [-0.94, -0.5, 0.0, 0.5, 0.94]


@dataclass
class CaseResult:
    spin: float
    geometry: str
    ne_unit: float
    flux: float
    outfile: Path
    iterations: int


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ipole",
        default="./ipole",
        help="path to ipole executable (default: ./ipole relative to repo root)",
    )
    parser.add_argument(
        "--par",
        default="model/riaf/example.par",
        help="baseline parameter file (default: model/riaf/example.par)",
    )
    parser.add_argument(
        "--spins",
        nargs="+",
        type=float,
        default=DEFAULT_SPINS,
        metavar="A",
        help="list of dimensionless spins a (default: %(default)s)",
    )
    parser.add_argument(
        "--geometries",
        nargs="+",
        default=sorted(GEOMETRY_TO_STEM),
        choices=sorted(GEOMETRY_TO_STEM),
        metavar="GEOM",
        help="magnetic geometries to sample (default: %(default)s)",
    )
    parser.add_argument(
        "--target-flux",
        type=float,
        default=2.4,
        help="desired total flux Ftot [Jy] (default: %(default)s)",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.05,
        help="relative tolerance on Ftot (default: ±5%%)",
    )
    parser.add_argument(
        "--max-iters",
        type=int,
        default=6,
        help="maximum ipole evaluations per case (default: %(default)s)",
    )
    parser.add_argument(
        "--theta",
        type=float,
        default=10.0,
        help="camera polar angle in degrees (thetacam override, default: 10)",
    )
    parser.add_argument(
        "--te-unit",
        type=float,
        default=3e11,
        help="Te_unit override (default: %(default)g)",
    )
    parser.add_argument(
        "--output-template",
        default="data/riaf/full_rt/{spin_tag}_h0.5_i10_sub_aligned/{stem}.h5",
        help="outfile template (default: %(default)s)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print commands without running ipole",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="recreate outputs even if files exist",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print flux after each iteration",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def format_spin_tag(spin: float) -> str:
    if spin > 0:
        return f"a+{spin:g}"
    if spin < 0:
        return f"a{spin:g}"
    return "a0"


def build_outfile(template: str, spin: float, stem: str) -> Path:
    spin_tag = format_spin_tag(spin)
    rel = template.format(spin_tag=spin_tag, stem=stem)
    path = Path(rel)
    if not path.is_absolute():
        path = (ROOT / path).resolve()
    return path


def parse_flux(output: str) -> float:
    match = re.search(r"Ftot:\s*([0-9.+-Ee]+)\s*Jy", output)
    if not match:
        raise RuntimeError("Could not parse total flux from ipole output.")
    return float(match.group(1))


def format_command(cmd: Sequence[str]) -> str:
    return " ".join(shlex.quote(part) for part in cmd)


def run_ipole(
    *,
    ipole_path: Path,
    par_file: Path,
    outfile: Path,
    spin: float,
    geometry: str,
    ne_unit: float,
    te_unit: float,
    thetacam: float,
    dry_run: bool,
    verbose: bool,
) -> float | None:
    overrides = {
        "outfile": str(outfile),
        "a": f"{spin:g}",
        "b_geometry": geometry,
        "reverse_b_field": "0",
        "Ne_unit": f"{ne_unit:g}",
        "Te_unit": f"{te_unit:g}",
        "thetacam": f"{thetacam:g}",
    }
    cmd = [str(ipole_path), "-par", str(par_file)]
    cmd.extend(f"--{key}={value}" for key, value in overrides.items())
    if dry_run:
        print(format_command(cmd))
        return None
    outfile.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    combined = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0:
        raise RuntimeError(
            f"ipole failed (a={spin:g}, geom={geometry}, Ne={ne_unit:g}):\n{combined}"
        )
    flux = parse_flux(combined)
    if verbose:
        print(f"[a={spin:g} geom={geometry}] Ne_unit={ne_unit:.3e}, Ftot={flux:.4f} Jy")
    return flux


def tune_case(
    *,
    ipole_path: Path,
    par_file: Path,
    spin: float,
    geometry: str,
    initial_ne: float,
    te_unit: float,
    thetacam: float,
    outfile: Path,
    target_flux: float,
    tolerance: float,
    max_iters: int,
    dry_run: bool,
    overwrite: bool,
    verbose: bool,
) -> CaseResult | None:
    if outfile.exists() and not overwrite and not dry_run:
        if verbose:
            print(f"[a={spin:g} geom={geometry}] skipping existing {outfile}")
        return None

    ne_unit = initial_ne
    flux = None
    for iteration in range(1, max_iters + 1):
        flux = run_ipole(
            ipole_path=ipole_path,
            par_file=par_file,
            outfile=outfile,
            spin=spin,
            geometry=geometry,
            ne_unit=ne_unit,
            te_unit=te_unit,
            thetacam=thetacam,
            dry_run=dry_run,
            verbose=verbose,
        )
        if dry_run:
            return None
        assert flux is not None
        rel_err = abs(flux - target_flux) / target_flux
        if rel_err <= tolerance:
            return CaseResult(
                spin=spin,
                geometry=geometry,
                ne_unit=ne_unit,
                flux=flux,
                outfile=outfile,
                iterations=iteration,
            )
        if flux <= 0.0:
            raise RuntimeError(
                f"Non-positive flux ({flux}) encountered for Ne_unit={ne_unit}"
            )
        scale = target_flux / flux
        ne_unit = max(1e6, min(1e9, ne_unit * scale))

    raise RuntimeError(
        f"Failed to reach target for a={spin:g}, geom={geometry} within {max_iters} iterations "
        f"(last flux {flux:.3f} Jy, target {target_flux} Jy)."
    )


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    ipole_path = Path(args.ipole).expanduser()
    if not ipole_path.is_absolute():
        ipole_path = (ROOT / ipole_path).resolve()
    par_file = Path(args.par).expanduser()
    if not par_file.is_absolute():
        par_file = (ROOT / par_file).resolve()

    results: list[CaseResult] = []
    for spin in args.spins:
        for geometry in args.geometries:
            stem = GEOMETRY_TO_STEM[geometry]
            outfile = build_outfile(args.output_template, spin, stem)
            initial_ne = DEFAULT_NE_BY_GEOM.get(geometry, 3.0e7)
            try:
                result = tune_case(
                    ipole_path=ipole_path,
                    par_file=par_file,
                    spin=spin,
                    geometry=geometry,
                    initial_ne=initial_ne,
                    te_unit=args.te_unit,
                    thetacam=args.theta,
                    outfile=outfile,
                    target_flux=args.target_flux,
                    tolerance=args.tolerance,
                    max_iters=args.max_iters,
                    dry_run=args.dry_run,
                    overwrite=args.overwrite,
                    verbose=args.verbose,
                )
            except RuntimeError as err:
                print(f"error: {err}")
                return 1
            if result is not None:
                results.append(result)

    if args.dry_run:
        return 0

    if results:
        print("\nSummary (target {:.3f} Jy ±{:.1%}):".format(args.target_flux, args.tolerance))
        for res in results:
            tag = format_spin_tag(res.spin)
            print(
                f"{tag} {res.geometry:10s} -> {res.outfile}: "
                f"Ftot={res.flux:.3f} Jy, Ne_unit={res.ne_unit:.3e} "
                f"({res.iterations} iter)"
            )
    else:
        print("No cases were run (all outputs already existed?).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
