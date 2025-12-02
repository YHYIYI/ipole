#!/usr/bin/env python3
"""Flux-calibrated ipole runs across spins, inclinations, and B geometries.

For each combination of
    - spin a ∈ {-0.94, -0.5, 0, +0.5, +0.94}
    - inclination i ∈ {10, 30, 50, 70, 90, 110, 130, 150, 170} degrees
    - magnetic geometry ∈ {combined, dipole, parabolic, quadrupole, radial, toroidal, vertical}

this helper:
 1. Uses ipole with the provided baseline parameter file.
 2. Sets Te_unit≈4e11 and adjusts Ne_unit (starting at 4e7) so the total flux Ftot
    hits 2.4 Jy within ±5%.
 3. Writes outputs to paths like
    data/riaf/full_rt/a+0.94_h0.5_i10_sub_aligned/c.h5
    (spin/inclination/geometry encoded in the filename).

Run with --dry-run to inspect commands, and --overwrite to regenerate files.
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

DEFAULT_SPINS = [-0.94, -0.5, 0.0, 0.5, 0.94]
DEFAULT_INCLINATIONS = [10, 30, 50, 70, 90, 110, 130, 150, 170]

GEOMETRY_TO_STEM = {
    "combined": "c",
    "dipole": "d",
    "parabolic": "p",
    "quadrupole": "q",
    "radial": "r",
    "toroidal": "t",
    "vertical": "v",
}


@dataclass
class RunResult:
    spin: float
    inclination: float
    geometry: str
    ne_unit: float
    flux: float
    iterations: int
    outfile: Path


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
        help="baseline parameter file (default: model/riaf/example.par)",
    )
    parser.add_argument(
        "--spins",
        nargs="+",
        type=float,
        default=DEFAULT_SPINS,
        help="list of dimensionless spins (default: %(default)s)",
    )
    parser.add_argument(
        "--inclinations",
        nargs="+",
        type=float,
        default=DEFAULT_INCLINATIONS,
        help="camera polar angles in degrees (default: %(default)s)",
    )
    parser.add_argument(
        "--geometries",
        nargs="+",
        choices=sorted(GEOMETRY_TO_STEM),
        default=sorted(GEOMETRY_TO_STEM),
        help="magnetic geometries to run (default: all)",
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
        help="relative tolerance on total flux (default: ±5%%)",
    )
    parser.add_argument(
        "--max-iters",
        type=int,
        default=6,
        help="maximum ipole evaluations per case (default: %(default)s)",
    )
    parser.add_argument(
        "--ne-initial",
        type=float,
        default=4e7,
        help="starting Ne_unit guess (default: %(default)g)",
    )
    parser.add_argument(
        "--te-unit",
        type=float,
        default=4e11,
        help="Te_unit override for every run (default: %(default)g)",
    )
    parser.add_argument(
        "--output-template",
        default="data/riaf/full_rt/{spin_tag}_h0.5_i{incl_tag}_sub_aligned/{stem}.h5",
        help="outfile template; spin_tag/incl_tag/stem placeholders must remain",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print ipole commands without running them",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="recompute even if the destination .h5 already exists",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print flux each iteration",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def format_spin_tag(spin: float) -> str:
    if math.isclose(spin, 0.0):
        return "a0"
    sign = "+" if spin > 0 else ""
    return f"a{sign}{spin:g}"


def format_inclination_tag(angle: float) -> str:
    if math.isclose(angle, round(angle)):
        return f"{int(round(angle))}"
    return f"{angle:g}"


def build_outfile(template: str, spin: float, inclination: float, stem: str) -> Path:
    rel = template.format(
        spin_tag=format_spin_tag(spin),
        incl_tag=format_inclination_tag(inclination),
        stem=stem,
    )
    path = Path(rel)
    if not path.is_absolute():
        path = (ROOT / path).resolve()
    return path


def parse_flux(output: str) -> float:
    match = re.search(r"Ftot:\s*([0-9.+-Ee]+)\s*Jy", output)
    if not match:
        raise RuntimeError("Could not parse total flux from ipole output.")
    return float(match.group(1))


def format_command(parts: Sequence[str]) -> str:
    return " ".join(shlex.quote(p) for p in parts)


def run_ipole(
    *,
    ipole: Path,
    par_file: Path,
    outfile: Path,
    spin: float,
    inclination: float,
    geometry: str,
    ne_unit: float,
    te_unit: float,
    dry_run: bool,
    verbose: bool,
) -> float | None:
    overrides = {
        "outfile": str(outfile),
        "a": f"{spin:g}",
        "thetacam": f"{inclination:g}",
        "b_geometry": geometry,
        "reverse_b_field": "0",
        "Ne_unit": f"{ne_unit:g}",
        "Te_unit": f"{te_unit:g}",
    }
    cmd = [str(ipole), "-par", str(par_file)]
    cmd.extend(f"--{key}={val}" for key, val in overrides.items())
    if dry_run:
        print(format_command(cmd))
        return None
    outfile.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ipole failed for a={spin:g}, inc={inclination:g}, geom={geometry}:\n"
            f"{proc.stdout}\n{proc.stderr}"
        )
    flux = parse_flux(proc.stdout + proc.stderr)
    if verbose:
        print(
            f"[a={spin:g} i={inclination:g} geom={geometry}] "
            f"Ne_unit={ne_unit:.3e}, Ftot={flux:.4f} Jy"
        )
    return flux


def tune_case(
    *,
    ipole: Path,
    par_file: Path,
    spin: float,
    inclination: float,
    geometry: str,
    ne_initial: float,
    te_unit: float,
    outfile: Path,
    target_flux: float,
    tolerance: float,
    max_iters: int,
    dry_run: bool,
    overwrite: bool,
    verbose: bool,
) -> RunResult | None:
    if outfile.exists() and not overwrite and not dry_run:
        if verbose:
            print(f"[a={spin:g} i={inclination:g} geom={geometry}] exists, skipping")
        return None

    ne_unit = ne_initial
    flux = None
    for iteration in range(1, max_iters + 1):
        flux = run_ipole(
            ipole=ipole,
            par_file=par_file,
            outfile=outfile,
            spin=spin,
            inclination=inclination,
            geometry=geometry,
            ne_unit=ne_unit,
            te_unit=te_unit,
            dry_run=dry_run,
            verbose=verbose,
        )
        if dry_run:
            return None
        assert flux is not None
        rel_err = abs(flux - target_flux) / target_flux
        if rel_err <= tolerance:
            return RunResult(
                spin=spin,
                inclination=inclination,
                geometry=geometry,
                ne_unit=ne_unit,
                flux=flux,
                iterations=iteration,
                outfile=outfile,
            )
        # Scale Ne_unit proportionally to the flux error, clamped so it stays O(1e7).
        if flux <= 0:
            raise RuntimeError(
                f"Non-positive flux ({flux}) for Ne_unit={ne_unit} in "
                f"a={spin:g}, i={inclination:g}, geom={geometry}"
            )
        ne_unit = max(1e6, min(5e8, ne_unit * target_flux / flux))

    raise RuntimeError(
        f"Failed to reach {target_flux} Jy for a={spin:g}, i={inclination:g}, "
        f"geom={geometry} after {max_iters} iterations (last flux {flux:.3f} Jy)."
    )


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)

    ipole = Path(args.ipole).expanduser()
    if not ipole.is_absolute():
        ipole = (ROOT / ipole).resolve()
    par_file = Path(args.par).expanduser()
    if not par_file.is_absolute():
        par_file = (ROOT / par_file).resolve()

    results: list[RunResult] = []
    for spin in args.spins:
        for inclination in args.inclinations:
            for geometry in args.geometries:
                stem = GEOMETRY_TO_STEM[geometry]
                outfile = build_outfile(
                    args.output_template, spin, inclination, stem
                )
                try:
                    result = tune_case(
                        ipole=ipole,
                        par_file=par_file,
                        spin=spin,
                        inclination=inclination,
                        geometry=geometry,
                        ne_initial=args.ne_initial,
                        te_unit=args.te_unit,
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
        print(
            f"\nSummary (target {args.target_flux:.3f} Jy ±{args.tolerance:.1%}):"
        )
        for res in results:
            spin_tag = format_spin_tag(res.spin)
            print(
                f"{spin_tag} i={res.inclination:g} {res.geometry:10s} "
                f"-> {res.outfile}: Ftot={res.flux:.3f} Jy, "
                f"Ne_unit={res.ne_unit:.3e} ({res.iterations} iter)"
            )
    else:
        print("No cases were run (all outputs already existed?).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
