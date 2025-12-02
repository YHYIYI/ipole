#!/usr/bin/env python3
"""Generate reversed-B outputs by mirroring an aligned directory tree.

For each .h5 under data/riaf/full_rt/h0.5 (by default), this script:
  * Reads its stored (Ne_unit, Te_unit) from header/units
  * Parses the spin (a) and inclination (thetacam) from the directory name
  * Maps the filename stem (c/d/...) to a magnetic geometry
  * Invokes ipole with reverse_b_field=1 and writes the output into the
    matching location under data/riaf/full_rt/h0.5r (auto-replacing
    "_sub_aligned" with "_sub_reversed")

Usage:
    python scripts/run_reverse_from_aligned.py [options]
"""

from __future__ import annotations

import argparse
import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import h5py


ROOT = Path(__file__).resolve().parents[1]

GEOMETRY_BY_STEM = {
    "c": "combined",
    "d": "dipole",
    "p": "parabolic",
    "q": "quadrupole",
    "r": "radial",
    "t": "toroidal",
    "v": "vertical",
}

SPIN_RE = re.compile(r"a([+-]?)(\d+(?:\.\d+)?)")
INCL_RE = re.compile(r"_i(\d+(?:\.\d+)?)")


@dataclass
class Job:
    source: Path
    dest: Path
    spin: float
    inclination: float
    geometry: str
    ne_unit: float
    te_unit: float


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
        "--source-root",
        default="data/riaf/full_rt/h0.5",
        help="where aligned outputs currently live (default: %(default)s)",
    )
    parser.add_argument(
        "--dest-root",
        default="data/riaf/full_rt/h0.5r",
        help="where reversed outputs should be stored (default: %(default)s)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="re-run ipole even if the destination file already exists",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the ipole commands without executing them",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print progress information for each job",
    )
    parser.add_argument(
        "--limit",
        nargs="+",
        help="optional substrings; only process source paths containing any of them",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def gather_source_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.h5") if p.is_file())


def parse_spin_and_inclination(relative: Path) -> tuple[float | None, float | None]:
    text = str(relative)
    spin = None
    inclination = None
    spin_match = SPIN_RE.search(text)
    if spin_match:
        sign = -1.0 if spin_match.group(1) == "-" else 1.0
        val = float(spin_match.group(2))
        spin = sign * val if sign != 0 else val
    inc_match = INCL_RE.search(text)
    if inc_match:
        inclination = float(inc_match.group(1))
    return spin, inclination


def read_units(path: Path) -> tuple[float, float]:
    with h5py.File(path, "r") as hfp:
        units = hfp["header"]["units"]
        ne = float(units["Ne_unit"][()])
        te = float(units["Te_unit"][()])
        return ne, te


def plan_jobs(args: argparse.Namespace) -> list[Job]:
    src_root = Path(args.source_root).expanduser()
    if not src_root.is_absolute():
        src_root = (ROOT / src_root).resolve()
    dest_root = Path(args.dest_root).expanduser()
    if not dest_root.is_absolute():
        dest_root = (ROOT / dest_root).resolve()

    jobs: list[Job] = []
    for source in gather_source_files(src_root):
        if args.limit and not any(token in str(source) for token in args.limit):
            continue
        geometry = GEOMETRY_BY_STEM.get(source.stem.lower())
        if geometry is None:
            continue
        relative = source.relative_to(src_root)
        spin, inclination = parse_spin_and_inclination(relative)
        if spin is None or inclination is None:
            print(f"! 跳过（无法解析自旋/倾角）: {source}")
            continue
        try:
            ne_unit, te_unit = read_units(source)
        except Exception as exc:
            print(f"! 读取 {source} 的单位时出错: {exc}")
            continue
        dest_relative_parts = [
            part.replace("_sub_aligned", "_sub_reversed") for part in relative.parts
        ]
        dest = dest_root.joinpath(*dest_relative_parts)
        jobs.append(
            Job(
                source=source,
                dest=dest,
                spin=spin,
                inclination=inclination,
                geometry=geometry,
                ne_unit=ne_unit,
                te_unit=te_unit,
            )
        )
    return jobs


def format_command(cmd: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in cmd)


def run_job(
    job: Job,
    *,
    ipole: Path,
    par_file: Path,
    overwrite: bool,
    dry_run: bool,
    verbose: bool,
) -> None:
    if job.dest.exists() and not overwrite and not dry_run:
        if verbose:
            print(f"[skip] {job.dest} 已存在")
        return

    job.dest.parent.mkdir(parents=True, exist_ok=True)
    overrides = {
        "outfile": str(job.dest),
        "reverse_b_field": "1",
        "b_geometry": job.geometry,
        "a": f"{job.spin:g}",
        "thetacam": f"{job.inclination:g}",
        "Ne_unit": f"{job.ne_unit:g}",
        "Te_unit": f"{job.te_unit:g}",
    }
    cmd = [str(ipole), "-par", str(par_file)]
    cmd.extend(f"--{key}={value}" for key, value in overrides.items())
    if dry_run or verbose:
        print(format_command(cmd))
    if dry_run:
        return
    subprocess.run(cmd, cwd=ROOT, check=True)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    jobs = plan_jobs(args)
    if not jobs:
        print("未找到需要处理的 .h5 文件。")
        return 0

    ipole = Path(args.ipole).expanduser()
    if not ipole.is_absolute():
        ipole = (ROOT / ipole).resolve()
    par_file = Path(args.par).expanduser()
    if not par_file.is_absolute():
        par_file = (ROOT / par_file).resolve()

    for job in jobs:
        try:
            run_job(
                job,
                ipole=ipole,
                par_file=par_file,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
                verbose=args.verbose,
            )
        except subprocess.CalledProcessError as exc:
            print(f"! ipole 运行失败 ({job.dest}): {exc}")
            return exc.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
