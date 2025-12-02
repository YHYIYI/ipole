"""

Plot Stokes V only (brightness temperature units) from ipole .h5 outputs.

Features:
- Accepts single files, directories (collects all .h5), and glob patterns.
- Up to 7 columns per row (files arranged horizontally, wrap to new rows).
- Uses global symmetric color scale across all files for direct comparison.
- LaTeX labels for titles and colorbars.
 - Annotates net circular polarization $v_{\mathrm{net}}$ on each panel.

Usage:
  python scripts/plot_v_only.py file.h5 | DIR | pattern/*.h5 [more ...]

"""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import h5py
import sys
from glob import glob as _glob
from pathlib import Path

# Constants (cgs)
CLIGHT_CGS = 2.99792458e10  # cm/s
KB_CGS = 1.380649e-16       # erg/K
RAD_PER_UAS = 4.84813681109536e-12  # radians in one microarcsecond

# Configuration
FOV_UNITS = "muas"  # "muas" or "M"


def colorbar(mappable):
  from mpl_toolkits.axes_grid1 import make_axes_locatable
  ax = mappable.axes
  fig = ax.figure
  divider = make_axes_locatable(ax)
  cax = divider.append_axes("right", size="5%", pad=0.03)
  return fig.colorbar(mappable, cax=cax)


def fov_unit_latex_content(units: str) -> str:
  if units == "muas":
    return r"\mu\mathrm{as}"
  if units == "M":
    return r"M"
  return units


def _gather_h5_files(args):
  files = []
  for a in args:
    p = Path(a)
    if p.is_dir():
      matches = sorted(str(f) for f in p.glob('*.h5'))
      if not matches:
        matches = sorted(str(f) for f in p.rglob('*.h5'))
      if not matches:
        print(f"! 目录中未找到 .h5 文件: {a}")
      files.extend(matches)
    elif p.is_file() and p.suffix == '.h5':
      files.append(str(p))
    else:
      matches = sorted(m for m in _glob(a) if m.endswith('.h5'))
      if matches:
        files.extend(matches)
      else:
        if p.exists():
          print(f"! 跳过（不是 .h5 也不是目录）: {a}")
  seen = set()
  uniq = []
  for f in files:
    if f not in seen:
      seen.add(f)
      uniq.append(f)
  return uniq


def load_v_and_extent(fname: str):
  with h5py.File(fname, 'r') as hfp:
    dx = float(hfp['header']['camera']['dx'][()])
    dsource = float(hfp['header']['dsource'][()])
    lunit = float(hfp['header']['units']['L_unit'][()])
    if 'freqcgs' not in hfp['header']:
      raise KeyError(f"freqcgs not found in header for {fname}")
    freq_hz = float(hfp['header']['freqcgs'][()])
    imagep = np.copy(hfp['pol']).transpose((1, 0, 2))
  I = imagep[:, :, 0]
  V = imagep[:, :, 3]

  fov_rad = dx / dsource * lunit
  fov_muas = fov_rad / RAD_PER_UAS
  if FOV_UNITS == "muas":
    extent = [-fov_muas / 2, fov_muas / 2, -fov_muas / 2, fov_muas / 2]
  elif FOV_UNITS == "M":
    extent = [-dx / 2, dx / 2, -dx / 2, dx / 2]
  else:
    raise ValueError(f"Unrecognized units for FOV: {FOV_UNITS}")

  tb_factor = (CLIGHT_CGS ** 2) / (2.0 * KB_CGS * (freq_hz ** 2))
  return {
    'fname': fname,
    'extent': extent,
    'V_tb': V * tb_factor,
    'I': I,
    'V': V,
  }


def main(argv):
  h5_files = _gather_h5_files(argv[1:])
  if len(h5_files) == 0:
    print("用法: python scripts/plot_v_only.py file.h5 | DIR | pattern/*.h5 [more ...]")
    return 1

  datasets = []
  for f in h5_files:
    try:
      datasets.append(load_v_and_extent(f))
    except Exception as e:
      print(f"! 读取失败 {f}: {e}")

  if not datasets:
    print("未找到可用的 .h5 文件")
    return 1

  # Global symmetric color scale based on all files
  vmaxabs = 0.0
  for d in datasets:
    m = np.nanmax(np.abs(d['V_tb']))
    if np.isfinite(m):
      vmaxabs = max(vmaxabs, float(m))
  if not np.isfinite(vmaxabs) or vmaxabs <= 0.0:
    vmaxabs = 1.0

  import math
  nfiles = len(datasets)
  ncols = min(7, nfiles)
  nrows = int(math.ceil(nfiles / ncols))
  fig, axes = plt.subplots(
    nrows, ncols,
    figsize=(5.0 * ncols, 4.5 * nrows),
    squeeze=False,
    gridspec_kw={"wspace": 0.08, "hspace": 0.08},
    constrained_layout=True,
  )

  unit_content = fov_unit_latex_content(FOV_UNITS)
  fig.suptitle(r"$V$ ($T_\mathrm{b}$)", fontsize=16)

  for idx, d in enumerate(datasets):
    r = idx // ncols
    c = idx % ncols
    ax = axes[r, c]
    im = ax.imshow(d['V_tb'], cmap='seismic', vmin=-10e9, vmax=10e9,
                   origin='lower', extent=d['extent'])
    colorbar(im).set_label(r"$T_\mathrm{b}$ [$\mathrm{K}$]")
    ax.set_aspect('equal')
    ax.set_title(Path(d['fname']).name)

    # Left y-label only on first column of each row
    if c == 0:
      ax.set_ylabel(rf"$\mathrm{{FOV}}\ ({unit_content})$")

    # Annotate net CP (v_net) at bottom-left
    I_sum = float(np.nansum(d['I']))
    V_sum = float(np.nansum(d['V']))
    if np.isfinite(I_sum) and abs(I_sum) > 0.0 and np.isfinite(V_sum):
      vnet_pct = 100.0 * V_sum / I_sum
      label = rf"$v_{{\mathrm{{net}}}} = {vnet_pct:.3g}\,\%$"
    else:
      label = r"$v_{\mathrm{net}} = \mathrm{N/A}$"
    ax.text(
      0.02, 0.02, label,
      transform=ax.transAxes,
      ha='left', va='bottom', color='w', fontsize=11,
      bbox=dict(facecolor='black', alpha=0.5, pad=2, edgecolor='none')
    )

  # Hide any unused axes in the last row
  total_axes = nrows * ncols
  for idx in range(nfiles, total_axes):
    r = idx // ncols
    c = idx % ncols
    axes[r, c].set_visible(False)

  # Bottom x-label on last row
  for c in range(ncols):
    axes[nrows - 1, c].set_xlabel(rf"$\mathrm{{FOV}}\ ({unit_content})$")

  out_path = "stokes_v_grid.png"
  fig.savefig(out_path, dpi=150)
  plt.show()
  plt.close(fig)
  print(f"已保存图像: {out_path}")
  return 0


if __name__ == "__main__":
  sys.exit(main(sys.argv))
