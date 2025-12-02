"""

Plot a grid of Stokes I (brightness temperature) on the first row and
Stokes V (brightness temperature) on the second row for one or more ipole
.h5 outputs.

Usage:
  python scripts/plot_I_V_grid.py [--show] file.h5 | DIR | pattern/*.h5 [more ...]

Each column corresponds to one .h5 file; the top panel shows Stokes I in
brightness temperature units (K) and the bottom panel shows Stokes V using a
global symmetric color scale.
"""

import sys
import matplotlib

SHOW_REQUESTED = any(arg in ("--show", "-s") for arg in sys.argv[1:])
if not SHOW_REQUESTED:
  matplotlib.use("agg")
import matplotlib.pyplot as plt
import numpy as np
import h5py
from glob import glob as _glob
from pathlib import Path

# Constants (cgs)
CLIGHT_CGS = 2.99792458e10  # cm/s
KB_CGS = 1.380649e-16       # erg/K
RAD_PER_UAS = 4.84813681109536e-12  # radians in one microarcsecond

# Configuration
FOV_UNITS = "muas"  # "muas" or "M"


def colorbar(mappable):
  """Attach a colorbar with a consistent layout next to an axis."""
  from mpl_toolkits.axes_grid1 import make_axes_locatable
  ax = mappable.axes
  fig = ax.figure
  divider = make_axes_locatable(ax)
  cax = divider.append_axes("right", size="5%", pad=0.04)
  return fig.colorbar(mappable, cax=cax)


def fov_unit_tex(units: str) -> str:
  if units == "muas":
    return r"$\mu$as"
  if units == "M":
    return r"$M$"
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


def load_I_V(fname: str):
  with h5py.File(fname, 'r') as hfp:
    if 'pol' not in hfp:
      raise KeyError("缺少 'pol' 数据集，无法提取 Stokes V")
    dx = float(hfp['header']['camera']['dx'][()])
    dsource = float(hfp['header']['dsource'][()])
    lunit = float(hfp['header']['units']['L_unit'][()])
    scale = float(hfp['header']['scale'][()])
    if 'freqcgs' not in hfp['header']:
      raise KeyError("header 中缺少 freqcgs")
    freq_hz = float(hfp['header']['freqcgs'][()])
    spin = None
    if 'a' in hfp['header']:
      try:
        spin = float(hfp['header']['a'][()])
      except Exception:
        spin = None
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
    'I_tb': I * tb_factor,
    'V_tb': V * tb_factor,
    'I': I,
    'V': V,
    'scale': scale,
    'spin': spin,
  }


def main(argv):
  show_plot = False
  file_args = []
  for arg in argv[1:]:
    if arg in ("--show", "-s"):
      show_plot = True
    else:
      file_args.append(arg)

  h5_files = _gather_h5_files(file_args)
  if len(h5_files) == 0:
    print("用法: python scripts/plot_I_V_grid.py [--show] file.h5 | DIR | pattern/*.h5 [more ...]")
    return 1

  datasets = []
  for fname in h5_files:
    try:
      datasets.append(load_I_V(fname))
    except Exception as e:
      print(f"! 读取失败 {fname}: {e}")

  if not datasets:
    print("未找到可用的 .h5 文件")
    return 1

  I_vmax = 0.0
  V_vmax = 0.0
  for d in datasets:
    i_max = np.nanmax(d['I_tb'])
    v_max = np.nanmax(np.abs(d['V_tb']))
    if np.isfinite(i_max):
      I_vmax = max(I_vmax, float(i_max))
    if np.isfinite(v_max):
      V_vmax = max(V_vmax, float(v_max))
  if not np.isfinite(I_vmax) or I_vmax <= 0.0:
    I_vmax = 1.0
  if not np.isfinite(V_vmax) or V_vmax <= 0.0:
    V_vmax = 1.0

  ncols = len(datasets)
  fig, axes = plt.subplots(
    2, ncols,
    figsize=(4.5 * ncols, 7.0),
    squeeze=False,
    gridspec_kw={"wspace": 0.12, "hspace": 0.12},
    constrained_layout=True,
  )

  unit_tex = fov_unit_tex(FOV_UNITS)
  fig.suptitle(r"$T_\mathrm{b}$ for Stokes I \& V", fontsize=16)

  for idx, data in enumerate(datasets):
    fname = Path(data['fname']).name
    spin = data.get('spin')
    if spin is not None:
      title = rf"{fname} (a = {spin:.3g})"
    else:
      title = fname

    ax_I = axes[0, idx]
    im_I = ax_I.imshow(
      data['I_tb'],
      cmap='afmhot',
      vmin=0.0,
      vmax=I_vmax,
      origin='lower',
      extent=data['extent'],
    )
    colorbar(im_I).set_label(r"$T_\mathrm{b}$ [K]")
    ax_I.set_aspect('equal')
    ax_I.set_title(title)
    if idx == 0:
      ax_I.set_ylabel("Stokes I")
    ax_I.text(
      0.02, 0.95,
      r"$I_\mathrm{{total}} = {:.3g}\,\mathrm{{Jy}}$".format(
        float(np.nansum(data['I']) * data['scale'])
      ),
      transform=ax_I.transAxes,
      ha='left',
      va='top',
      fontsize=11,
      color='w',
      bbox=dict(facecolor='black', alpha=0.4, pad=2, edgecolor='none'),
    )

    ax_V = axes[1, idx]
    im_V = ax_V.imshow(
      data['V_tb'],
      cmap='seismic',
      vmin=-V_vmax,
      vmax=V_vmax,
      origin='lower',
      extent=data['extent'],
    )
    colorbar(im_V).set_label(r"$T_\mathrm{b}$ [K]")
    ax_V.set_aspect('equal')
    if idx == 0:
      ax_V.set_ylabel("Stokes V")
    ax_V.set_xlabel(f"FOV ({unit_tex})")
    I_sum = float(np.nansum(data['I']))
    V_sum = float(np.nansum(data['V']))
    if np.isfinite(I_sum) and np.isfinite(V_sum) and abs(I_sum) > 0.0:
      vnet_pct = 100.0 * V_sum / I_sum
      v_text = rf"$v_\mathrm{{net}} = {vnet_pct:.3g}\,\%$"
    else:
      v_text = r"$v_\mathrm{net} = \mathrm{N/A}$"
    ax_V.text(
      0.02, 0.05,
      v_text,
      transform=ax_V.transAxes,
      ha='left',
      va='bottom',
      fontsize=11,
      color='w',
      bbox=dict(facecolor='black', alpha=0.4, pad=2, edgecolor='none'),
    )

  out_path = "stokes_I_V_grid.png"
  fig.savefig(out_path, dpi=150)
  if show_plot:
    plt.show()
  plt.close(fig)
  print(f"已保存图像: {out_path}")
  return 0


if __name__ == "__main__":
  sys.exit(main(sys.argv))
