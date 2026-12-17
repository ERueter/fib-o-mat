"""
Export Vasile dwell maps (.npz) to FEI stream files, one file per slice, with the
beam visiting exactly the pixel centres of the vasile grid along a spiral-ordered
path (out-in), and the 25 ns time quantisation diffused along that path.

Same output as test-matrixmill-pixelspiral.py, but built with fibomat's own classes
instead of precomputed points:
  - MatrixMill holds the dwell time per visit of every pixel,
  - PixelSpiral(pitch = pixel size, grid_origin = centre of pixel (0, 0)) visits the
    pixel centres inside the circle along the spiral, rounds to 25 ns with error
    diffusion (both visits of a pixel together) and skips visits with 0 ns.

Run from fib-o-mat/src with the project venv, e.g.
    ../.venv/bin/python test-matrixmill-pixelspiral-v2.py --out-dir ~/streamfiles
    ../.venv/bin/python test-matrixmill-pixelspiral-v2.py --dry-run
"""
import argparse
import contextlib
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from fibomat import shapes
from fibomat.default_backends.fei import FEIStreamFile
from fibomat.layout import Layout
from fibomat.linalg import Vector
from fibomat.mill import MatrixMill
from fibomat.raster_styles.two_d import PixelSpiral
from fibomat.units import unit


# ----------------------------------------------------------------------------
# Settings (same as test-matrixmill-pixelspiral.py)
# ----------------------------------------------------------------------------
NPZ_PATH = "/home/emma/Documents/FBI/fibomat-v.0.6/constant-dwell-500nm.npz"
FILE_PREFIX = "TEST-calibration-sil-5-um"  # no '.' allowed (FEI backend cuts at the first '.')

FOV_UM = 30                   # field of view of the vasile grid (n * dx)
PATTERN_RADIUS_NM = 11500     # pixels with centre radius <= this are milled

MAX_VISIT_US = 1.0            # longest single visit; sets n_rep
TIME_QUANTUM_NS = 25          # stream file time unit (header "s16,25ns")
MARGIN = 0.76
VISITS_PER_PASS = 2           # out-in: every pixel is visited twice per pass

BEAM_SIGMA_NM = 170           # only used for the dose check printed at the end


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", default=NPZ_PATH)
    ap.add_argument("--out-dir", default=".", help="where the .str files are written")
    ap.add_argument("--prefix", default=FILE_PREFIX)
    ap.add_argument("--max-visit-us", type=float, default=MAX_VISIT_US)
    ap.add_argument("--dry-run", action="store_true", help="compute and check, but write no files")
    args = ap.parse_args()

    if "." in args.prefix:
        raise ValueError("prefix must not contain '.', the FEI backend cuts the file name at the first '.'")

    dwell_maps = np.load(args.npz)["dwell_maps"]          # total dwell per pixel per slice [s]
    n = int(round(math.sqrt(dwell_maps.shape[1])))
    dx_um = FOV_UM / n
    origin_um = -(n - 1) / 2 * dx_um                      # centre of pixel (0, 0), as in vasile's get_target_from_mill

    axis = (np.arange(n) - (n - 1) / 2) * dx_um
    R = np.hypot(*np.meshgrid(axis, axis))                # [row = y, column = x]
    inside = R <= PATTERN_RADIUS_NM * 1e-3
    check_region = R < 4.5
    sigma_px = BEAM_SIGMA_NM * 1e-3 / dx_um

    circle = shapes.Circle(r=PATTERN_RADIUS_NM, center=(0, 0)) * unit("nm")
    style = PixelSpiral(
        dx_um * unit("µm"),
        direction="out-in",
        grid_origin=Vector(origin_um, origin_um) * unit("µm"),
        time_quantum=TIME_QUANTUM_NS * unit("ns"),
        skip_zero_dwell=True,
    )
    print(style)

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    acc_wanted = np.zeros((n, n))
    acc_real = np.zeros((n, n))

    for i, dwell_map in enumerate(dwell_maps):
        total_us = dwell_map.reshape(n, n) * 1e6                                     # wanted dwell per pixel [µs]
        n_rep = max(int(math.ceil(total_us[inside].max() / (VISITS_PER_PASS * args.max_visit_us))), 1)
        per_visit_us = np.maximum(total_us / (VISITS_PER_PASS * n_rep), 0.)          # <= 0 means "no dose" anyway
        mill = MatrixMill(per_visit_us, dx=dx_um, origin=(origin_um, origin_um), unit="µm")

        # --- check: beam-blurred dose of this slice, as rasterized vs. wanted ---
        points = style.rasterize(circle, mill, unit("µm"), unit("µs")).dwell_points
        ix = np.rint((points[:, 0] - origin_um) / dx_um).astype(int)
        iy = np.rint((points[:, 1] - origin_um) / dx_um).astype(int)
        real = np.zeros((n, n))
        np.add.at(real, (iy, ix), points[:, 2] * n_rep)
        wanted = np.where(inside, total_us, 0.)
        acc_wanted += wanted
        acc_real += real
        bw = gaussian_filter(wanted, sigma_px)
        br = gaussian_filter(real, sigma_px)
        rel = (br - bw)[check_region] / bw[check_region]
        print(f"slice {i:2d}: n_rep={n_rep:5d}  points {len(points):6d}  "
              f"total time error {(real.sum() / wanted.sum() - 1) * 100:+.3f} %  "
              f"local dose error (r<4.5um) max {np.abs(rel).max() * 100:4.1f} %")

        if args.dry_run:
            continue

        s = Layout()
        site = s.create_site(dim_position=Vector(0, 0) * unit("µm"), dim_fov=Vector(FOV_UM, FOV_UM) * unit("µm"))
        site.create_pattern(dim_shape=circle, mill=mill, raster_style=style)
        exported = s.export(FEIStreamFile, n_rep=n_rep, margin=MARGIN)
        with contextlib.chdir(out_dir):     # relative name: the backend splits the path at the first '.'
            exported.save(f"{args.prefix}-{i}.str")

    bw = gaussian_filter(acc_wanted, sigma_px)
    br = gaussian_filter(acc_real, sigma_px)
    rel_acc = (br - bw) / np.where(bw > 0, bw, np.inf)
    print(f"\nall slices, local dose error r<4.5um: max {np.abs(rel_acc[check_region]).max() * 100:.2f} %, "
          f"rms {rel_acc[check_region].std() * 100:.2f} %")
    if not args.dry_run:
        print(f"stream files written to {out_dir}")


if __name__ == "__main__":
    main()
