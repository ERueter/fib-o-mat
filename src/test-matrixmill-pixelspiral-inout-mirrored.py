"""
Export Vasile dwell maps (.npz) to FEI stream files, one file per slice, visiting exactly
the vasile pixel centres (like test-matrixmill-pixelspiral.py), but with the loop seam at
the OUTER RIM instead of the apex:

    spiral A (counter-clockwise):  from the rim IN to the centre
    spiral B (= A mirrored at the x axis, clockwise):  from the centre OUT to the rim
    -> next repetition starts again with A at the rim

Purpose (test): the out-in files start and end every repetition at the apex. If the
microscope needs a moment between two repetitions without blanking the beam, that extra
time lands on the apex every repetition and mills a dip of beam width. Here the start/end
of a repetition is on the rim (r ~ 11.4 µm), so such an overdose would appear as a small
pit at the rim and the apex dip should be gone. Each pixel is still visited twice per
pass and n_rep is the same as in the pixelspiral files, so only the seam position and the
winding of the second half differ.

Because B is the mirror image of A, inwards the beam turns counter-clockwise and outwards
clockwise, so the second half does not repeat the first one backwards.

Seam: A ends (outwards) at the rim at about (-11.35, +1.85) µm, B at (-11.35, -1.85) µm,
so the jump from the end of B to the start of A is ~3.7 µm along the rim (mirroring at the
y axis instead would put the two ends 23 µm apart, across the lens). In the centre, A ends
and B starts 100 nm apart.

Quantisation: the two visits of a pixel (one in A, one in B) are rounded together to 25 ns
steps, the rounding error is carried to the next pixel along spiral A, and the steps are
split between the two visits. Visits that end up with 0 ns are left out of the file.

Run from fib-o-mat/src with the project venv, e.g.
    ../.venv/bin/python test-matrixmill-pixelspiral-inout-mirrored.py --out-dir ~/streamfiles
    ../.venv/bin/python test-matrixmill-pixelspiral-inout-mirrored.py --dry-run --plot
"""
import argparse
import contextlib
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from fibomat import Sample, U_, Q_, DDDMill, shapes
from fibomat.default_backends.fei import FEIStreamFile
from fibomat.raster_styles import RasterStyle
from fibomat.rasterizedpattern import RasterizedPattern


# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
NPZ_PATH = "/home/emma/Documents/FBI/fibomat-v.0.6/flatten-from-0-9-tangent-max-dwell-40-500nm-graben-max-yield-0-5.npz"
FILE_PREFIX = "max-dwell-40-500nm-graben-max-yield-0-5"  # no '.' allowed

FOV_UM = 30.0                 # field of view of the vasile grid (n * dx)
PATTERN_RADIUS_NM = 11500     # pixels with centre radius <= this are milled

MAX_VISIT_US = 1.0            # longest single visit; sets n_rep
TIME_QUANTUM_US = 0.025       # stream file time unit (header "s16,25ns")
MARGIN = 0.76                 # same as before
VISITS_PER_PASS = 2           # A in + B out: every pixel is visited twice per pass

BEAM_SIGMA_NM = 170           # only used for the dose check printed at the end


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
class PrecomputedPoints(RasterStyle):
    """Raster style that just hands precomputed (x, y, t) points to the backend."""

    def __init__(self, dwell_points_um_us: np.ndarray):
        self._points = np.asarray(dwell_points_um_us, dtype=float)

    @property
    def dimension(self) -> int:
        return 2

    def rasterize(self, dim_shape, mill, out_length_unit, out_time_unit) -> RasterizedPattern:
        if out_length_unit != U_("µm") or out_time_unit != U_("µs"):
            raise ValueError("PrecomputedPoints expects a backend working in µm and µs (FEIStreamFile does).")
        return RasterizedPattern(self._points.copy(), out_length_unit, out_time_unit)


def pixel_spiral(n, dx_um, radius_um):
    """Pixel centres inside radius_um in counter-clockwise Archimedean-spiral order (outwards).

    Returns (xy_um [N, 2], row [N], col [N]); pixel (row, col) sits at
    ((col - (n-1)/2) * dx, (row - (n-1)/2) * dx), as in vasile's get_target_from_mill.
    """
    axis = (np.arange(n) - (n - 1) / 2) * dx_um
    X, Y = np.meshgrid(axis, axis)                       # [row = y, col = x]
    rows, cols = np.nonzero(np.hypot(X, Y) <= radius_um)
    x, y = X[rows, cols], Y[rows, cols]
    r = np.hypot(x, y)
    phi = np.mod(np.arctan2(y, x), 2 * np.pi)
    arm = np.round(r / dx_um - phi / (2 * np.pi))       # which arm of a spiral with pitch dx
    order = np.argsort(arm + phi / (2 * np.pi), kind="stable")
    return np.column_stack([x[order], y[order]]), rows[order], cols[order]


def paired_diffusion(per_visit_a_us, per_visit_b_us, quantum_us):
    """Round the two visits of each pixel together, carrying the error along the pixel order.

    per_visit_*: wanted time of the visit in spiral A / B, both indexed by pixel (same order).
    Returns (t_a, t_b) in the same pixel order.
    """
    steps = np.zeros(len(per_visit_a_us), dtype=np.int64)
    err = 0.0
    for k, (va, vb) in enumerate(zip(per_visit_a_us, per_visit_b_us)):
        if va + vb <= 0.0:        # no dose intended here: do not dump carried error into it
            err = 0.0
            continue
        want = va + vb + err
        steps[k] = max(round(want / quantum_us), 0)
        err = want - steps[k] * quantum_us
    a_steps = steps // 2
    a_steps[1::2] = steps[1::2] - a_steps[1::2]          # odd remainder alternates between A and B
    return a_steps * quantum_us, (steps - a_steps) * quantum_us


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", default=NPZ_PATH)
    ap.add_argument("--out-dir", default=".", help="where the .str files are written")
    ap.add_argument("--prefix", default=FILE_PREFIX)
    ap.add_argument("--max-visit-us", type=float, default=MAX_VISIT_US)
    ap.add_argument("--dry-run", action="store_true", help="compute and check, but write no files")
    ap.add_argument("--plot", action="store_true", help="plot both paths and the accumulated dose error")
    args = ap.parse_args()

    if "." in args.prefix:
        raise ValueError("prefix must not contain '.', the FEI backend cuts the file name at the first '.'")

    dwell_maps = np.load(args.npz)["dwell_maps"]          # total dwell per pixel per slice [s]
    n = int(round(math.sqrt(dwell_maps.shape[1])))
    dx_um = FOV_UM / n

    a_out, rows, cols = pixel_spiral(n, dx_um, PATTERN_RADIUS_NM * 1e-3)
    flat_a = rows * n + cols                     # pixel visited at step k of spiral A (outward order)
    flat_b = (n - 1 - rows) * n + cols           # spiral B = A mirrored at the x axis (y -> -y)
    b_out = a_out * np.array([1.0, -1.0])
    a_in = a_out[::-1]

    # spiral B visits every pixel once; index of each A-pixel within B
    pos_in_b = np.full(n * n, -1, dtype=np.int64)
    pos_in_b[flat_b] = np.arange(len(flat_b))
    b_idx = pos_in_b[flat_a]
    assert (b_idx >= 0).all() and np.array_equal(np.sort(flat_a), np.sort(flat_b))

    path_all = np.concatenate([a_in, b_out])             # one pass: A from the rim in, B from the centre out
    n_pix = len(flat_a)
    steps = np.hypot(*np.diff(a_out, axis=0).T) * 1e3
    centre_turn = np.hypot(*(b_out[0] - a_in[-1])) * 1e3
    seam = b_out[-1], a_in[0]
    seam_jump = np.hypot(*(seam[1] - seam[0]))
    bbox_centre = (path_all.min(0) + path_all.max(0)) / 2 * 1e3
    print(f"{n_pix} pixels, {len(path_all)} visits per pass, {n}x{n} map, dx = {dx_um*1e3:.0f} nm")
    print(f"steps: median {np.median(steps):.0f} nm, 95 % <= {np.percentile(steps, 95):.0f} nm, "
          f"{np.sum(steps > 300)} jumps > 300 nm per spiral (rim only)")
    print(f"turn in the centre: {centre_turn:.0f} nm; loop seam at the rim: B ends at "
          f"({seam[0][0]:+.2f}, {seam[0][1]:+.2f}) µm, A starts at ({seam[1][0]:+.2f}, {seam[1][1]:+.2f}) µm "
          f"(jump {seam_jump:.2f} µm)")
    print(f"bounding box centre of the points: ({bbox_centre[0]:+.2f}, {bbox_centre[1]:+.2f}) nm")

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sigma_px = BEAM_SIGMA_NM * 1e-3 / dx_um
    axis = (np.arange(n) - (n - 1) / 2) * dx_um
    R = np.hypot(*np.meshgrid(axis, axis))
    check_region = R < 4.5
    r_pix = np.hypot(a_out[:, 0], a_out[:, 1])
    acc_wanted = np.zeros(n * n)
    acc_real = np.zeros(n * n)

    for i, dwell_map in enumerate(dwell_maps):
        total_us = dwell_map.ravel() * 1e6                            # wanted dwell per pixel per slice [µs]
        n_rep = max(int(math.ceil(total_us[flat_a].max() / (VISITS_PER_PASS * args.max_visit_us))), 1)
        per_visit = total_us[flat_a] / (VISITS_PER_PASS * n_rep)      # per pixel, spiral A order
        t_a, t_b = paired_diffusion(per_visit, per_visit, TIME_QUANTUM_US)
        t_b_path = np.empty(n_pix)
        t_b_path[b_idx] = t_b                                         # into spiral B path order
        dwell = np.concatenate([t_a[::-1], t_b_path])                 # A inwards, then B outwards

        # --- check: beam-blurred dose of this slice, as written vs. wanted ---
        wanted = np.zeros(n * n)
        real = np.zeros(n * n)
        wanted[flat_a] = total_us[flat_a]
        real[flat_a] += t_a * n_rep
        real[flat_b] += t_b_path * n_rep
        acc_wanted += wanted
        acc_real += real
        bw = gaussian_filter(wanted.reshape(n, n), sigma_px)
        br = gaussian_filter(real.reshape(n, n), sigma_px)
        rel = (br - bw)[check_region] / bw[check_region]
        apex = per_visit[r_pix < 0.1].mean() * 1e3
        print(f"slice {i:2d}: n_rep={n_rep:5d}  apex visit ~{apex:5.1f} ns  "
              f"0-ns visits dropped {int(np.sum(dwell == 0)):5d}  "
              f"total time error {(real.sum() / wanted.sum() - 1) * 100:+.3f} %  "
              f"local dose error (r<4.5um) max {np.abs(rel).max() * 100:4.1f} %")

        if args.dry_run:
            continue

        # Leave visits with 0 ns out of the file. The bounding box must not change, it sets HFW and centring.
        keep = dwell > 0
        if (path_all[keep].min(0) != path_all.min(0)).any() or (path_all[keep].max(0) != path_all.max(0)).any():
            print("  outermost points have 0 dwell -> keeping all points to preserve HFW/centring")
            keep[:] = True
        points = np.column_stack([path_all, dwell])[keep]

        s = Sample()
        site = s.create_site(dim_position=(0, 0) * U_("µm"), dim_fov=(FOV_UM, FOV_UM) * U_("µm"))
        site.create_pattern(
            dim_shape=shapes.Circle(r=PATTERN_RADIUS_NM, center=(0, 0)) * U_("nm"),
            mill=DDDMill(lambda p: Q_(0.0, "microsecond"), 1),        # unused, points are precomputed
            raster_style=PrecomputedPoints(points),
        )
        exported = s.export(FEIStreamFile, n_rep=n_rep, margin=MARGIN)
        with contextlib.chdir(out_dir):     # relative name: the backend splits the path at the first '.'
            exported.save(f"{args.prefix}-{i}.str")

    bw = gaussian_filter(acc_wanted.reshape(n, n), sigma_px)
    br = gaussian_filter(acc_real.reshape(n, n), sigma_px)
    rel_acc = (br - bw) / np.where(bw > 0, bw, np.inf)
    print(f"\nall slices, local dose error r<4.5um: max {np.abs(rel_acc[check_region]).max() * 100:.2f} %, "
          f"rms {rel_acc[check_region].std() * 100:.2f} %")
    if not args.dry_run:
        print(f"stream files written to {out_dir}")

    if args.plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(17, 5))
        m = r_pix < 0.6
        ax[0].plot(a_out[m, 0], a_out[m, 1], "-o", ms=3, label="spiral A (runs inwards)")
        ax[0].plot(b_out[m, 0], b_out[m, 1], "-o", ms=3, alpha=0.7, label="spiral B (runs outwards)")
        ax[0].plot(*a_in[-1], "rs", label="A ends")
        ax[0].plot(*b_out[0], "k^", label="B starts")
        ax[0].set(aspect="equal", title="paths near the apex", xlabel="x [µm]", ylabel="y [µm]")
        ax[0].legend(fontsize=8)
        ext = (axis[0], axis[-1], axis[0], axis[-1])
        lim = 0.6 * max(np.abs(rel_acc[check_region]).max() * 100, 0.1)
        im = ax[1].imshow(np.where(check_region, rel_acc * 100, np.nan), extent=ext, origin="lower",
                          cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax[1].set(title="accumulated dose error [%] (+ = mills deeper)", xlabel="x [µm]", ylabel="y [µm]",
                  xlim=(-4.5, 4.5), ylim=(-4.5, 4.5))
        fig.colorbar(im, ax=ax[1])
        c = n // 2
        ax[2].plot(axis, rel_acc[c] * 100)
        ax[2].set(title="cut through centre", xlabel="x [µm]", ylabel="dose error [%]", xlim=(-4.5, 4.5))
        ax[2].grid(True)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
