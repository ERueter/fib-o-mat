"""
Export Vasile dwell maps (.npz) to FEI stream files, one file per slice, visiting exactly
the vasile pixel centres. One pass (= one repetition of the stream file) consists of four
in-out units like test-matrixmill-pixelspiral-inout-mirrored.py, each starting from a
different side of the rim:

    unit "right":  spiral from the right rim IN (ccw), mirrored spiral OUT (cw) back to the right rim
    unit "left":   the same, starting and ending at the left rim
    unit "top":    ... at the top rim
    unit "bottom": ... at the bottom rim

Every unit is the in-out-mirrored path rotated by a multiple of 90° (rotations by 90° map
the pixel grid onto itself). Every pixel is visited 8 times per pass, so n_rep is about a
quarter of the in-out-mirrored version and each file has four times as many points. The
time of a single visit (~23 ns at the apex, <= MAX_VISIT_US) is unchanged.

The loop seam (end of the last unit -> start of the first unit) is at the rim. Between the
units the beam jumps from one side of the rim to the next start point (not blanked); with
the order right, left, top, bottom two of these jumps run straight across the lens, about
1.85 µm from the apex. Change UNIT_ORDER to e.g. ("right", "top", "left", "bottom") if the
jumps should stay ~8 µm away from the apex.

Quantisation: the 8 visits of a pixel are rounded together to 25 ns steps, the rounding
error is carried to the next pixel along the spiral, and the steps are split over the 8
visits (extra steps rotate between the visits from pixel to pixel). Visits that end up
with 0 ns are left out of the file.

Run from fib-o-mat/src with the project venv, e.g.
    ../.venv/bin/python test-matrixmill-pixelspiral-inout-4sides.py --out-dir ~/streamfiles
    ../.venv/bin/python test-matrixmill-pixelspiral-inout-4sides.py --dry-run --plot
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
NPZ_PATH = "/home/emma/Documents/FBI/fibomat-v.0.6/flatten-from-0-9-tangent-max-dwell-40-first-5-slices-halved-500nm-graben.npz"
FILE_PREFIX = "max40-500nm-graben-first-5-slices-halved-pixelspiral-inout-4sides"  # no '.' allowed

FOV_UM = 30.0                 # field of view of the vasile grid (n * dx)
PATTERN_RADIUS_NM = 11500     # pixels with centre radius <= this are milled

UNIT_ORDER = ("right", "left", "top", "bottom")   # side of the rim where each in-out unit starts

MAX_VISIT_US = 1.0            # longest single visit; sets n_rep
TIME_QUANTUM_US = 0.025       # stream file time unit (header "s16,25ns")
MARGIN = 0.76                 # same as before
UNITS = len(UNIT_ORDER)
VISITS_PER_PASS = 2 * UNITS   # every unit visits each pixel twice (in + out)

BEAM_SIGMA_NM = 170           # only used for the dose check printed at the end

# rotation (multiples of 90° ccw) that moves the base unit (starting at the left rim) to each side
ROTATION_QUARTERS = {"left": 0, "bottom": 1, "right": 2, "top": 3}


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

    Pixel (row, col) sits at ((col - (n-1)/2) * dx, (row - (n-1)/2) * dx), as in vasile.
    """
    axis = (np.arange(n) - (n - 1) / 2) * dx_um
    X, Y = np.meshgrid(axis, axis)                       # [row = y, col = x]
    rows, cols = np.nonzero(np.hypot(X, Y) <= radius_um)
    x, y = X[rows, cols], Y[rows, cols]
    r = np.hypot(x, y)
    phi = np.mod(np.arctan2(y, x), 2 * np.pi)
    arm = np.round(r / dx_um - phi / (2 * np.pi))       # which arm of a spiral with pitch dx
    order = np.argsort(arm + phi / (2 * np.pi), kind="stable")
    return np.column_stack([x[order], y[order]])


def rotate_quarters(xy, k):
    """Rotate points by k * 90° counter-clockwise."""
    xy = np.asarray(xy, dtype=float)
    for _ in range(k % 4):
        xy = np.column_stack([-xy[:, 1], xy[:, 0]])
    return xy


def to_flat(xy, n, dx_um):
    """Row-major flat index of the pixel at each (exact) pixel-centre position."""
    c = (n - 1) / 2
    cols = np.rint(xy[:, 0] / dx_um + c).astype(np.int64)
    rows = np.rint(xy[:, 1] / dx_um + c).astype(np.int64)
    assert np.allclose((cols - c) * dx_um, xy[:, 0]) and np.allclose((rows - c) * dx_um, xy[:, 1])
    return rows * n + cols


def grouped_diffusion(per_visit_us, quantum_us, visits):
    """Round all visits of each pixel together, carrying the error along the pixel order.

    Returns [visits, N] times per visit (same pixel order). Steps are split evenly; the
    remainder goes to visits that rotate from pixel to pixel.
    """
    n_pix = len(per_visit_us)
    steps = np.zeros(n_pix, dtype=np.int64)
    err = 0.0
    for k, value in enumerate(per_visit_us):
        if value <= 0.0:          # no dose intended here: do not dump carried error into it
            err = 0.0
            continue
        want = visits * value + err
        steps[k] = max(round(want / quantum_us), 0)
        err = want - steps[k] * quantum_us
    base, rem = np.divmod(steps, visits)
    j = np.arange(visits)[:, None]
    extra = (j - np.arange(n_pix)[None, :]) % visits < rem[None, :]
    return (base[None, :] + extra) * quantum_us


def chord_distance_to_centre(p, q):
    """Closest distance of the straight segment p -> q to the origin."""
    d = q - p
    s = np.clip(-(p @ d) / max(d @ d, 1e-30), 0.0, 1.0)
    return float(np.hypot(*(p + s * d)))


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
    ap.add_argument("--plot", action="store_true", help="plot the units and the accumulated dose error")
    args = ap.parse_args()

    if "." in args.prefix:
        raise ValueError("prefix must not contain '.', the FEI backend cuts the file name at the first '.'")

    dwell_maps = np.load(args.npz)["dwell_maps"]          # total dwell per pixel per slice [s]
    n = int(round(math.sqrt(dwell_maps.shape[1])))
    dx_um = FOV_UM / n

    # base unit: spiral A (ccw) from the left rim in, then A mirrored at the x axis (cw) out to the left rim
    a_out = pixel_spiral(n, dx_um, PATTERN_RADIUS_NM * 1e-3)
    b_out = a_out * np.array([1.0, -1.0])
    base_unit = np.concatenate([a_out[::-1], b_out])
    flat_ref = to_flat(a_out, n, dx_um)                  # reference pixel order (for rounding)
    n_pix = len(flat_ref)
    pos = np.full(n * n, -1, dtype=np.int64)
    pos[flat_ref] = np.arange(n_pix)

    units = []                                           # (side, path [2N, 2], pixel index into ref order [2N])
    for side in UNIT_ORDER:
        path = rotate_quarters(base_unit, ROTATION_QUARTERS[side])
        idx = pos[to_flat(path, n, dx_um)]
        assert (idx >= 0).all()
        assert np.array_equal(np.sort(idx[:n_pix]), np.arange(n_pix))
        assert np.array_equal(np.sort(idx[n_pix:]), np.arange(n_pix))
        units.append((side, path, idx))
    path_all = np.concatenate([u[1] for u in units])
    idx_all = np.concatenate([u[2] for u in units])
    n_visits = len(path_all)

    steps = np.hypot(*np.diff(a_out, axis=0).T) * 1e3
    bbox_centre = (path_all.min(0) + path_all.max(0)) / 2 * 1e3
    print(f"{n_pix} pixels, {UNITS} units, {n_visits} visits per pass, {n}x{n} map, dx = {dx_um*1e3:.0f} nm")
    print(f"steps within a spiral: median {np.median(steps):.0f} nm, 95 % <= {np.percentile(steps, 95):.0f} nm, "
          f"{np.sum(steps > 300)} jumps > 300 nm per spiral (rim only)")
    for k, (side, path, _) in enumerate(units):
        nxt_side, nxt_path, _ = units[(k + 1) % UNITS]
        p, q = path[-1], nxt_path[0]
        label = "loop seam" if k == UNITS - 1 else "jump"
        print(f"  unit {side:6s}: starts at ({path[0][0]:+6.2f}, {path[0][1]:+6.2f}) µm, ends at "
              f"({p[0]:+6.2f}, {p[1]:+6.2f}) µm; {label} to {nxt_side}: {np.hypot(*(q - p)):5.2f} µm, "
              f"passes the apex at {chord_distance_to_centre(p, q):5.2f} µm")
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
    acc_unit = np.zeros((UNITS, n * n))

    # which of the 8 rounded visits of a pixel each path point uses: unit u, half h -> row 2u + h
    visit_row = np.repeat(np.arange(VISITS_PER_PASS), n_pix)

    for i, dwell_map in enumerate(dwell_maps):
        total_us = dwell_map.ravel() * 1e6                            # wanted dwell per pixel per slice [µs]
        n_rep = max(int(math.ceil(total_us[flat_ref].max() / (VISITS_PER_PASS * args.max_visit_us))), 1)
        per_visit = total_us[flat_ref] / (VISITS_PER_PASS * n_rep)    # reference pixel order
        t = grouped_diffusion(per_visit, TIME_QUANTUM_US, VISITS_PER_PASS)   # [8, n_pix]
        dwell = t[visit_row, idx_all]                                  # path order

        # --- check: beam-blurred dose of this slice, as written vs. wanted ---
        wanted = np.zeros(n * n)
        real = np.zeros(n * n)
        wanted[flat_ref] = total_us[flat_ref]
        real[flat_ref] = t.sum(0) * n_rep
        acc_wanted += wanted
        acc_real += real
        for u in range(UNITS):
            acc_unit[u, flat_ref] += (t[2 * u] + t[2 * u + 1]) * n_rep
        bw = gaussian_filter(wanted.reshape(n, n), sigma_px)
        br = gaussian_filter(real.reshape(n, n), sigma_px)
        rel = (br - bw)[check_region] / bw[check_region]
        apex = per_visit[r_pix < 0.1].mean() * 1e3
        print(f"slice {i:2d}: n_rep={n_rep:5d}  apex visit ~{apex:5.1f} ns  "
              f"0-ns visits dropped {int(np.sum(dwell == 0)):6d}  "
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
    bu = np.stack([gaussian_filter(a.reshape(n, n), sigma_px) for a in acc_unit])
    share = bu / np.where(bu.sum(0) > 0, bu.sum(0), np.inf)
    print(f"\nall slices, local dose error r<4.5um: max {np.abs(rel_acc[check_region]).max() * 100:.2f} %, "
          f"rms {rel_acc[check_region].std() * 100:.2f} %")
    print("share of the dose per unit (r<4.5um): " + ", ".join(
        f"{side} {share[u][check_region].min() * 100:.1f}..{share[u][check_region].max() * 100:.1f} %"
        for u, side in enumerate(UNIT_ORDER)))
    if not args.dry_run:
        print(f"stream files written to {out_dir}")

    if args.plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(17, 5))
        for side, path, _ in units:
            ln, = ax[0].plot(path[::40, 0], path[::40, 1], "-", lw=0.4, alpha=0.6)
            ax[0].plot(*path[0], "o", color=ln.get_color(), label=f"{side}: start")
            ax[0].plot(*path[-1], "x", color=ln.get_color())
        for k, (_, path, _) in enumerate(units):
            q = units[(k + 1) % UNITS][1][0]
            ax[0].plot([path[-1][0], q[0]], [path[-1][1], q[1]], "k--", lw=1)
        ax[0].set(aspect="equal", title="units (every 40th point), dashed: jumps between units",
                  xlabel="x [µm]", ylabel="y [µm]")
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
