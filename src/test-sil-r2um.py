"""
Clean version of test-sphere.py: perfect SIL (fibomat SILMill) as target,
optimized with the vasile optimizer, dwell maps saved to an .npz file.

SIL: spherical part radius R_SIL = 2 µm, total radius (sphere + cone) R_TOTAL = 4 µm.
Optimizer settings as in test-sphere.py.

Run from the folder where the .npz should be written, e.g. the project root:
    cd /home/emma/Documents/FBI/fibomat-v.0.6
    MPLCONFIGDIR=/tmp/mpl fib-o-mat/.venv/bin/python fib-o-mat/src/test-sil-r2um.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # import fibomat from src/
from fibomat import U_, SILMill
from fibomat.optimize import vasile_with_fft_structured as vas

# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------
R_SIL = 5000.0          # nm, radius of the spherical part
R_TOTAL = 10000.0        # nm, total radius (sphere + cone)
MAX_DWELL = 10.0        # µs, SILMill dwell at the deepest point (only encodes the shape)
MIN_DWELL = 0.1         # µs, SILMill lower clip (as in test-sphere.py) -> apex milled R_SIL*MIN/MAX = 20 nm

N = 300                 # pixels per side   (same grid as test-sphere.py:
FOV_NM = 20000#30000.0        # nm field of view   100 nm pixels, 30 µm FOV)

SHOW_PLOTS = True       # vasile's surface-history and accuracy plots
OUTFILE = "perfect-sil-r5um-R10um.npz"

config = vas.ProcessConfig(n=N, dx=FOV_NM / N * 1e-9, dy=FOV_NM / N * 1e-9,
                           use_numpy_grad=True, h=9.6e28, f_xy=7.2e22)


def postprocess(D_vec, t_clip, C_dot, CT_dot, n):
    return t_clip


# --------------------------------------------------------------------------
# Target: SILMill dwell (µs) -> depth (m)
# --------------------------------------------------------------------------
silmill = SILMill(radius_sil=R_SIL * U_("nm"), radius=R_TOTAL * U_("nm"),
                  min_dwell_time=MIN_DWELL, max_dwell_time=MAX_DWELL)

print("rasterizing target ...")
Z_dwell, dx_nm = vas.get_target_from_mill(mill=silmill, resolution=N, fov=FOV_NM * U_("nm"),
                                          unit=U_("nm"), verbose=False)
assert np.isclose(dx_nm * 1e-9, config.dx), "target pixel size != config.dx"

# SILMill: dwell = MAX_DWELL * depth / R_SIL  (sphere depth goes from 0 at the apex to R_SIL)
Z_target = Z_dwell / MAX_DWELL * R_SIL * 1e-9          # m
print(f"target max depth {Z_target.max()*1e6:.3f} µm, apex depth {Z_target[N//2, N//2]*1e9:.1f} nm")

# --------------------------------------------------------------------------
# Optimizer (same settings as test-sphere.py)
# --------------------------------------------------------------------------
dz = 200e-9
Z_blurred = vas.preprocess_Z(Z_target, config, verbose=False)
Z_final, dwell_maps, surface_history = vas.process_full_target(
    Z_target=Z_blurred,
    dz=dz,
    config=config,
    postprocess=postprocess,
    verbose=False,
    slice_mode="envelope",#"yield_rate",
    max_yield_change=0.5,
    relative_yield_change=False,
    initial_slice_count=0,
    record_surface_history=True,
    sputter_yield_func=vas.default_sputter_yield,
)
# alternative used for the earlier npz files (200 nm slices, first 5 halved):
#     dz=200e-9, slice_mode="envelope", initial_slice_count=5, initial_slice_depth_factor=0.5

print(f"{len(dwell_maps)} slices, max |Z_final - Z_target| = "
      f"{np.abs(Z_final - Z_blurred).max()*1e9:.1f} nm")

np.savez(OUTFILE,
         Z_final=Z_final,
         dwell_maps=dwell_maps,
         Z_target=Z_blurred,
         surface_history=surface_history,
         surface_x_um=(np.arange(config.n) - config.n // 2) * config.dx * 1e6)
print("saved", Path(OUTFILE).resolve())

if SHOW_PLOTS:
    vas.plot_surface_history(surface_history, Z_blurred, config)
    vas.evaluate_accuracy(Z_blurred, Z_final, dwell_maps, config)
