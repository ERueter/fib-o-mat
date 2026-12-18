Dwell time optimization for 3D milling
======================================

.. py:currentmodule:: fibomat.optimize.vasile

Three-dimensional structures, e.g. solid immersion lenses (SILs), are milled with a dwell time which depends on the position. The module ``fibomat.optimize.vasile`` calculates these dwell times from a target depth profile with a numerical model of the sputter process, following the approach of [Nassar1998]_.

The result is a sequence of dwell time maps (one per slice) on a pixel grid. They can be exported to a normal :class:`Mill` using the :class:`~fibomat.mill.MatrixMill` and this mill can be used to rasterize a given shape (see :ref:`below <user_guide/dwell_time_optimization:exporting the dwell time maps>`).

.. warning:: The optimizer is not reworked yet: it works with plain floats in SI units (metres and seconds) instead of the dimensioned values of fib-o-mat, prints debug output and plots with matplotlib if ``verbose=True``. Importing ``fibomat.optimize`` needs the optional dependency numba (``pip install "fibomat[experimental]"``), although the optimizer does not use it.

The model
---------

The sample surface is described by the milled depth :math:`Z(x, y)` on a grid of :math:`n \times n` pixels with the size ``dx`` :math:`\times` ``dy``. The beam dwells for the time :math:`t(x, y)` on the centre of every pixel. The depth removed by one pass is

.. math::

    \Delta Z = s \cdot (K * t) \cdot Y(\theta(Z)),

where

    * :math:`K` is the beam profile: a Gaussian with the standard deviation ``sigma`` and the maximum 1, cut off at ``R * sigma``,
    * :math:`*` is the convolution over the grid,
    * :math:`Y(\theta)` is the sputter yield (atoms per ion) as a function of the local incidence angle :math:`\theta`, which follows from the gradient of the current surface (:math:`\cos\theta = 1 / \sqrt{1 + |\nabla Z|^2}`),
    * :math:`s` is the material scale: the ion flux density in the centre of the beam (``f_xy``, ions per m² and s) divided by the atomic density of the material (``h``, atoms per m³). It can also be set directly to a measured value (``material_scale``).

The sputter yield depends on the surface which is being milled, so the problem is not linear. The optimizer splits the target depth into slices. For every slice, the sputter yield is calculated from the surface after the previous slices and kept constant, so the dwell times of the slice are the solution of the linear least squares problem

.. math::

    \min_{t \geq 0} \frac{1}{2} \| s \cdot (K * t) \cdot Y - D \|^2,

where :math:`D` is the depth which should be removed in this slice. It is solved with a projected FISTA, which starts at the dwell times of the previous slice. Afterwards, the surface is updated with the model above and the next slice is calculated.

|:test_tube:| Solving the least squares problem
The current implementation does this FISTA steps to improve possible stability issues, however mostly FISTA did not seem to improve the solutions, just solving the equation without constraints and then projecting to values greater or equal 0 normally works as well.

Defining the process parameters
-------------------------------

All parameters of a run are collected in a :class:`ProcessConfig` (``fibomat.optimize.vasile.ProcessConfig``). All lengths are given in metres. ::

    from fibomat.optimize import vasile

    config = vasile.ProcessConfig(
        n=300,            # number of pixels in x and y direction
        dx=100e-9,        # pixel size in x direction (m)
        dy=100e-9,        # pixel size in y direction (m)
        sigma=170e-9,     # standard deviation of the ion beam (m)
        f_xy=7.2e22,      # ion flux density in the centre of the beam (ions / (m² s))
        h=9.6e28,         # atomic density of the material (atoms / m³)
        Y0=None, p=None, q=None,   # parameters of the Yamamura formula (see below)
    )

The field of view is ``n * dx``. The pixel size should be clearly smaller than the beam (``dx < sigma``), the field of view must contain the whole structure. Further parameters are

    * ``R``: the beam profile is cut off at ``R * sigma`` (default 3),
    * ``material_scale``: overrides ``f_xy / h``, e.g. with a value calibrated from a test structure,
    * ``sigma_smooth``: if larger than 0, the surface is smoothed with the beam profile before the gradient is calculated, which suppresses numerical artifacts,
    * ``use_numpy_grad``: calculate the gradient with finite differences (:func:`numpy.gradient`, default) instead of a spectral derivative,
    * ``K``: a custom beam profile (a 2D array on the pixel grid) instead of the Gaussian one.

The pixel ``(i, j)`` (row ``i`` = y, column ``j`` = x) of all maps has its centre at ``((j - (n - 1) / 2) * dx, (i - (n - 1) / 2) * dy)``, so the centre of the field of view is the origin.

The sputter yield
+++++++++++++++++

By default, the sputter yield is calculated with the Yamamura formula :func:`yamamura_sputter_yield` and the parameters ``Y0``, ``p`` and ``q`` of the :class:`ProcessConfig`. These parameters depend on the material and the ions used: if the Yamamura formula is used without them, a ``ValueError`` is raised. Every function which takes the incidence angle in radians (a NumPy array) and returns the sputter yield can be used instead, e.g. measured or simulated values ::

    import numpy as np

    angles_deg = np.array([0., 30., 60., 80., 89.])
    yields = np.array([0.8, 1.4, 4.1, 6.5, 0.2])

    def measured_yield(theta):
        return np.interp(np.rad2deg(theta), angles_deg, yields)

The function is passed as ``sputter_yield_func`` to :func:`process_full_target` and :func:`simulate_milling_from_dwell_times`.

Defining the target
-------------------

The target is a 2D array with the depth (in metres, positive into the sample) of every pixel. As an example, a paraboloid with the radius 3 µm and the depth 1 µm is used ::

    axis = (np.arange(config.n) - (config.n - 1) / 2) * config.dx
    X, Y = np.meshgrid(axis, axis)
    r = np.hypot(X, Y)

    radius, depth = 3e-6, 1e-6
    Z_target = np.where(r < radius, depth * (1 - (r / radius) ** 2), 0.)

A structure narrower than the beam cannot be milled. Hence, the target should be blurred with the beam profile first, which gives the target that can be reached ::

    Z_blurred = vasile.preprocess_Z(Z_target, config)

It is normally a good idea to avoid to steep angles in the target.

|:test_tube:| Sampling the target from a mill
+++++++++++++++++++++++++++++++++++++++++++++

If the shape is already described by a mill with a position dependent dwell time (e.g. a :class:`~fibomat.mill.DDDMill`), :func:`get_target_from_mill` samples its dwell time function on the pixel grid. It returns the sampled values in µs (multiplied by the repeats of the mill) and the pixel size in ``unit``. The values only describe the shape; they must be scaled to the wanted depth in metres. ::

    from fibomat.units import unit

    Z_shape, dx = vasile.get_target_from_mill(mill, resolution=config.n, fov=30 * unit('µm'), unit=unit('nm'))
    Z_target = Z_shape / Z_shape.max() * 1e-6   # maximum depth of 1 µm

Calculating the dwell times
---------------------------

:func:`process_full_target` calculates the dwell time maps slice by slice ::

    def no_postprocess(D_vec, t, C_dot, CT_dot, n):
        return t

    Z_final, dwell_maps = vasile.process_full_target(
        Z_blurred,
        dz=100e-9,                 # maximum depth per slice (m)
        config=config,
        postprocess=no_postprocess,
        slice_mode='envelope',
    )

``dwell_maps`` is a list with one flattened map (length ``n * n``) of dwell times in seconds per slice, ``Z_final`` the surface which is predicted by the model after all slices. The function ``postprocess`` is applied to the dwell times of every slice before the surface is updated. It receives the wanted slice depth ``D_vec``, the optimized dwell times ``t`` (both flattened), the forward model ``C_dot`` and its adjoint ``CT_dot`` (both map flattened arrays to flattened arrays) and ``n``, and returns the dwell times which are used. The example above uses the optimized dwell times unchanged.

The most important arguments are

    * ``dz``: the maximum depth per slice. Thinner slices follow the change of the sputter yield more closely but need more slices.
    * ``initial_slice_count`` and ``initial_slice_depth_factor``: the maximum depth of the first slices (default 0) is ``dz`` multiplied by this factor (default 0.5).
    * ``sputter_yield_func``: the sputter yield, see above (default: Yamamura formula, which needs ``Y0``, ``p`` and ``q`` in the :class:`ProcessConfig`).
    * ``total_passes``: the number of passes which are distributed evenly over the slices. Each slice is milled by several passes of a map with a correspondingly shorter dwell time.
    * ``record_surface_history``: if True, the surface after every slice is returned additionally (``Z_final, dwell_maps, history = ...``), e.g. for :func:`plot_surface_history`.
    * ``verbose``: plot the surface, the sputter yield and the residual every ``plot_every`` slices.

Slice modes
+++++++++++

The argument ``slice_mode`` defines how the target depth is distributed over the slices:

    * ``'residual'`` (default): every slice removes the remaining depth up to ``dz``. Shallow regions are finished in the first slices, deep regions are milled until the end.
    * ``'envelope'``: after slice :math:`k` of :math:`N`, the surface is planned as :math:`k / N \cdot Z_\text{target}`. Every point which has depth left is milled in every slice, so the whole structure deepens evenly and shallow regions are not removed too early.
    * ``'yield_rate'``: like ``'envelope'``, but the fractions are not equidistant. They are chosen such that the sputter yield changes by at most ``max_yield_change`` per slice (absolute, or relative to the yield at the start of the slice if ``relative_yield_change=True``), see :func:`compute_yield_rate_schedule`. ``dz`` is only an upper limit of the slice depth and may be ``None``.

Checking the result
+++++++++++++++++++

:func:`simulate_milling_from_dwell_times` applies the model to a list of dwell time maps and returns the milled surface. It can be used to check exported or modified dwell times, or the influence of a different sputter yield (two sputter yield functions can be compared in one run) ::

    Z_simulated = vasile.simulate_milling_from_dwell_times(dwell_maps, Z_blurred, config, sputter_yield_func=measured_yield)

With ``surface_oversampling``, the surface is calculated on a finer grid than the dwell times, while the beam still dwells on the pixel centres.

:func:`evaluate_accuracy` plots the target and the achieved profile through the centre, the error map and selected dwell time maps; :func:`plot_surface_history` plots the profile after every slice.

Exporting the dwell time maps
-----------------------------

To generate files that can be handed over to a microscope, the dwell time maps will need some treatment.
For example one might export each dwell map as a seperate pattern, for this the dwell times are stored in a :class:`~fibomat.mill.MatrixMill`, and any rasterization might be used, eg. the :class:`~fibomat.raster_styles.two_d.PixelSpiral` which is adapted to the discretized setting by visiting exactly the pixel centres of the map (no interpolation) along an Archimedean spiral. For this, the pitch of the raster style must be the pixel size and its ``grid_origin`` the centre of the pixel ``(0, 0)``. In any case it is recommended to rasterize the pattern with a pitch similar to the pixel size used in the vasile optimization, otherwise points get more or less exposure than assumed during the simulation which will lead to problems. ::

    import math

    from fibomat import shapes
    from fibomat.default_backends.fei import FEIStreamFile
    from fibomat.layout import Layout
    from fibomat.linalg import Vector
    from fibomat.mill import MatrixMill
    from fibomat.raster_styles.two_d import PixelSpiral

    n = config.n
    dx_um = config.dx * 1e6
    origin_um = -(n - 1) / 2 * dx_um             # centre of the pixel (0, 0)

    style = PixelSpiral(
        dx_um * unit('µm'),
        direction='out-in',                       # every pixel is visited twice per pass
        grid_origin=Vector(origin_um, origin_um) * unit('µm'),
        time_quantum=25 * unit('ns'),             # time resolution of the stream file
        skip_zero_dwell=True,
    )
    circle = shapes.Circle(r=3.5, center=(0, 0)) * unit('µm')   # area which is milled

    max_visit_us = 1.
    for i, dwell_map in enumerate(dwell_maps):
        total_us = dwell_map.reshape(n, n) * 1e6
        n_rep = max(math.ceil(total_us.max() / (2 * max_visit_us)), 1)
        mill = MatrixMill(total_us / (2 * n_rep), dx=dx_um, origin=(origin_um, origin_um), unit='µm')

        layout = Layout()
        site = layout.create_site(dim_position=Vector(0, 0) * unit('µm'), dim_fov=Vector(30, 30) * unit('µm'))
        site.create_pattern(dim_shape=circle, mill=mill, raster_style=style)
        layout.export(FEIStreamFile, n_rep=n_rep, margin=0.76).save(f'slice-{i}.str')

The total dwell time of a pixel is split into ``n_rep`` passes (the repetitions of the stream file) and two visits per pass (``'out-in'``), such that a single visit is not longer than ``max_visit_us``. The :class:`~fibomat.mill.MatrixMill` holds the dwell time per visit in µs.

Notes on the export:

    * Only the pixel centres inside the shape (here the circle) are exposed. The shape must contain all pixels with a dwell time.
    * It makes sense to experiment with the rasterization/the path, the beam will take.
    * The smaller ``max_visit_us`` is, the larger the effect of any rounding errors will become, including these caused by rounding to some unit in the final exported file (to improve this it might make sense to adapt the ``time_quantum`` implementation in :class:`fibomat.raster_styles.two_d.PixelSpiral` to the used raster style) and by the microscope needing some time between different passes of the same streamfile (to improve this, it might help to begin and end each pass in a less sensitive area of the shape).

A complete script is ``examples/vasile_export_to_streamfile.py``.

References
----------

.. [Nassar1998] R. Nassar, M. Vasile, W. Zhang; "Mathematical modeling of focused ion beam microfabrication." *J. Vac. Sci. Technol. B* 1 January 1998; 16 (1): 109–115. https://doi.org/10.1116/1.589763
