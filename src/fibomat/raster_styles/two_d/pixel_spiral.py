"""Provide the :class:`PixelSpiral` raster style.

The style exposes the centres of a square pixel grid which lie inside a shape, sorted along an Archimedean spiral
whose arm spacing equals the pixel size. It is meant for dwell time maps computed on a pixel grid (e.g. by
:mod:`fibomat.optimize`): if the grid of the raster style and the grid of the dwell time map coincide, the beam visits
exactly the points the dwell times were computed for (no interpolation, no moiré between the spiral and the grid).

Example:
    >>> from fibomat.raster_styles.two_d import PixelSpiral
    >>> from fibomat.mill import Mill
    >>> from fibomat.shapes import Circle
    >>> from fibomat.units import unit
    >>> style = PixelSpiral(1. * unit('µm'), direction='outwards')
    >>> pattern = style.rasterize(Circle(r=1.5, center=(0, 0)) * unit('µm'), Mill(1. * unit('ms'), 1),
    ...                           unit('µm'), unit('ms'))
    >>> pattern.dwell_points.shape  # the pixel centres (0, 0), (±1, 0), (0, ±1) and (±1, ±1) lie inside the circle
    (9, 3)
    >>> pattern.positions[0].tolist()  # the spiral starts at the centre
    [0.0, 0.0]
"""
from __future__ import annotations

import math
import typing as t

import numpy as np

from fibomat.linalg import DimVector
from fibomat.mill import DDDMill, Mill
from fibomat.raster_styles._helpers import apply_repeats, check_length, empty_pattern, position_scale
from fibomat.raster_styles.rasterstyle import RasterStyle
from fibomat.rasterizedpattern import RasterizedPattern
from fibomat.shapes import DimShape
from fibomat.shapes.arc_spline import ArcSplineCompatible
from fibomat.units import DimFloat, LengthDimension, LengthUnit, TimeDimension, TimeUnit, check_units, scale_to

if t.TYPE_CHECKING:  # pragma: no cover
    from fibomat.shapes.arc_spline import ArcSpline


__all__ = ['PixelSpiral']


_DIRECTIONS = ('outwards', 'inwards', 'out-in', 'in-out')

# Tolerance (in units of the pitch) used to decide which grid lines lie inside the bounding box of the shape. Pixel
# centres exactly on the boundary are kept as candidates; the shape decides if they are exposed.
_GRID_TOLERANCE = 1e-9


def _closed_curve(shape: t.Any) -> ArcSpline:
    """Convert a shape to the closed curve whose enclosed area is exposed.

    Args:
        shape (Shape): shape which can be converted to an ArcSpline

    Returns:
        ArcSpline

    Raises:
        TypeError: Raised if the shape cannot be converted to an ArcSpline.
    """
    if isinstance(shape, ArcSplineCompatible):
        return shape.to_arc_spline()

    raise TypeError(f'PixelSpiral cannot fill a shape of type {type(shape).__name__}.')


def _spiral_order(points: np.ndarray, center: np.ndarray, pitch: float) -> np.ndarray:
    """Indices which sort points along an Archimedean spiral (outwards) with the arm spacing `pitch`.

    Each point is assigned to the arm ``k = round(r / pitch - phi / (2 pi))``, the points are sorted by
    ``k + phi / (2 pi)``. For points on a square grid with the spacing `pitch`, consecutive points are neighbours
    (distance `pitch` or `sqrt(2) * pitch`) except at the outer boundary of the shape, where the boundary cuts the last
    arms.

    Args:
        points (np.ndarray): points, shape (n, 2)
        center (np.ndarray): centre of the spiral, shape (2,)
        pitch (float): distance between the arms of the spiral (in the length unit of `points`)

    Returns:
        np.ndarray: indices into `points`, shape (n,)
    """
    rel = points - center
    radius = np.hypot(rel[:, 0], rel[:, 1])
    turns = np.mod(np.arctan2(rel[:, 1], rel[:, 0]), 2 * np.pi) / (2 * np.pi)  # angle in [0, 1) full turns
    arm = np.round(radius / pitch - turns)
    # stable sort: points with equal keys keep the (row-major) order of the grid
    return np.argsort(arm + turns, kind='stable')


def _quantize_along_path(dwell_times: np.ndarray, quantum: float, visits: int) -> np.ndarray:
    """Round the dwell times to multiples of `quantum` and carry the rounding error to the next point.

    The total time of all `visits` of a point (``visits * dwell_time``) is rounded, so the dose of a region is kept even
    if single dwell times are much shorter than the quantum. Points without an intended dose (dwell time <= 0) get no
    time and reset the carried error, so it is not dumped into regions which must not be exposed.

    Args:
        dwell_times (np.ndarray): dwell time per visit, in path order, shape (n,)
        quantum (float): time quantum in the unit of `dwell_times`
        visits (int): number of visits of every point per pass

    Returns:
        np.ndarray: number of quanta of all visits of every point together, shape (n,), dtype int64
    """
    steps = np.zeros(len(dwell_times), dtype=np.int64)
    error = 0.
    for k, value in enumerate(dwell_times):
        if value <= 0.:
            error = 0.
            continue
        wanted = visits * value + error
        steps[k] = max(round(wanted / quantum), 0)
        error = wanted - steps[k] * quantum
    return steps


def _without_zero_dwell(dwell_points: np.ndarray) -> np.ndarray:
    """Remove the dwell points with a dwell time of 0 unless this changes the bounding box of the points.

    Backends like :class:`~fibomat.default_backends.fei.FEIStreamFile` derive the field width and the centring from the
    bounding box of the points, so it must not change.

    Args:
        dwell_points (np.ndarray): dwell points, shape (n, 3)

    Returns:
        np.ndarray: dwell points (all of them if the bounding box would change)
    """
    keep = dwell_points[:, 2] > 0
    if not np.any(keep):
        return dwell_points

    positions = dwell_points[:, :2]
    if np.any(positions[keep].min(axis=0) != positions.min(axis=0)) or \
            np.any(positions[keep].max(axis=0) != positions.max(axis=0)):
        return dwell_points

    return dwell_points[keep]


class PixelSpiral(RasterStyle):
    """Expose the centres of a square pixel grid inside a shape, sorted along an Archimedean spiral.

    The pixel centres are ``grid_origin + (i, j) * pitch`` for integers `i`, `j`. All centres which lie inside the
    shape are exposed. They are sorted along a spiral around the centre of the bounding box of the shape whose arm
    spacing equals `pitch`, so the beam moves from one pixel to a neighbouring one.

    The dwell time of a spot is taken from the mill:

    * :class:`~fibomat.mill.Mill`: the constant dwell time for every spot.
    * :class:`~fibomat.mill.DDDMill` (e.g. :class:`~fibomat.mill.MatrixMill`): ``mill.dwell_time(position)`` with the
      position of the pixel centre in the output length unit of the backend (as in
      :class:`~fibomat.raster_styles.two_d.Spiral`).

    With the directions ``'out-in'`` and ``'in-out'`` every pixel is visited twice per pass, and each visit gets the full
    dwell time of the mill. Halve the dwell times if the dose per pass must stay the same. The whole pass is repeated
    ``mill.repeats`` times.

    If a `time_quantum` is given (e.g. the time resolution of the instrument, 25 ns for 16 bit FEI stream files), the
    dwell times are rounded to multiples of it and the rounding error is carried along the path (error diffusion), so
    the dose is kept locally even if single dwell times are shorter than the quantum. With ``'out-in'`` and ``'in-out'``
    the total time of both visits of a pixel is rounded and split between them (the outward visit gets the smaller
    half). The error is carried along the outward path.

    .. note:: To expose a dwell time map exactly at its pixel centres, `pitch` must be the pixel size of the map and
        `grid_origin` the centre of one of its pixels (e.g. ``Vector(*matrix_mill.origin) * unit(matrix_mill.unit)``).
    """

    @check_units
    def __init__(
        self,
        pitch: DimFloat[LengthDimension],
        direction: str = 'outwards',
        grid_origin: t.Optional[DimVector] = None,
        time_quantum: t.Optional[DimFloat[TimeDimension]] = None,
        skip_zero_dwell: bool = False,
    ):
        """
        Args:
            pitch (DimFloat[LengthDimension]): distance between the pixel centres and between the arms of the spiral,
                e.g. ``100 * unit('nm')``.
            direction (str): ``'outwards'`` (start in the centre), ``'inwards'`` (start at the boundary), ``'out-in'``
                (outwards, then the same points back inwards) or ``'in-out'`` (inwards, then back outwards).
            grid_origin (DimVector, optional): centre of one pixel of the grid, e.g. ``Vector(0, 0) * unit('µm')``.
                Defaults to the origin of the coordinate system of the shape.
            time_quantum (DimFloat[TimeDimension], optional): round the dwell times to multiples of this time with error
                diffusion along the path, e.g. ``25 * unit('ns')``. Defaults to no rounding.
            skip_zero_dwell (bool): leave out spots with a dwell time of 0 (e.g. after rounding), unless this changes
                the bounding box of the spots of one pass.

        Raises:
            DimensionError: Raised if pitch or time_quantum have not the dimension [length] or [time].
            ValueError: Raised if pitch or time_quantum are not positive and finite or direction is not supported.
            TypeError: Raised if grid_origin is neither None nor a DimVector.
        """
        self._pitch = check_length(pitch, 'pitch')

        if direction not in _DIRECTIONS:
            raise ValueError(f'direction must be one of {", ".join(repr(d) for d in _DIRECTIONS)}, got {direction!r}.')
        self._direction = direction

        if grid_origin is not None and not isinstance(grid_origin, DimVector):
            raise TypeError(
                f'grid_origin must be a DimVector (e.g. Vector(0, 0) * unit("µm")), got {type(grid_origin).__name__}.'
            )
        self._grid_origin = grid_origin

        if time_quantum is not None and (not math.isfinite(time_quantum.magnitude) or time_quantum.magnitude <= 0.):
            raise ValueError(f'time_quantum must be positive and finite, got {time_quantum!r}.')
        self._time_quantum = time_quantum

        self._skip_zero_dwell = bool(skip_zero_dwell)

    def __repr__(self) -> str:
        return (
            f'{self.__class__.__name__}(pitch={self._pitch!r}, direction={self._direction!r}, '
            f'grid_origin={self._grid_origin!r}, time_quantum={self._time_quantum!r}, '
            f'skip_zero_dwell={self._skip_zero_dwell!r})'
        )

    @property
    def dimension(self) -> int:
        return 2

    @property
    def pitch(self) -> DimFloat[LengthDimension]:
        """Distance between the pixel centres and between the arms of the spiral.

        Access:
            get
        """
        return self._pitch

    @property
    def direction(self) -> str:
        """Order in which the spiral is traversed (``'outwards'``, ``'inwards'``, ``'out-in'`` or ``'in-out'``).

        Access:
            get
        """
        return self._direction

    @property
    def grid_origin(self) -> t.Optional[DimVector]:
        """Centre of one pixel of the grid (None: the origin of the coordinate system of the shape).

        Access:
            get
        """
        return self._grid_origin

    @property
    def time_quantum(self) -> t.Optional[DimFloat[TimeDimension]]:
        """Time quantum the dwell times are rounded to (None: no rounding).

        Access:
            get
        """
        return self._time_quantum

    @property
    def skip_zero_dwell(self) -> bool:
        """If True, spots with a dwell time of 0 are left out (unless this changes the bounding box).

        Access:
            get
        """
        return self._skip_zero_dwell

    def _pixel_centres(self, curve: ArcSpline, pitch: float, origin: np.ndarray) -> np.ndarray:
        """Pixel centres inside the closed curve, in row-major order (rows of constant y, increasing x).

        Args:
            curve (ArcSpline): closed curve
            pitch (float): pixel size in the length unit of the curve
            origin (np.ndarray): centre of one pixel in the length unit of the curve, shape (2,)

        Returns:
            np.ndarray: pixel centres, shape (n, 2)
        """
        bbox = curve.bounding_box
        lower = (np.array([bbox.lower_left.x, bbox.lower_left.y]) - origin) / pitch
        upper = (np.array([bbox.upper_right.x, bbox.upper_right.y]) - origin) / pitch

        i_x = np.arange(math.ceil(lower[0] - _GRID_TOLERANCE), math.floor(upper[0] + _GRID_TOLERANCE) + 1)
        i_y = np.arange(math.ceil(lower[1] - _GRID_TOLERANCE), math.floor(upper[1] + _GRID_TOLERANCE) + 1)

        grid_x, grid_y = np.meshgrid(origin[0] + i_x * pitch, origin[1] + i_y * pitch)  # [row = y, column = x]
        candidates = np.column_stack([grid_x.ravel(), grid_y.ravel()])

        inside = np.fromiter((curve.contains(point) for point in candidates), dtype=bool, count=len(candidates))
        return candidates[inside]

    def rasterize(
        self,
        dim_shape: DimShape,
        mill: t.Union[Mill, DDDMill],
        out_length_unit: LengthUnit,
        out_time_unit: TimeUnit,
    ) -> RasterizedPattern:
        """Expose the pixel centres inside a shape along a spiral.

        Args:
            dim_shape (DimShape): closed shape with length unit (an ArcSpline compatible shape, e.g. a Circle).
            mill (Mill, DDDMill): mill with a constant or a position dependent dwell time
            out_length_unit (LengthUnit): length unit of the returned pattern
            out_time_unit (TimeUnit): time unit of the returned pattern

        Returns:
            RasterizedPattern: pattern (empty if no pixel centre lies inside the shape)

        Raises:
            TypeError: Raised if the shape cannot be filled or the mill is neither a Mill nor a DDDMill.
        """
        if not isinstance(mill, (Mill, DDDMill)):
            raise TypeError(f'PixelSpiral needs a Mill or a DDDMill, got {type(mill).__name__}.')

        curve = _closed_curve(dim_shape.shape)
        pitch = scale_to(dim_shape.unit, self._pitch)
        if self._grid_origin is None:
            origin = np.zeros(2)
        else:
            origin = np.array([
                scale_to(dim_shape.unit, self._grid_origin.x), scale_to(dim_shape.unit, self._grid_origin.y)
            ])

        centres = self._pixel_centres(curve, pitch, origin)
        if len(centres) == 0:
            return empty_pattern(out_length_unit, out_time_unit)

        bbox_center = curve.bounding_box.center
        centres = centres[_spiral_order(centres, np.array([bbox_center.x, bbox_center.y]), pitch)]

        positions = centres * position_scale(dim_shape.unit, out_length_unit)  # outward path order

        if isinstance(mill, Mill):
            dwell_times = np.full(len(positions), scale_to(out_time_unit, mill.dwell_time))
        else:
            dwell_times = np.array([scale_to(out_time_unit, mill.dwell_time(point)) for point in positions])

        quantum = None if self._time_quantum is None else scale_to(out_time_unit, self._time_quantum)

        if self._direction in ('out-in', 'in-out'):
            if quantum is None:
                outward_times, inward_times = dwell_times, dwell_times
            else:
                steps = _quantize_along_path(dwell_times, quantum, visits=2)
                outward_steps = steps // 2
                outward_times, inward_times = outward_steps * quantum, (steps - outward_steps) * quantum

            outward = np.column_stack([positions, outward_times])
            inward = np.column_stack([positions, inward_times])[::-1]
            dwell_points = np.concatenate([outward, inward] if self._direction == 'out-in' else [inward, outward])
        else:
            dwell_points = np.column_stack([positions, dwell_times])
            if self._direction == 'inwards':
                dwell_points = dwell_points[::-1]
            if quantum is not None:
                dwell_points[:, 2] = _quantize_along_path(dwell_points[:, 2], quantum, visits=1) * quantum

        if self._skip_zero_dwell:
            dwell_points = _without_zero_dwell(dwell_points)

        return RasterizedPattern(apply_repeats(dwell_points, mill.repeats), out_length_unit, out_time_unit)
