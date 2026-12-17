"""Provide the :class:`MatrixMill` class (dwell times given as a 2D matrix)."""
import numpy as np
import pint

from fibomat.mill.ddd_mill import DDDMill
from fibomat.units.registry import ureg

class MatrixMill(DDDMill):
    """Mill with dwell times given as a 2D matrix on a square pixel grid.

    The pixel ``(iy, ix)`` of the matrix has its centre at ``origin + (ix, iy) * dx``. A position gets the dwell time of
    the pixel whose centre is closest to it; positions outside the matrix get a dwell time of 0.
    """

    def __init__(self, dwell_matrix: np.ndarray, dx: float, origin=(0., 0.), unit: str = 'µm', repeats: int = 1):
        """
        Args:
            dwell_matrix (np.ndarray): dwell times in µs, shape (ny, nx), row index = y, column index = x.
            dx (float): pixel size in `unit`.
            origin (Tuple[float, float]): centre of the pixel (0, 0) in `unit`.
            unit (str): length unit of `dx`, `origin` and of the positions passed to the dwell time function. Raster
                styles pass positions in the length unit of the backend (µm for FEIStreamFile).
            repeats (int): number of repeats.

        Raises:
            ValueError: Raised if dwell_matrix is not 2D, not finite or negative, or dx is not positive and finite.
        """
        dwell_matrix = np.asarray(dwell_matrix, dtype=float)
        if dwell_matrix.ndim != 2:
            raise ValueError(f'dwell_matrix must be 2D, got shape {dwell_matrix.shape}.')
        if not np.all(np.isfinite(dwell_matrix)) or np.any(dwell_matrix < 0):
            raise ValueError('dwell_matrix must be finite and not negative.')
        if not np.isfinite(dx) or dx <= 0:
            raise ValueError(f'dx must be positive and finite, got {dx}.')

        self.dwell_matrix = dwell_matrix
        self.dx = float(dx)
        self.origin = (float(origin[0]), float(origin[1]))
        self.unit = unit

        super().__init__(dwell_time=self._lookup_dwell, repeats=repeats)

    def _lookup_dwell(self, point) -> pint.registry.Quantity:
        """Dwell time of the pixel whose centre is closest to `point` (given in :attr:`unit`)."""
        x, y = point
        ix = int(round((x - self.origin[0]) / self.dx))
        iy = int(round((y - self.origin[1]) / self.dx))

        if 0 <= ix < self.dwell_matrix.shape[1] and 0 <= iy < self.dwell_matrix.shape[0]:
            return ureg.Quantity(self.dwell_matrix[iy, ix], 'microsecond')
        return ureg.Quantity(0., 'microsecond')