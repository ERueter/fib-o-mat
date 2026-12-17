"""Provide the :class:`MatrixMill` class (dwell times given as a 2D matrix)."""
import numpy as np
import pint

from fibomat.mill.ddd_mill import DDDMill
from fibomat.units.registry import ureg


__all__ = ['MatrixMill']


class MatrixMill(DDDMill):
    def __init__(self, dwell_matrix: np.ndarray, dx: float, origin=(0, 0), unit: str = "µm"):
        """
        dwell_matrix : 2D numpy array of dwell times in µs
        dx : pixel size in `unit`
        origin : physical coordinate of pixel (0,0) in `unit`
        """
        self.dwell_matrix = dwell_matrix
        self.dx = dx
        self.unit = unit
        self.origin = origin

        super().__init__(dwell_time=self._lookup_dwell, repeats=1)

    def _lookup_dwell(self, point) -> pint.registry.Quantity:
        x, y = point
        ox, oy = self.origin

        ix = int((x - ox) / self.dx)
        iy = int((y - oy) / self.dx)

        if 0 <= ix < self.dwell_matrix.shape[1] and 0 <= iy < self.dwell_matrix.shape[0]:
            return ureg.Quantity(self.dwell_matrix[iy, ix], "microsecond")
        return ureg.Quantity(0, "microsecond")

