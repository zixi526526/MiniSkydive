"""Local translation tracking in screenshot pixels, with a fixed reference."""

import numpy as np
from PIL import Image


_RADIUS = 16
_MAX_STEP = 32
_SEARCH = _MAX_STEP + 5  # Observe peaks just outside the allowed displacement.
_y, _x = np.mgrid[-_RADIUS : _RADIUS + 1, -_RADIUS : _RADIUS + 1]
_ring = (_x**2 + _y**2 >= 9**2) & (_x**2 + _y**2 <= _RADIUS**2)
_DY, _DX = _y[_ring], _x[_ring]
# Irregular sampling avoids locking onto the phase of a regular grid.
_SAMPLE = np.random.default_rng(42).choice(len(_DY), 128, replace=False)


class PatchTracker:
    """Track a textured annulus. A failed update requires a fresh start."""

    def __init__(self) -> None:
        self._reference: np.ndarray | None = None

    def start(self, image: Image.Image, x: int, y: int) -> bool:
        self._reference = None
        r = _RADIUS
        if not (r <= x < image.width - r and r <= y < image.height - r):
            return False
        patch = image.crop((x - r, y - r, x + r + 1, y + r + 1))
        values = np.asarray(patch.convert("L"), dtype=np.int16)[_ring]
        # Require contrast across the patch, not just one pointer-shaped mark.
        if (
            values.std() < 12
            or sum(
                values[side].std() >= 9
                for side in (_DX < 0, _DX >= 0, _DY < 0, _DY >= 0)
            )
            < 3
        ):
            return False
        self._reference = values
        self._size = image.size
        self._point = (x, y)
        return True

    def update(self, image: Image.Image) -> tuple[int, int] | None:
        ref = self._reference
        self._reference = None
        if ref is None or image.size != self._size:
            return None
        x, y = self._point
        r = _RADIUS
        left, top = max(r, x - _SEARCH), max(r, y - _SEARCH)
        right = min(image.width - r, x + _SEARCH + 1)
        bottom = min(image.height - r, y + _SEARCH + 1)
        crop = image.crop((left - r, top - r, right + r, bottom + r))
        pixels = np.asarray(crop.convert("L"), dtype=np.int16)
        h, w = bottom - top, right - left
        # Accumulate over contiguous candidate planes. Cap outliers so that
        # a cursor left at the old position can obscure part of the ring.
        costs = np.zeros((h, w), dtype=np.int16)
        for i in _SAMPLE:
            a, b = r + _DY[i], r + _DX[i]
            costs += np.minimum(abs(pixels[a : a + h, b : b + w] - ref[i]), 64)

        row, col = np.unravel_index(costs.argmin(), costs.shape)
        nx, ny = int(left + col), int(top + row)
        if (nx - x) ** 2 + (ny - y) ** 2 > _MAX_STEP**2:
            return None
        best = int(costs[row, col])
        # Adjacent pixels can belong to the same broad peak.
        costs[max(0, row - 2) : row + 3, max(0, col - 2) : col + 3] = 32767
        if costs.min() < best * 1.25 + 3 * len(_SAMPLE):
            return None
        error = abs(pixels[row + r + _DY, col + r + _DX] - ref)
        if np.minimum(error, 64).mean() > 13 or (error > 24).mean() > 0.22:
            return None
        self._reference = ref
        self._point = (nx, ny)
        return self._point
