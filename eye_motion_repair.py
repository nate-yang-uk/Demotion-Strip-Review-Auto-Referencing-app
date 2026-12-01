"""Residual scanline correction for registered adaptive-optics images."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True, eq=False)
class ScannerCalibration:
    path: Path
    vertical: np.ndarray


@dataclass
class MotionRepair:
    source_rows: np.ndarray
    source_dx: np.ndarray
    support: np.ndarray
    dynamic: bool

    @property
    def remap(self):
        return self.source_rows, self.source_dx


def load_scanner_calibration(path, height):
    """Read Dubra fringe minima or explicit forward vertical displacement."""
    rows = np.arange(height, dtype=float)
    if path.suffix.lower() == '.mat':
        from scipy.io import loadmat

        values = loadmat(path).get('horizontal_fringes_indices_minima')
        if values is None:
            raise ValueError('The calibration MAT must contain horizontal_fringes_indices_minima.')
        minima = np.unique(np.asarray(values, dtype=float).ravel())
        minima = minima[np.isfinite(minima)] - 1  # MATLAB scanlines are one-based.
        if len(minima) < 8 or minima[0] < 0 or minima[-1] < height * .6:
            raise ValueError('The fringe calibration does not span enough of this scan.')
        index = np.arange(len(minima), dtype=float)
        start = min(9, len(minima) - 4)
        ideal = np.polyval(np.polyfit(index[start:], minima[start:], 1), index)
        vertical = np.interp(rows, minima, ideal - minima)
    else:
        values = np.loadtxt(path, delimiter=',', ndmin=2)
        if values.shape == (height, 1):
            vertical = values[:, 0]
        elif values.shape[0] >= 2 and values.shape[1] == 2:
            if np.any(np.diff(values[:, 0]) <= 0):
                raise ValueError('Calibration CSV row numbers must be strictly increasing.')
            vertical = np.interp(rows, values[:, 0], values[:, 1])
        else:
            raise ValueError('Use one vertical offset per scanline, or two CSV columns: scanline, vertical offset.')
    if not np.isfinite(vertical).all() or np.min(np.diff(rows + vertical)) < .4:
        raise ValueError('The calibration is non-finite or would fold or severely compress the scan.')
    return ScannerCalibration(path, vertical)


def estimate_motion_repair(fields, height, calibration=None, cutoff=20., minimum_support=3):
    """Estimate reference bias per scanline and invert it into a sampling map."""
    rows = np.arange(height, dtype=float)
    support = np.zeros(height, dtype=np.int32)
    correction = np.zeros((2, height))
    dynamic = False
    if len(fields) >= minimum_support:
        displacements = np.stack([np.stack((field.dx, field.dy)) for field in fields])
        valid = np.stack([field.valid_rows for field in fields]) & np.isfinite(displacements).all(axis=1)
        for offsets, keep in zip(displacements, valid):
            if keep.any():
                offsets -= np.median(offsets[:, keep], axis=1)[:, None]
        valid &= (np.abs(displacements) <= cutoff).all(axis=1)
        support = valid.sum(axis=0)
        reliable = support >= minimum_support
        if reliable.mean() >= 2 / 3:
            estimates = np.where(valid[:, None, reliable], displacements[:, :, reliable], np.nan)
            bias = np.nanmedian(estimates, axis=0)
            supported_rows = rows[reliable]
            insertion = np.searchsorted(supported_rows, rows)
            left = supported_rows[np.maximum(insertion - 1, 0)]
            right = supported_rows[np.minimum(insertion, len(supported_rows) - 1)]
            nearest_distance = np.minimum(np.abs(rows - left), np.abs(rows - right))
            taper = np.clip(1. - nearest_distance / 16., 0., 1.)
            for axis in range(2):
                line = np.interp(rows, supported_rows, bias[axis]) * taper
                correction[axis] = cv2.GaussianBlur(line[None, :], (13, 1), 2)[0]
            dynamic = True
    if not dynamic and calibration is None:
        return None
    static_y = calibration.vertical if calibration is not None else np.zeros(height)
    if len(static_y) != height:
        raise ValueError('Scanner calibration height differs from the current images.')
    # Reduce the dynamic correction only as much as needed to preserve scanline order.
    static_step = np.diff(rows + static_y)
    dynamic_step = np.diff(correction[1])
    compression = dynamic_step < 0
    if compression.any():
        gain = min(1., float(np.min((static_step[compression] - .35) / -dynamic_step[compression])))
        correction *= max(0., gain)
    forward = rows + static_y + correction[1]
    source_rows = np.interp(rows, forward, rows, left=np.nan, right=np.nan)
    source_dx = -np.interp(source_rows, rows, correction[0])
    return MotionRepair(source_rows, source_dx, support, dynamic)
