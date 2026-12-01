"""Overlapping horizontal strip NCC with a continuous output-to-input row map.

Strip shifts are residual to the globally aligned image. Resampling composes the
residual row field with the global xy inverse transform, using original pixels.
Rejected strips contribute no supported rows; long gaps are never filled blindly.
"""
from dataclasses import dataclass
from functools import cache
import cv2
import numpy as np


@dataclass
class StripOptions:
    height: int = 32
    overlap: int = 16
    max_shift: int = 16
    min_correlation: float = 0.4
    reject_saccades: bool = False

    def __post_init__(self):
        if not isinstance(self.height, int) or self.height < 4:
            raise ValueError('Strip height must be a whole number of at least 4 pixels.')
        if not isinstance(self.overlap, int) or not 0 <= self.overlap < self.height:
            raise ValueError('Strip overlap must be a whole number smaller than strip height.')
        if not isinstance(self.max_shift, int) or self.max_shift < 1:
            raise ValueError('Maximum strip displacement must be a positive whole number.')
        if not 0 <= self.min_correlation <= 1:
            raise ValueError('Strip correlation must be between 0 and 1.')


@dataclass
class StripField:
    dx: np.ndarray
    dy: np.ndarray
    valid_rows: np.ndarray
    accepted: int
    total: int
    scores: np.ndarray

    @property
    def rejected(self):
        return self.total - self.accepted


@dataclass(frozen=True)
class StripMatch:
    top: int
    bottom: int
    dx: float = 0.
    dy: float = 0.
    score: float | None = None
    issue: str = 'No usable match'
    accepted: bool = False


def scanline_texture_ratio(image):
    """Measure slow-axis versus fast-axis contrast across a four-pixel lag."""
    pixels = cv2.GaussianBlur(np.asarray(image, dtype=np.float32), (7, 3), 1.2, sigmaY=.7)
    margin = image.shape[1] // 10
    pixels = pixels[:, margin:image.shape[1] - margin]
    across = np.mean(np.abs(pixels[:, 4:] - pixels[:, :-4]), axis=1)
    between = np.mean(np.abs(pixels[4:] - pixels[:-4]), axis=1)
    denominator = (across[4:] + across[:-4]) / 2
    ratio = np.divide(between, denominator, out=np.full_like(between, np.inf),
                      where=denominator > 1e-4)
    return np.pad(ratio, (2, 2), mode='edge')


def stretched_scanlines(ratio, reference_level):
    """Find sustained streaks with unusually little cross-line contrast."""
    if not np.isfinite(reference_level) or reference_level <= 0:
        return np.zeros(len(ratio), dtype=bool)
    neighborhoods = np.lib.stride_tricks.sliding_window_view(np.pad(ratio, 5, mode='edge'), 11)
    suspect = np.median(neighborhoods, axis=1) < min(.85, .82 * reference_level)
    edges = np.flatnonzero(np.diff(np.r_[False, suspect, False]))
    rejected = np.zeros(len(ratio), dtype=bool)
    for top, bottom in zip(edges[::2], edges[1::2]):
        if bottom - top >= 8:
            rejected[max(top - 2, 0):bottom + 2] = True
    return rejected


def samples_stretched_rows(mask, coordinates):
    """Reject if bilinear sampling would touch a corrupted source row."""
    coordinates = np.asarray(coordinates)
    lower = np.clip(np.floor(coordinates).astype(int), 0, len(mask) - 1)
    upper = np.clip(np.ceil(coordinates).astype(int), 0, len(mask) - 1)
    inside = (coordinates >= 0) & (coordinates <= len(mask) - 1)
    return inside & (mask[lower] | mask[upper])


def window_sums(array, height, width, xp):
    integral = xp.pad(array.astype(xp.float64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return (integral[height:, width:] - integral[:-height, width:]
            - integral[height:, :-width] + integral[:-height, :-width])


def subpixel_peak(scores, y, x):
    shifts = []
    for axis, position in [(0, y), (1, x)]:
        if position == 0 or position == scores.shape[axis] - 1:
            shifts.append(0.)
            continue
        a, b = (scores[y - 1, x], scores[y + 1, x]) if axis == 0 else (scores[y, x - 1], scores[y, x + 1])
        c = scores[y, x]
        denominator = a - 2 * c + b
        shifts.append(float(np.clip(0.5 * (a - b) / denominator, -0.5, 0.5))
                      if np.isfinite([a, b, c]).all() and denominator < -1e-8 else 0.)
    return shifts


@cache
def quantized_remap_weights():
    # Older OpenCV builds look up bilinear weights on a 1/32-pixel grid.
    ramp = np.array([[0., 1.]], dtype=np.float32)
    position = np.array([[.4]], dtype=np.float32)
    sample = cv2.remap(ramp, position, np.zeros_like(position), cv2.INTER_LINEAR).item()
    return abs(sample - .4) > .001


class StripRegistration:
    def __init__(self, reference, options, backend='cpu', cancelled=None):
        self.reference = np.asarray(reference, dtype=np.float32)
        self.options, self.backend, self.cancelled = options, backend, cancelled
        self.shape = self.reference.shape
        if min(self.shape) < 8:
            raise ValueError('Strip registration needs images at least 8 pixels in both dimensions.')
        if backend == 'gpu':
            import cupy as cp
            from cupyx.scipy.ndimage import map_coordinates
            self.cp, self.map_coordinates = cp, map_coordinates
            from gpu_registration import CudaStripMatcher

            self.cuda_matcher = CudaStripMatcher(self.reference) if np.isfinite(self.reference).all() else None
            self.device_rows = cp.arange(self.shape[0], dtype=cp.float32)[:, None]
            self.device_columns = cp.arange(self.shape[1], dtype=cp.float32)[None, :]

    def identity(self):
        height = self.shape[0]
        return StripField(np.zeros(height), np.zeros(height), np.ones(height, dtype=bool), 0, 0, np.empty(0))

    def check_cancelled(self):
        if self.cancelled and self.cancelled():
            from average_avi import ProcessingCancelled
            raise ProcessingCancelled('Strip registration cancelled.')

    def estimate(self, aligned, coverage):
        return self.build_field(self.inspect(aligned, coverage))

    def inspect(self, aligned, coverage):
        self.check_cancelled()
        height, width = self.shape
        strip_height = min(self.options.height, height)
        step = max(1, self.options.height - self.options.overlap)
        starts = list(range(0, height - strip_height + 1, step))
        if starts[-1] != height - strip_height:
            starts.append(height - strip_height)
        margin = min(self.options.max_shift, (width - 8) // 2)
        valid = (coverage > 0.999) & np.isfinite(aligned)
        aligned = np.asarray(aligned, dtype=np.float32)
        matches = []
        regions = []
        for top in starts:
            self.check_cancelled()
            bottom = top + strip_height
            matches.append(StripMatch(top, bottom))
            columns = np.flatnonzero(valid[top:bottom].mean(axis=0) >= 0.95)
            if len(columns) < 8 + 2 * margin:
                continue
            left, right = max(margin, columns[0] + margin), min(width - margin, columns[-1] + 1 - margin)
            if right - left < 8:
                continue
            search_top, search_bottom = max(0, top - margin), min(height, bottom + margin)
            search_left, search_right = left - margin, right + margin
            template = self.reference[top:bottom, left:right]
            if np.std(template) < 1e-6:
                continue
            regions.append((len(matches) - 1, (top, bottom, left, right, search_top, search_bottom,
                                               search_left, search_right)))
        if self.backend == 'gpu' and self.cuda_matcher is not None and regions and np.isfinite(aligned).all():
            surfaces = self.cuda_matcher.scores(aligned, valid, [bounds for _, bounds in regions])
        else:
            surfaces = (self.cpu_scores(aligned, valid, bounds) for _, bounds in regions)
        for (index, bounds), ncc in zip(regions, surfaces, strict=True):
            self.check_cancelled()
            top, bottom, left, right, search_top, _, search_left, _ = bounds
            peak = np.unravel_index(np.argmax(ncc), ncc.shape)
            score = float(ncc[peak])
            if not np.isfinite(score):
                continue
            # A perfect integer match needs no parabolic refinement; neighboring
            # NCC samples can be asymmetric even when the true residual is zero.
            sub_y, sub_x = (0., 0.) if score >= 0.99999 else subpixel_peak(ncc, *peak)
            dx = search_left + peak[1] + sub_x - left
            dy = search_top + peak[0] + sub_y - top
            bounded = max(abs(dx), abs(dy)) <= self.options.max_shift
            accepted = bounded and score >= self.options.min_correlation
            issue = ''
            if not bounded:
                issue = 'Displacement too large'
            elif not accepted:
                issue = 'Low correlation'
            elif abs(dx) >= margin or abs(dy) >= margin:
                issue = 'Search limit reached'
            matches[index] = StripMatch(top, bottom, dx, dy, score, issue, accepted)
        return matches

    def cpu_scores(self, aligned, valid, bounds):
        top, bottom, left, right, search_top, search_bottom, search_left, search_right = bounds
        template = self.reference[top:bottom, left:right]
        search = np.s_[search_top:search_bottom, search_left:search_right]
        ncc = cv2.matchTemplate(aligned[search], template, cv2.TM_CCOEFF_NORMED)
        support = window_sums(valid[search], *template.shape, np) >= .98 * template.size
        ncc[~support] = -np.inf
        return ncc

    def build_field(self, matches, edits=None):
        """Override accepted shifts or exclude a match with a None edit."""
        edits = edits or {}
        height = self.shape[0]
        centers, dxs, dys, scores = [], [], [], []
        supported = np.zeros(height, dtype=bool)
        for index, match in enumerate(matches):
            shift = edits.get(index, (match.dx, match.dy) if match.accepted else None)
            if shift is None:
                continue
            centers.append((match.top + match.bottom - 1) / 2)
            dxs.append(shift[0])
            dys.append(shift[1])
            scores.append(match.score if match.score is not None else np.nan)
            supported[match.top:match.bottom] = True
        rows = np.arange(height, dtype=float)
        if centers:
            dx, dy = np.interp(rows, centers, dxs), np.interp(rows, centers, dys)
            supported &= np.gradient(rows + dy) > 0.1  # exclude folded slow-scan mappings
        else:
            dx = dy = np.zeros(height)
        return StripField(dx, dy, supported, len(centers), len(matches), np.asarray(scores))

    def warp(self, image, global_matrix, field):
        self.check_cancelled()
        if self.backend == 'gpu':
            cp = self.cp
            x = self.device_columns + cp.asarray(field.dx, dtype=cp.float32)[:, None]
            y = self.device_rows + cp.asarray(field.dy, dtype=cp.float32)[:, None]
            m = global_matrix
            sx = (m[0, 0] * x + m[0, 1] * y + m[0, 2]).astype(cp.float32, copy=False)
            sy = (m[1, 0] * x + m[1, 1] * y + m[1, 2]).astype(cp.float32, copy=False)
            valid = ((sx >= 0) & (sx <= self.shape[1] - 1) & (sy >= 0) & (sy <= self.shape[0] - 1)
                     & cp.asarray(field.valid_rows)[:, None])
            if quantized_remap_weights():
                sx, sy = cp.rint(sx * 32) / 32, cp.rint(sy * 32) / 32
            output = self.map_coordinates(cp.asarray(image, dtype=cp.float32), cp.stack([sy, sx]),
                                           order=1, mode='constant', cval=0, prefilter=False)
            return cp.asnumpy(output), cp.asnumpy(valid & cp.isfinite(output))
        y, x = np.indices(self.shape, dtype=np.float32)
        x += field.dx.astype(np.float32)[:, None]
        y += field.dy.astype(np.float32)[:, None]
        m = global_matrix
        sx, sy = m[0, 0] * x + m[0, 1] * y + m[0, 2], m[1, 0] * x + m[1, 1] * y + m[1, 2]
        sx, sy = sx.astype(np.float32), sy.astype(np.float32)
        valid = ((sx >= 0) & (sx <= self.shape[1] - 1) & (sy >= 0) & (sy <= self.shape[0] - 1)
                 & field.valid_rows[:, None])
        output = cv2.remap(np.asarray(image, dtype=np.float32), sx, sy, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return output, valid & np.isfinite(output)
