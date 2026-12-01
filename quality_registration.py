"""Confocal reference refinement and split-half validation for paired AOSLO."""
from dataclasses import dataclass

import cv2
import numpy as np

from average_avi import finish_average
from batch_registration import correlation

DETAIL_BACKGROUND_SIGMA = 9.
DETAIL_BACKGROUND_FRACTION = .78


def split_frames(indices):
    """Partition the acquisition order before checking any registration results."""
    indices = tuple(sorted(indices))
    middle = len(indices) // 2
    block = max(1, min(5, len(indices) // 4))
    alternating = [indices[start::2 * block] for start in range(block)]
    first = frozenset(index for group in alternating for index in group)
    return {
        'chronological': (frozenset(indices[:middle]), frozenset(indices[middle:])),
        'alternating': (first, frozenset(indices) - first),
    }


def detail_band(image, fine, coarse):
    image = np.asarray(image, dtype=np.float32)
    return cv2.GaussianBlur(image, (0, 0), fine) - cv2.GaussianBlur(image, (0, 0), coarse)


def averaged_reference(seed, seed_index, frames, align, maximum=17):
    """Average well-aligned, well-covered confocal frames in the seed's grid."""
    detail = detail_band(seed, 1, 4)
    seed_sharpness = np.std(detail)
    height, width = seed.shape
    roi = np.zeros(seed.shape, dtype=bool)
    roi[height//4:3*height//4, width//4:3*width//4] = True
    candidates = []
    for index, image in frames:
        if index == seed_index:
            continue
        aligned, valid = align(index, image)
        supported = roi & cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        coverage = supported.sum() / roi.sum()
        if coverage < .52:
            continue
        local = detail_band(aligned, 1, 4)
        agreement = correlation(detail, local, supported)
        if agreement < .23:
            continue
        sharpness = np.clip(np.std(local[supported]) / max(seed_sharpness, 1e-6), .5, 1.25)
        rank = agreement * coverage * np.sqrt(sharpness)
        if len(candidates) < maximum - 1 or rank > candidates[-1][0]:
            candidates.append((rank, index, aligned, valid))
            candidates.sort(key=lambda item: (-item[0], item[1]))
            del candidates[maximum - 1:]
    total = seed.astype(np.float64).copy()
    count = np.ones(seed.shape, dtype=np.uint16)
    for _, _, aligned, valid in candidates:
        total[valid] += aligned[valid]
        count += valid
    return (total / count).astype(np.float32), [seed_index, *(item[1] for item in candidates)]


def display_detail(image):
    """A mild background correction for display, preserving the raw average."""
    valid = np.isfinite(image)
    if not valid.any():
        return image
    pixels = np.where(valid, image, 0).astype(np.float32)
    support = valid.astype(np.float32)
    broad = cv2.GaussianBlur(pixels, (0, 0), DETAIL_BACKGROUND_SIGMA)
    weights = cv2.GaussianBlur(support, (0, 0), DETAIL_BACKGROUND_SIGMA)
    background = broad / np.maximum(weights, 1e-6)
    detail = pixels - DETAIL_BACKGROUND_FRACTION * (background - np.median(background[valid]))
    return np.where(valid, detail, np.nan)


class PatchRefiner:
    """Match residual translations on a grid with confidence-weighted interpolation."""
    def __init__(self, reference, search=4):
        self.reference = detail_band(reference, .7, 4)
        self.search = search
        height, width = reference.shape
        self.half_height = min(14, max(5, height // 5))
        self.half_width = min(41, max(8, width // 4))
        coordinates = []
        for length, half, spacing in ((height, self.half_height, 19), (width, self.half_width, 42)):
            start = half + search + 3
            end = length - start
            if end < start:
                coordinates.append(np.array([], dtype=int))
                continue
            coordinates.append(np.unique(np.rint(np.linspace(start, end, 1 + int(np.ceil((end-start) / spacing))))
                                         .astype(int)))
        self.rows, self.columns = coordinates
        self.grid_y = self._grid_coordinates(height, self.rows)
        self.grid_x = self._grid_coordinates(width, self.columns)

    @staticmethod
    def _grid_coordinates(length, centers):
        if not len(centers):
            return np.zeros(length, dtype=np.float32)
        return np.interp(np.arange(length), centers, np.arange(len(centers))).astype(np.float32)

    def fit(self, moving, valid):
        if len(self.rows) * len(self.columns) < 3:
            return None
        radius = self.search
        detail = detail_band(moving, .7, 4)
        grid = np.zeros((len(self.rows), len(self.columns), 3), dtype=np.float32)
        for row, y in enumerate(self.rows):
            top, bottom = y - self.half_height, y + self.half_height
            for column, x in enumerate(self.columns):
                left, right = x - self.half_width, x + self.half_width
                bounds = np.s_[top-radius:bottom+radius, left-radius:right+radius]
                if not valid[bounds].all():
                    continue
                fixed = self.reference[top:bottom, left:right]
                if fixed.std() < 1e-6:
                    continue
                response = cv2.matchTemplate(detail[bounds], fixed, cv2.TM_CCOEFF_NORMED)
                _, peak, _, (ix, iy) = cv2.minMaxLoc(response)
                if peak < .48 or not (0 < ix < 2 * radius and 0 < iy < 2 * radius):
                    continue
                nearby = response[iy-1:iy+2, ix-1:ix+2].copy()
                response[iy-1:iy+2, ix-1:ix+2] = -1.
                if peak - response.max() < .04:
                    continue
                dy = iy - radius + self._offset(nearby[0, 1], peak, nearby[2, 1])
                dx = ix - radius + self._offset(nearby[1, 0], peak, nearby[1, 2])
                grid[row, column] = (dy * peak, dx * peak, peak)
        if np.count_nonzero(grid[..., 2]) < 3:
            return None
        return cv2.GaussianBlur(grid, (3, 3), .65, borderType=cv2.BORDER_CONSTANT)

    @staticmethod
    def _offset(before, peak, after):
        curvature = 2 * peak - before - after
        return float((after - before) / (2 * curvature)) if curvature > 1e-6 else 0.

    def maps(self, grid):
        x, y = np.meshgrid(self.grid_x, self.grid_y)
        dense = cv2.remap(grid, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # Shrink small, weakly supported corrections toward zero.
        weight = np.maximum(dense[..., 2], .28)
        return dense[..., 0] / weight, dense[..., 1] / weight


@dataclass
class FrameAverage:
    total: np.ndarray
    coverage: np.ndarray
    frames: list

    @classmethod
    def empty(cls, shape):
        return cls(np.zeros(shape, dtype=np.float64), np.zeros(shape, dtype=np.uint32), [])

    def add(self, index, image, valid):
        self.total[valid] += image[valid]
        self.coverage += valid
        self.frames.append(index + 1)

    def image(self):
        return finish_average(self.total, self.coverage)

    def median_central_coverage(self):
        height, width = self.coverage.shape
        y, x = height // 10, width // 10
        return float(np.median(self.coverage[y:height-y, x:width-x]))


class QualityAverages:
    def __init__(self, shape, partitions):
        self.partitions = partitions
        self.combined = FrameAverage.empty(shape)
        self.halves = {name: (FrameAverage.empty(shape), FrameAverage.empty(shape)) for name in partitions}
        self.groups = {
            index: [self.halves[name][half] for name, pair in partitions.items()
                    for half, indices in enumerate(pair) if index in indices]
            for index in set().union(*(group for pair in partitions.values() for group in pair))
        }

    def add(self, index, image, valid):
        if valid.any():
            self.combined.add(index, image, valid)
            for group in self.groups.get(index, ()):
                group.add(index, image, valid)


def measure_repeatability(first, second, common):
    fields = [np.where(np.isfinite(image), image, np.nanmedian(image)).astype(np.float32)
              for image in (first, second)]
    fine = [detail_band(field, 1.2, 3) for field in fields]
    broad = [detail_band(field, 2, 5) for field in fields]
    row_count = common.sum(axis=1, keepdims=True)
    flat = [field - (field * common).sum(axis=1, keepdims=True) / np.maximum(1, row_count)
            for field in fine]
    return {'fine': correlation(*fine, common), 'row_corrected': correlation(*flat, common),
            'broad': correlation(*broad, common)}


def compare_averages(candidates):
    """Use the same central pixels and coverage floor for every scored method."""
    height, width = candidates[0].combined.coverage.shape
    y, x = height // 10, width // 10
    roi = np.zeros((height, width), dtype=bool)
    roi[y:height-y, x:width-x] = True
    required = max(64, int(.15 * roi.sum()))
    scores = [{'score': None, 'frames': len(candidate.combined.frames)} for candidate in candidates]
    for name, groups in candidates[0].partitions.items():
        floor = min(5, max(1, min(map(len, groups)) // 3))
        masks = []
        for candidate in candidates:
            a, b = candidate.halves[name]
            support = ((a.coverage >= floor) & (b.coverage >= floor)).astype(np.uint8)
            masks.append(roi & cv2.erode(support, np.ones((13, 13), np.uint8)).astype(bool))
        comparable = [i for i, mask in enumerate(masks) if mask.sum() >= required]
        while comparable:
            common = np.logical_and.reduce([masks[i] for i in comparable])
            if common.sum() >= required:
                break
            comparable.remove(min(comparable, key=lambda i: masks[i].sum()))
        for i, score in enumerate(scores):
            a, b = candidates[i].halves[name]
            report = {'frames_a': a.frames, 'frames_b': b.frames, 'minimum_coverage': floor,
                      'pixels': 0, 'fine': None, 'row_corrected': None, 'broad': None}
            if i in comparable:
                report.update(pixels=int(common.sum()), **measure_repeatability(a.image(), b.image(), common),
                              median_coverage=[float(np.median(group.coverage[common])) for group in (a, b)])
            score[name] = report
    for score in scores:
        measurements = [score[name] for name in candidates[0].partitions]
        if all(item['pixels'] and item['fine'] > -1 and item['row_corrected'] > -1 for item in measurements):
            values = [.35 * item['fine'] + .65 * item['row_corrected'] for item in measurements]
            score['score'] = float(.65 * min(values) + .35 * max(values))
    return scores
