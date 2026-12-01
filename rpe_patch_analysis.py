"""Compare frame selection in a retinal patch using existing paired registration."""
from contextlib import closing
from dataclasses import dataclass

import cv2
import numpy as np

from batch_registration import correlation
from quality_registration import FrameAverage, QualityAverages, detail_band, measure_repeatability, split_frames
from spectral_filter import RadialSpectrum, SpectralBand


MIN_PATCH_SIZE = 24
MIN_PATCH_COVERAGE = .70
PATCH_FRAME_LABELS = ('All usable', 'Sharpest half')


@dataclass(frozen=True)
class RpePatchFrameSelection:
    bounds: tuple[int, int, int, int]
    label: str
    indices: frozenset[int]


@dataclass
class RpePatchResult:
    bounds: tuple[int, int, int, int]
    averages: tuple[QualityAverages, QualityAverages]
    common: np.ndarray
    scores: tuple[float | None, float | None]
    spectra: tuple[np.ndarray, list[np.ndarray]] | None

    def select_frames(self, group):
        frames = self.averages[group].combined.frames
        return RpePatchFrameSelection(self.bounds, PATCH_FRAME_LABELS[group], frozenset(frame - 1 for frame in frames))


def _confocal_rank(image, valid, reference_detail):
    # Compare fine structure in the same retinal pixels and reward sharpness
    # only when it is supported by agreement with the confocal reference.
    core = cv2.erode(valid.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    if core.sum() < 64:
        return 0.
    layer = detail_band(np.where(valid, image, np.median(image[valid])), .8, 3)
    agreement = correlation(reference_detail, layer, core)
    if not agreement > 0:
        return 0.
    sharpness = np.std(layer[core]) / max(np.std(reference_detail[core]), 1e-6)
    return agreement * np.sqrt(np.clip(sharpness, .4, 1.4) * valid.mean())


def analyse_rpe_patch(review, bounds, edits, progress):
    """Rank confocal frames in a fixed patch and validate on the paired fluorescence."""
    left, top, right, bottom = bounds
    height, width = review.reference.shape
    if (min(right - left, bottom - top) < MIN_PATCH_SIZE or
            not (0 <= left < right <= width and 0 <= top < bottom <= height)):
        raise ValueError(f'Select a patch at least {MIN_PATCH_SIZE} × {MIN_PATCH_SIZE} pixels inside the image.')
    region = np.s_[top:bottom, left:right]
    shape = bottom - top, right - left
    indices = set(review.frames) - {review.reference_index}
    groups = split_frames(indices)['alternating']
    reference = review.reference[region]
    finite = np.isfinite(reference)
    background = np.median(reference[finite]) if finite.any() else 0.
    reference_detail = detail_band(np.where(finite, reference, background), .8, 3)
    confocal = FrameAverage.empty(shape)
    ranks = {}
    with closing(review.recording_frames(review.path, review.first, review.count)) as frames:
        for index, image in frames:
            progress(f'Ranking patch in confocal · frame {index + 1} of {review.first + review.count}')
            if index not in indices:
                continue
            aligned, valid = review.render(index, image, edits)
            aligned, valid = aligned[region], valid[region]
            if valid.mean() < MIN_PATCH_COVERAGE:
                continue
            ranks[index] = _confocal_rank(aligned, valid, reference_detail)
            confocal.add(index, aligned, valid)
    if not ranks:
        raise ValueError('The selected patch has too little registration coverage. Choose an area with higher coverage.')

    selected = set()
    for group in groups:
        ordered = sorted(group & ranks.keys(), key=lambda index: (-ranks[index], index))
        selected.update(ordered[:(len(ordered) + 1) // 2])

    partitions = {'alternating': groups}
    all_frames = QualityAverages(shape, partitions)
    sharp_frames = QualityAverages(shape, partitions)
    with closing(review.recording_frames(review.fluorescence_path, review.first, review.count)) as frames:
        for index, image in frames:
            progress(f'Comparing patch in fluorescence · frame {index + 1} of {review.first + review.count}')
            if index not in ranks:
                continue
            aligned, valid = review.render(index, image, edits)
            patch, support = aligned[region], valid[region]
            all_frames.add(index, patch, support)
            if index in selected:
                sharp_frames.add(index, patch, support)
    if not all_frames.combined.frames:
        raise ValueError('No fluorescence pixels contributed in the selected patch.')

    averages = all_frames, sharp_frames
    halves = [avg.halves['alternating'] for avg in averages]
    smallest_group = min(len(half.frames) for pair in halves for half in pair)
    minimum = min(5, max(1, smallest_group // 3))
    common = np.logical_and.reduce([half.coverage >= minimum for pair in halves for half in pair])
    common = cv2.erode(common.astype(np.uint8), np.ones((13, 13), np.uint8), borderType=cv2.BORDER_CONSTANT,
                       borderValue=0).astype(bool)
    scores, spectra = (None, None), None
    if smallest_group >= 2 and common.sum() >= 64:
        images = [(a.image(), b.image()) for a, b in halves]
        correlations = [measure_repeatability(a, b, common)['row_corrected'] for a, b in images]
        scores = tuple(value if value > -1 else None for value in correlations)
        spectra = patch_spectra(confocal.image(), images, common)
    return RpePatchResult(bounds, averages, common, scores, spectra)


def patch_spectra(confocal, fluorescence_pairs, support):
    """Compare annular power away from horizontal and vertical scanner axes."""
    height, width = support.shape
    bins = min(height, width) // 2
    edges = np.linspace(0., .5, bins + 1)
    frequency = (edges[1:] + edges[:-1]) / 2
    fy = np.fft.fftfreq(height)[:, None]
    fx = np.fft.rfftfreq(width)[None, :]
    radius = np.hypot(fx, fy)
    off_axis = (np.minimum(np.abs(fx), np.abs(fy)) > radius * np.sin(np.deg2rad(12)))
    valid = off_axis & (radius >= 1 / min(height, width)) & (radius < .5)
    ring = np.searchsorted(edges, radius[valid], side='right') - 1
    samples = np.bincount(ring, minlength=bins)
    distance = cv2.distanceTransform(support.astype(np.uint8), cv2.DIST_L2, 3)
    taper = np.hanning(height)[:, None] * np.hanning(width)[None, :] * np.minimum(1., distance / 4)

    def transform(image):
        weight = np.where(np.isfinite(image), taper, 0.)
        weight_sum = weight.sum()
        pixels = np.where(weight > 0, image, 0.)
        mean = (pixels * weight).sum() / max(weight_sum, 1e-12)
        return np.fft.rfft2((pixels - mean) * weight)

    def radial(power):
        sums = np.bincount(ring, weights=power[valid], minlength=bins)
        radial_power = np.divide(sums, samples, out=np.full(bins, np.nan), where=samples > 0)
        strength = np.max(np.abs(radial_power[samples > 0]), initial=0.)
        return radial_power / strength if strength > 1e-12 else np.full(bins, np.nan)

    profiles = [radial(np.abs(transform(confocal))**2)]
    profiles.extend(radial((transform(a) * transform(b).conj()).real) for a, b in fluorescence_pairs)
    return frequency, profiles


def validate_patch_band(band):
    low, high = band
    if not 0. <= low < high <= .5:
        raise ValueError('Enter a low and high frequency with 0 ≤ low < high ≤ 0.5.')


def filter_patch_band(image, band):
    """Suppress a radial frequency band with tapered edges in one patch image."""
    validate_patch_band(band)
    return RadialSpectrum(image).filter([SpectralBand('Remove', *band)])
