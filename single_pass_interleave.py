"""Headless paired interleave correction for the Heavy Motion app.

The monotone fitter and sampling helpers are shared in method with
slo_edge_refinement.py, the single-pass implementation used by the SLO reader.
"""
from contextlib import closing, ExitStack
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import tifffile

from batch_registration import correlation, fit_interleave_correction


def common_crop(bounds):
    start = max(pair[0] for pair in bounds)
    end = min(pair[1] for pair in bounds)
    if end - start < 2:
        raise ValueError('No common crop remains across all frames; reduce the correction')
    return int(start), int(end)


def fit_single_pass(image, parity, linear_shift):
    """Fit a monotone output-to-source map for one row parity."""
    from scipy.ndimage import gaussian_filter, gaussian_filter1d

    work = np.asarray(image, dtype=float)
    height, width = work.shape
    if min(height, width) < 12 or parity not in (0, 1):
        raise ValueError('Single-pass fitting requires at least 12 rows and columns.')
    if not np.isfinite(work).all() or not np.isfinite(linear_shift):
        raise ValueError('Single-pass fitting requires finite pixels and shift.')
    rows = np.arange(parity, height, 2)
    rows = rows[(rows > 0) & (rows < height - 1)]
    reference = (work[rows-1] + work[rows+1]) / 2
    moving = work[rows]
    if min(reference.std(), moving.std()) <= 1e-5:
        raise ValueError('Select a frame with texture on both row parities.')

    def normalize_columns(values):
        values = values - values.mean(axis=0)
        return values / np.maximum(values.std(axis=0), 1e-5)

    samples_per_pixel = 4
    x = np.arange(width)
    shift = (linear_shift + width/2) % width - width/2
    shift = round(shift * samples_per_pixel) / samples_per_pixel
    radius = min(128., .2125 * width)
    ticks = np.arange(-round(radius * samples_per_pixel), round(radius * samples_per_pixel)+1)
    deltas = ticks / samples_per_pixel
    # Compute column correlations on a quarter-pixel source grid. Periodic
    # sampling permits searching beyond the TIFF boundary; output support is
    # evaluated separately on the unwrapped trajectory.
    grid = np.arange(width * samples_per_pixel) / samples_per_pixel
    filtered = gaussian_filter(moving, (.8, .6), mode=('nearest', 'wrap'))
    moving_grid = normalize_columns(_sample_periodic(filtered, grid))
    ref = normalize_columns(gaussian_filter(reference, (.8, .6), mode=('nearest', 'wrap')))
    scores = np.empty((width, len(ticks)), dtype=float)
    for start in range(0, width, 128):
        stop = min(start + 128, width)
        indices = ((x[start:stop, None] - shift) * samples_per_pixel).astype(int) + ticks
        similarity = ref[:, start:stop].T @ moving_grid / len(rows)
        scores[start:stop] = np.take_along_axis(similarity, indices % len(grid), axis=1)
    scores = gaussian_filter1d(scores, 1.5, axis=0)
    edge = round(width * .1875)
    prior = np.full(width, .017)
    prior[:edge] = prior[width-edge:] = .004
    scores -= prior[:, None] * (deltas / max(8., width * .0875))**2

    # The path may advance by 0.25 to 2 source pixels per output column.
    # Limiting the complete map avoids repeated columns and folded geometry.
    increments = np.arange(-3, 5)
    indices = np.arange(len(ticks))
    parents = np.empty(scores.shape, dtype=np.int32)
    previous = scores[0]
    candidates = np.full((len(increments), len(ticks)), -np.inf)
    for column in range(1, width):
        for k, step in enumerate(increments):
            low, high = max(0, step), min(len(ticks), len(ticks) + step)
            candidates[k, low:high] = previous[low-step:high-step] - .04 * (step/4)**2
        choice = candidates.argmax(axis=0)
        parents[column] = indices - increments[choice]
        previous = scores[column] + candidates[choice, indices]
    path = np.empty(width, dtype=int)
    path[-1] = np.argmax(previous)
    for column in range(width-1, 0, -1):
        path[column-1] = parents[column, path[column]]
    if np.median(scores[x, path]) < .15:
        raise ValueError('The rows do not align reliably. Check the starting shift or select a clearer frame.')
    return x - shift + gaussian_filter1d(deltas[path], 2, mode='nearest')


def _sample_periodic(rows, coordinates):
    left = np.floor(coordinates).astype(int)
    fraction = coordinates - left
    width = rows.shape[1]
    return rows[:, left % width] * (1 - fraction) + rows[:, (left+1) % width] * fraction


def single_pass_bounds(source):
    """Keep the unwrapped source segment containing the central output column."""
    source = np.asarray(source, dtype=float)
    if source.ndim != 1 or not np.isfinite(source).all() or np.any(np.diff(source) < .25 - 1e-8):
        raise ValueError('Invalid single-pass sampling map.')
    width = len(source)
    if width < 2:
        raise ValueError('Single-pass sampling map is too narrow.')
    origin = np.floor(source[width//2] / width) * width
    start = int(np.searchsorted(source, origin, side='left'))
    end = int(np.searchsorted(source, origin+width-1, side='right'))
    # The fit is smoothed across the seam. Leave three output columns at
    # either crossed boundary before trusting the neighbouring estimate.
    start += 3 if start else 0
    end -= 3 if end < width else 0
    if end - start < 2:
        raise ValueError('No valid crop remains after single-pass correction.')
    return start, end


def apply_single_pass(image, source, parity):
    corrected = image.copy()
    corrected[parity::2] = _sample_periodic(image[parity::2], source)
    return corrected


ROW_PARITY = 1
FIT_INTERVAL = 20


@dataclass(frozen=True)
class CorrectedPair:
    pair: tuple[Path, Path]
    count: int
    shape: tuple[int, int]
    before: float
    after: float


def is_corrected(path):
    return path.stem.lower().endswith('_corrected')


def interpolate_map(anchors, maps, index):
    right = int(np.searchsorted(anchors, index))
    if right == 0:
        return maps[0]
    if right == len(anchors):
        return maps[-1]
    if anchors[right] == index:
        return maps[right]
    fraction = (index - anchors[right - 1]) / (anchors[right] - anchors[right - 1])
    return (1 - fraction) * maps[right - 1] + fraction * maps[right]


def alignment_score(image):
    rows = np.arange(ROW_PARITY, image.shape[0] - 1, 2)
    neighbor = np.diff((image[rows - 1] + image[rows + 1]) / 2, axis=1)
    moving = np.diff(image[rows], axis=1)
    return correlation(neighbor, moving, np.isfinite(neighbor) & np.isfinite(moving))


def recording_fps(source):
    """Read the rate from an AVI, TIFF metadata, or this correction's provenance."""
    from strip_review_app import open_capture

    fps = None
    if source.suffix.lower() == '.avi':
        with open_capture(source) as capture:
            fps = capture.get(cv2.CAP_PROP_FPS)
    else:
        with tifffile.TiffFile(source) as stack:
            fps = (stack.imagej_metadata or {}).get('fps')
        if not fps:
            for name in ('interleave_correction.json', 'recording.json'):
                sidecar = source.parent / name
                if not sidecar.is_file():
                    continue
                try:
                    fps = json.loads(sidecar.read_text(encoding='utf-8')).get('fps')
                except (OSError, ValueError, AttributeError):
                    continue
                if fps:
                    break
    try:
        fps = float(fps)
    except (TypeError, ValueError):
        return None
    return fps if np.isfinite(fps) and fps > 0 else None


def correct_interleave_pair(confocal, fluorescence, progress):
    """Fit on confocal, verify on sampled frames, and write a paired float stack."""
    from heavy_motion import paired_frames
    from review_enhancements import publish_staged_directory
    from strip_review_app import video_frames, video_info

    if any(is_corrected(path) for path in (confocal, fluorescence)):
        raise ValueError('Select the original channel pair for interleave correction.')
    count, (height, width) = video_info(confocal)
    if video_info(fluorescence) != (count, (height, width)):
        raise ValueError('Confocal and fluorescence must have the same frame count and dimensions.')
    if min(height, width) < 12:
        raise ValueError('Interleave correction requires at least 12 rows and columns.')

    anchors = sorted({*range(0, count, FIT_INTERVAL), count - 1})
    validation = [(a + b) // 2 for a, b in zip(anchors, anchors[1:]) if b - a > 1]
    # A one- or two-frame recording can only be checked on its fitted frames.
    validation = validation or anchors
    samples = set(anchors) | set(validation)
    progress('Reading confocal frames for interleave fitting')
    with closing(video_frames(confocal, 0, count)) as frames:
        pilot = {index: image.astype(np.float32) for index, image in frames if index in samples}
    coarse = fit_interleave_correction([pilot[index] for index in anchors])
    shift = -coarse.source_offset if coarse is not None else 0.
    good_anchors, maps = [], []
    for number, index in enumerate(anchors, 1):
        progress(f'Fitting interleave map {number}/{len(anchors)}')
        try:
            coords = fit_single_pass(pilot[index], ROW_PARITY, shift)
            single_pass_bounds(coords)
        except ValueError:
            continue
        good_anchors.append(index)
        maps.append(coords)
    if not maps:
        raise ValueError('Could not fit a reliable even-row correction from the confocal frames.')

    def map_for(index):
        return interpolate_map(good_anchors, maps, index)

    left, right = common_crop([single_pass_bounds(map_for(index)) for index in range(count)])
    comparisons = []
    for index in validation:
        image = pilot[index]
        original = alignment_score(image[:, left:right])
        corrected = alignment_score(apply_single_pass(image, map_for(index), ROW_PARITY)[:, left:right])
        if min(original, corrected) > -1:
            comparisons.append((original, corrected))
    if not comparisons or float(np.median(np.diff(comparisons, axis=1))) < .02:
        return None
    before, after = (float(value) for value in np.median(comparisons, axis=0))

    destination = confocal.parent / 'interleave_corrected'
    suffix = 2
    while destination.exists():
        destination = destination.with_name(f'interleave_corrected_{suffix}')
        suffix += 1
    names = [f'{path.stem}_interleave_corrected.tif' for path in (confocal, fluorescence)]
    metadata = {'method': 'single-pass monotone row alignment', 'row_parity_zero_based': ROW_PARITY,
                'confocal': str(confocal), 'fluorescence': str(fluorescence), 'fps': recording_fps(confocal),
                'frame_count': count, 'crop_columns': [left, right], 'coarse_shift': shift,
                'alignment_before': before, 'alignment_after': after,
                'validation_frames': [index + 1 for index in validation],
                'anchor_frames': [index + 1 for index in good_anchors],
                'source_column_maps': [coords.tolist() for coords in maps]}
    with TemporaryDirectory(dir=confocal.parent) as temporary:
        staged = Path(temporary) / destination.name
        staged.mkdir()
        paths = [staged / name for name in names]
        with ExitStack() as stack:
            writers = [stack.enter_context(tifffile.TiffWriter(path, bigtiff=True)) for path in paths]
            frames = stack.enter_context(closing(paired_frames(confocal, fluorescence, 0, count)))
            for index, primary, secondary in frames:
                progress(f'Correcting paired scanlines · frame {index + 1}/{count}')
                coords = map_for(index)
                for writer, image in zip(writers, (primary, secondary), strict=True):
                    corrected = apply_single_pass(image, coords, ROW_PARITY)[:, left:right]
                    writer.write(corrected.astype(np.float32), photometric='minisblack', metadata=None)
        shape = height, right - left
        if any(video_info(path) != (count, shape) for path in paths):
            raise ValueError('Could not verify the corrected stacks.')
        (staged / 'interleave_correction.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        publish_staged_directory(staged, destination)
    return CorrectedPair(tuple(destination / name for name in names), count, shape, before, after)

