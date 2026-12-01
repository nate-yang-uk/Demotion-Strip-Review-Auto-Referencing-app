"""Recover usable scanlines in a paired recording after montage placement."""
from contextlib import closing, ExitStack
from dataclasses import dataclass, field, replace
from functools import lru_cache
from hashlib import blake2b

import cv2
import numpy as np

from average_avi import finish_average
from eye_motion_repair import estimate_motion_repair
from quality_registration import detail_band, measure_repeatability
from review_enhancements import (dewarp_channels, feather_weights, montage_matrix, render_montage_component,
                                 verify_montage_overlap)
from strip_registration import scanline_texture_ratio, stretched_scanlines, subpixel_peak


DEFAULT_MOTION = 'High'
MOTION_RECOVERY_COVERAGE = {'Low': 0., 'Medium': .65, 'High': .85}


@dataclass
class SampleRegion:
    bounds: tuple
    sx: np.ndarray
    sy: np.ndarray
    valid: np.ndarray

    def sample(self, image):
        pixels = cv2.remap(np.asarray(image, dtype=np.float32), self.sx, self.sy, cv2.INTER_LINEAR)
        return pixels, self.valid & np.isfinite(pixels)


def image_bounds(points, shape):
    height, width = shape
    x, y = np.maximum(0, np.floor(np.min(points, axis=0)).astype(int))
    right, bottom = np.minimum((width, height), np.ceil(np.max(points, axis=0)).astype(int))
    return np.s_[y:bottom, x:right]


@lru_cache(maxsize=4)
def coordinate_images(shape):
    return np.indices(shape, dtype=np.float32)


def baseline_region(review, index, pose, canvas_shape, *, correction=None):
    """Compose the existing scanline/patch warp with tile placement."""
    y, x = coordinate_images(review.reference.shape)
    sx, valid_x = review.render(index, x)
    sy, valid_y = review.render(index, y)
    valid = valid_x & valid_y
    if not valid.any():
        return None
    if correction is not None:
        geometry, support = dewarp_channels({'x': np.where(valid, sx, 0), 'y': np.where(valid, sy, 0)},
                                            {'valid': valid}, correction)
        sx, sy = geometry['x'], geometry['y']
        valid = support['valid'] >= .999
    corners = np.array([[0, 0], [x.shape[1], 0], [0, x.shape[0]], [x.shape[1], x.shape[0]]])
    bounds = image_bounds(corners @ pose[:, :2].T + pose[:, 2], canvas_shape)
    ys, xs = bounds
    size = xs.stop - xs.start, ys.stop - ys.start
    if min(size) <= 0:
        return None
    transform = pose.copy()
    transform[:, 2] -= [xs.start, ys.start]
    # Warp coordinate maps so the original intensity is sampled only at the end.
    support = cv2.warpAffine(valid.astype(np.float32), transform, size)
    sx = cv2.warpAffine(np.where(valid, sx, 0).astype(np.float32), transform, size)
    sy = cv2.warpAffine(np.where(valid, sy, 0).astype(np.float32), transform, size)
    keep = support >= .999
    return SampleRegion(bounds, sx, sy, keep) if keep.any() else None


@dataclass(frozen=True)
class StripPosition:
    row: float
    dx: float
    dy: float
    left: int
    right: int


@dataclass(frozen=True)
class SubstripRegistration:
    segments: tuple
    strip_height: int
    retried_rows: tuple = ()

    def region(self, canvas_shape, frame_shape):
        strips = [strip for segment in self.segments for strip in segment]
        border = self.strip_height / 2
        bounds = image_bounds([(min(s.left + s.dx for s in strips), min(s.row + s.dy for s in strips) - border),
                               (max(s.right + s.dx for s in strips), max(s.row + s.dy for s in strips) + border + 1)],
                              canvas_shape)
        ys, xs = bounds
        y = np.arange(ys.start, ys.stop)
        x = np.arange(xs.start, xs.stop)
        if not y.size or not x.size:
            return None
        sx = np.zeros((y.size, x.size), np.float32)
        sy = np.zeros_like(sx)
        support = np.zeros(sx.shape, np.uint8)
        height, width = frame_shape
        for segment in self.segments:
            rows = np.asarray([s.row + s.dy for s in segment])
            output_rows = (y >= rows[0] - border) & (y < rows[-1] + border)
            sub_y = y[output_rows]
            in_y = sub_y - np.interp(sub_y, rows, [s.dy for s in segment])
            in_x = x[None, :] - np.interp(sub_y, rows, [s.dx for s in segment])[:, None]
            left = np.interp(sub_y, rows, [s.left for s in segment])[:, None]
            right = np.interp(sub_y, rows, [s.right for s in segment])[:, None]
            source_top = max(0, segment[0].row - (self.strip_height - 1) / 2)
            source_bottom = min(height - 1, segment[-1].row + (self.strip_height - 1) / 2)
            good = ((in_y[:, None] >= source_top) & (in_y[:, None] <= source_bottom)
                    & (in_x >= np.maximum(0, left)) & (in_x <= np.minimum(width - 1, right - 1)))
            sx[output_rows] = np.where(good, in_x, sx[output_rows])
            sy[output_rows] = np.where(good, in_y[:, None], sy[output_rows])
            support[output_rows] += good
        keep = support == 1
        return SampleRegion(bounds, sx, sy, keep) if keep.any() else None


def ncc_peak(target, image, mask, cutoff, gap, *, subpixel=False):
    if np.std(image) < 1e-6 or not mask.any():
        return None
    scores = cv2.matchTemplate(target, image, cv2.TM_CCOEFF_NORMED)
    scores[~mask] = -1
    y, x = np.unravel_index(scores.argmax(), scores.shape)
    highest = scores[y, x]
    dy = dx = 0.
    if subpixel and cutoff <= highest < .99999 and 0 < y < scores.shape[0] - 1 and 0 < x < scores.shape[1] - 1:
        if mask[y - 1:y + 2, x - 1:x + 2].all():
            dy, dx = subpixel_peak(scores, y, x)
    scores[max(0, y - 4):y + 5, max(0, x - 4):x + 5] = -1
    return (x + dx, y + dy, float(highest)) if highest >= cutoff and highest - scores.max() >= gap else None


def windows_with_support(mask, shape):
    return cv2.matchTemplate(mask.astype(np.float32), np.ones(shape, np.float32), cv2.TM_CCORR) >= .995 * np.prod(shape)


def consensus(matches, tolerance):
    return max(([item for item in matches if np.hypot(item[2] - m[2], item[3] - m[3]) <= tolerance]
                for m in matches), key=lambda group: (len(group), sum(p[4] for p in group)), default=[])


def half_image(image):
    return cv2.resize(image.astype(np.float32), dsize=None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)


class SubstripMatcher:
    """Find a frame on the montage, then refine verified strips independently."""
    def __init__(self, reference, frame_shape):
        self.valid = np.isfinite(reference)
        self.usable = min(*reference.shape, *frame_shape) >= 48 and self.valid.any()
        if not self.usable:
            return
        filled = np.where(self.valid, reference, np.median(reference[self.valid])).astype(np.float32)
        self.reference = detail_band(filled, .8, 4)
        self.coarse = detail_band(half_image(filled), .7, 3)
        h, w = frame_shape
        self.patch_size = min(24, h // 4), min(36, w // 4)
        self.coarse_support = windows_with_support(half_image(self.valid), self.patch_size)
        self.strip_height = min(24, h // 3)
        self.strip_width = min(64, w // 3)
        self.strip_support = windows_with_support(self.valid, (self.strip_height, self.strip_width))

    def coarse_offset(self, frame, damaged):
        moving = detail_band(half_image(frame), .7, 3)
        height, width = self.patch_size
        h, w = moving.shape
        matches = []
        for y in np.linspace(6, h - height - 4, 5, dtype=int):
            if damaged[2 * y:2 * (y + height)].sum() > 3:
                continue
            for x in np.linspace(6, w - width - 6, 4, dtype=int):
                patch = moving[y:y + height, x:x + width]
                found = ncc_peak(self.coarse, patch, self.coarse_support, .48, .07)
                if found:
                    xx, yy, score = found
                    matches.append((x, y, xx - x, yy - y, score))
        group = consensus(matches, 3)
        if len(group) >= 4 and len({m[0] for m in group}) >= 2 and len({m[1] for m in group}) >= 2:
            return np.rint(2 * np.median([m[2:4] for m in group], axis=0)).astype(int)
        return None

    def match_strip(self, moving, y, offset, radius, cutoff):
        dx, dy = offset
        _, w = moving.shape
        canvas_h, canvas_w = self.reference.shape
        ph, pw = self.strip_height, self.strip_width
        matches = []
        for x in np.linspace(0, w - pw, 6, dtype=int):
            lo_x, hi_x = max(0, x + dx - radius), min(canvas_w - pw, x + dx + radius)
            lo_y, hi_y = max(0, y + dy - radius), min(canvas_h - ph, y + dy + radius)
            if lo_x > hi_x or lo_y > hi_y:
                continue
            target = self.reference[lo_y:hi_y + ph, lo_x:hi_x + pw]
            mask = self.strip_support[lo_y:hi_y + 1, lo_x:hi_x + 1]
            found = ncc_peak(target, moving[y:y + ph, x:x + pw], mask, cutoff, .06, subpixel=True)
            if found:
                xx, yy, score = found
                matches.append((x, y, lo_x + xx - x, lo_y + yy - y, score))
        group = consensus(matches, 2.5)
        if len(group) < 2:
            return None
        shift = np.median([m[2:4] for m in group], axis=0)
        return StripPosition(y + (ph - 1) / 2, float(shift[0]), float(shift[1]),
                             int(min(m[0] for m in group)), int(max(m[0] for m in group) + pw))

    def retry_strips(self, moving, damaged, starts, strips):
        """Re-match short gaps between compatible shifts in the same frame."""
        supported = [i for i, strip in enumerate(strips) if strip is not None]
        retried = set()
        for a, b in zip(supported, supported[1:]):
            if not 2 <= b - a <= 3 or damaged[starts[a]:starts[b] + self.strip_height].any():
                continue
            previous, following = strips[a], strips[b]
            left = np.array((previous.dx, previous.dy))
            right = np.array((following.dx, following.dy))
            if np.linalg.norm(right - left) > 5:
                continue
            for index in range(a + 1, b):
                expected = left + (right - left) * (index - a) / (b - a)
                offset = np.rint(expected).astype(int)
                strip = self.match_strip(moving, starts[index], offset, 5, .60)
                if strip is not None and np.linalg.norm((strip.dx, strip.dy) - expected) <= 3:
                    strips[index] = strip
                    retried.add(strip.row)
        return retried

    def register(self, frame, damaged, *, retry=False):
        if not self.usable or not np.isfinite(frame).all():
            return None
        offset = self.coarse_offset(frame, damaged)
        if offset is None:
            return None
        moving = detail_band(frame, .8, 4)
        ph = self.strip_height
        step = ph // 2
        starts = range(0, frame.shape[0] - ph + 1, step)
        strips = [None if damaged[y:y + ph].any() else self.match_strip(moving, y, offset, 16, .50)
                  for y in starts]
        retried = self.retry_strips(moving, damaged, starts, strips) if retry else set()
        segments = []
        segment = []
        for strip in strips:
            if strip is not None:
                if segment and (abs(strip.dy - segment[-1].dy) > .4 * step
                                or abs(strip.dx - segment[-1].dx) > .6 * step):
                    segments.append(segment)
                    segment = []
                segment.append(strip)
            elif segment:
                segments.append(segment)
                segment = []
        segments.append(segment)
        verified = tuple(tuple(group) for group in segments if len(group) >= 2)
        if sum(map(len, verified)) >= 3:
            rows = tuple(strip.row for group in verified for strip in group if strip.row in retried)
            return SubstripRegistration(verified, ph, rows)


@dataclass
class ClusterAverage:
    review: object
    images: dict
    coverage: dict
    frames: tuple
    dewarp: tuple | None = None

    @property
    def label(self):
        return f'Ref {self.review.reference_index + 1}'


def cluster_rejection_suggestions(tiles):
    """Prioritise low support and the weakest measured detail within a recording."""
    scores = {}
    for tile in tiles:
        quality = tile.review.quality or {}
        score = quality.get('comparison', {}).get(quality.get('method'), {}).get('score')
        if score is not None and np.isfinite(score):
            scores[tile.label] = score
    # Compare weak fluorescence with other tiles in the same acquisition.
    # With too few peers, flag only measured negative agreement.
    threshold = min(.08, np.quantile(list(scores.values()), .25)) if len(scores) >= 4 else 0.
    return {tile.label: reason for tile in tiles
            if (reason := cluster_rejection_reason(tile, scores.get(tile.label), threshold)) is not None}


def cluster_rejection_reason(tile, score, threshold):
    frames = len(tile.frames)
    if frames < 3:
        return f'Fewer than 3 contributing frames ({frames})'
    counts = np.minimum(tile.coverage['confocal'], tile.coverage['fluorescence'])
    height, width = counts.shape
    y, x = height // 10, width // 10
    covered = np.mean(counts[y:height-y, x:width-x] >= 3)
    if covered < .5:
        return f'Low paired coverage ({covered:.0%} of central pixels have 3+ frames)'
    if score is not None and score < threshold:
        return f'Weak fluorescence detail repeatability ({score:.3f})'
    return None


def select_montage_clusters(tiles, links, rejected):
    """Index the join editor by kept tiles while retaining original montage indices."""
    indices = tuple(i for i, tile in enumerate(tiles) if tile.label not in rejected)
    local = {original: i for i, original in enumerate(indices)}
    filtered = tuple(
        {model: [replace(link, fixed=local[link.fixed], moving=local[link.moving])
                 for link in matches if link.fixed in local and link.moving in local]
         for model, matches in by_model.items()}
        for by_model in links
    )
    return indices, filtered


def montage_component_indices(components, indices):
    return [{indices[i]: matrix.copy() for i, matrix in component.items()} for component in components]


@dataclass(frozen=True)
class FramePlacement:
    index: int
    tile: int
    recovered: SubstripRegistration | None = None
    baseline: bool = True


@dataclass
class MotionMontage:
    poses: dict
    before: dict
    after: dict
    coverage_before: dict
    coverage_after: dict
    frames: list
    repeatability: dict = field(default_factory=dict)
    tile_weights: dict = field(default_factory=dict)
    overlap_info: dict = field(default_factory=dict)
    rescue_support: np.ndarray | None = None
    automatic_rescue_quality: dict = field(default_factory=dict)


@dataclass
class AutomaticRescue:
    totals: dict
    counts: dict
    frames: list = field(default_factory=list)


def accepted_reference_dewarp(review):
    """Use a scanline correction only when disjoint frame sets estimate a similar bias."""
    if not review.strip_mode:
        return None
    height = review.reference.shape[0]
    halves = ([], [])
    for index in review.frames:
        if index == review.reference_index:
            continue
        field = review.field(index, {})
        if field.valid_rows.any():
            halves[((index - review.first) // 5) % 2].append(field)
    first, second = (estimate_motion_repair(half, height) for half in halves)
    if first is None or second is None:
        return None
    jointly_supported = (first.support >= 3) & (second.support >= 3)
    mismatch = np.hypot(first.source_rows - second.source_rows, first.source_dx - second.source_dx)
    jointly_supported &= np.isfinite(mismatch)
    if jointly_supported.mean() < .60 or np.median(mismatch[jointly_supported]) > 2.5:
        return None
    repair = estimate_motion_repair([*halves[0], *halves[1]], height)
    return repair.remap if repair is not None else None


def analyse_clusters(path, partner, first, count, references, backend, progress, *, warp_references=False,
                     motion=DEFAULT_MOTION):
    from reference_selection import cluster_around_references
    from strip_review_app import analyse_quality, collect_confocal_average, run_with_backend, video_frames

    with closing(video_frames(path, first, count)) as frames:
        clusters, _ = cluster_around_references(frames, references, lambda _: None)
    tiles = []
    for number, cluster in enumerate(clusters, 1):
        prefix = f'Cluster {number}/{len(clusters)}'
        progress(f'{prefix} · analysing relative to frame {cluster.reference + 1}')
        candidates, selected = run_with_backend(backend, lambda status: progress(f'{prefix} · {status}'),
            lambda device: analyse_quality(path, partner, first, count, cluster, (),
                                           lambda status: progress(f'{prefix} · {status}'), backend=device,
                                           include_local=motion != 'Low'))
        chosen = candidates[selected]
        confocal = collect_confocal_average(chosen.review, {}, lambda _: None)
        fluorescence = chosen.averages.combined
        averages = {'confocal': confocal, 'fluorescence': fluorescence}
        dewarp = accepted_reference_dewarp(chosen.review) if warp_references else None
        totals, coverage = dewarp_channels({name: average.total for name, average in averages.items()},
                                          {name: average.coverage for name, average in averages.items()}, dewarp)
        images = {name: finish_average(total, coverage[name]).astype(np.float32) for name, total in totals.items()}
        tiles.append(ClusterAverage(chosen.review, images, coverage, tuple(fluorescence.frames), dewarp))
    return tiles, find_cluster_montage_links(tiles, progress)


def montage_inputs(tiles, cluster_crops=None):
    images = {'confocal': [], 'fluorescence': []}
    coverage = {name: [] for name in images}
    for tile in tiles:
        bounds = (cluster_crops or {}).get(tile.label)
        if bounds is None:
            for name in images:
                images[name].append(tile.images[name])
                coverage[name].append(tile.coverage[name])
            continue
        region = crop_slice(bounds)
        shape = tile.images['confocal'].shape
        left, top, right, bottom = bounds
        if (not (0 <= left < right <= shape[1] and 0 <= top < bottom <= shape[0])
                or not ((tile.coverage['confocal'][region] > 0) & (tile.coverage['fluorescence'][region] > 0)).any()):
            raise ValueError(f'{tile.label} has no usable paired area inside its crop.')
        for name in images:
            masked = np.full(shape, np.nan, np.float32)
            masked[region] = tile.images[name][region]
            counts = np.zeros_like(tile.coverage[name])
            counts[region] = tile.coverage[name][region]
            images[name].append(masked)
            coverage[name].append(counts)
    return images['confocal'], images['fluorescence'], coverage


def find_cluster_montage_links(tiles, progress, cluster_crops=None):
    from ao_montaging import find_ao_links, partition_montage_links

    confocal, fluorescence, _ = montage_inputs(tiles, cluster_crops)
    progress('Finding overlap between cluster averages')
    links = find_ao_links(confocal, fluorescence, progress)
    return partition_montage_links(confocal, fluorescence, links)


def fit_automatic_montage(tiles, links, *, cluster_crops=None, rejected_joins=()):
    from ao_montaging import MODELS, fit_montage, partition_montage_links

    model = MODELS[0]
    accepted, pending = links
    confocal, _, _ = montage_inputs(tiles, cluster_crops)
    rejected_pairs = {frozenset(pair) for pair in rejected_joins}

    def available(link):
        return frozenset((tiles[link.fixed].label, tiles[link.moving].label)) not in rejected_pairs

    # Fluorescence can be too weak to verify a join independently. Require the
    # same spatially distributed confocal support used by the existing verifier.
    verified, for_review = partition_montage_links(confocal, [None] * len(tiles),
                                                   {model: [link for link in pending[model] if available(link)]})
    automatic = [link for link in accepted[model] if available(link)] + verified[model]
    components = fit_montage(len(tiles), automatic, [], model)

    def names(selected):
        return [[tiles[link.fixed].label, tiles[link.moving].label] for link in selected]

    joins = {'transform': model, 'mode': 'automatic', 'approved': names(automatic),
             'confocal_verified': names(verified[model]), 'left_for_review': names(for_review[model]),
             'landmarks': [], 'rejected': list(rejected_joins)}
    return components, joins


def paired_frames(path, partner, first, count):
    from strip_review_app import video_frames

    with ExitStack() as stack:
        streams = [stack.enter_context(closing(video_frames(source, first, count))) for source in (path, partner)]
        for (index, confocal), (paired_index, fluorescence) in zip(*streams, strict=True):
            if index != paired_index:
                raise ValueError('Channel frames are out of sync.')
            yield index, confocal, fluorescence


def independent_region(extra, baseline):
    """Accept new support only after the maps agree in their shared pixels."""
    if extra is None or baseline is None:
        return extra
    first_y, first_x = baseline.bounds
    second_y, second_x = extra.bounds
    top, left = max(first_y.start, second_y.start), max(first_x.start, second_x.start)
    bottom, right = min(first_y.stop, second_y.stop), min(first_x.stop, second_x.stop)
    if bottom <= top or right <= left:
        return None
    a = np.s_[top-first_y.start:bottom-first_y.start, left-first_x.start:right-first_x.start]
    b = np.s_[top-second_y.start:bottom-second_y.start, left-second_x.start:right-second_x.start]
    shared = baseline.valid[a] & extra.valid[b]
    if shared.sum() < 64:
        return None
    offset = np.hypot(baseline.sx[a][shared] - extra.sx[b][shared], baseline.sy[a][shared] - extra.sy[b][shared])
    if np.percentile(offset, 90) > 2.5:
        return None
    extra.valid[b] &= ~baseline.valid[a]
    return extra if extra.valid.any() else None


def frame_regions(entry, group, tiles):
    tile = tiles[entry.tile]
    review = tile.review
    shape = group.before['confocal'].shape
    baseline = (baseline_region(review, entry.index, group.poses[entry.tile], shape, correction=tile.dewarp)
                if entry.baseline else None)
    extra = entry.recovered.region(shape, review.reference.shape) if entry.recovered is not None else None
    extra = independent_region(extra, baseline)
    weights = group.tile_weights.get(entry.tile) if entry.tile in group.poses else group.rescue_support
    return tuple(limit_region(region, weights) for region in (baseline, extra))


def limit_region(region, weights):
    if region is None or weights is None:
        return region
    region.valid &= weights[region.bounds] > 0
    return region if region.valid.any() else None


def prepared_images(confocal, fluorescence, review):
    if review.preprocess is not None:
        return review.preprocess(confocal), review.preprocess(fluorescence)
    return confocal, fluorescence


def compare_recovery(totals, weights, extra_totals, extra_weights, baseline_counts, *, affected=None):
    """Score disjoint alternating five-frame blocks on identical supported pixels."""
    common = np.all(baseline_counts >= 3, axis=0)
    common = cv2.erode(common.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool)
    if affected is not None:
        common &= affected
    pixels = int(common.sum())
    if pixels < 128:
        return {'pixels': pixels, 'before': None, 'after': None}
    a, b = [finish_average(total, weight) for total, weight in zip(totals, weights, strict=True)]
    c, d = [finish_average(total, weight) for total, weight in
            zip(totals + extra_totals, weights + extra_weights, strict=True)]
    before = measure_repeatability(a, b, common)['row_corrected']
    after = measure_repeatability(c, d, common)['row_corrected']
    return {'pixels': pixels, 'before': before if before > -1 else None, 'after': after if after > -1 else None}


def validate_automatic_rescue(baseline, baseline_counts, explicit, explicit_counts, proposed, proposed_counts):
    """Compare paired detail where automatic strips touch supported existing pixels."""
    channels = ('confocal', 'fluorescence')
    counts = np.minimum(*(baseline_counts[ch] + explicit_counts[ch] for ch in channels))
    affected = np.any(np.minimum(*(proposed_counts[ch] for ch in channels)) > 0, axis=0)
    # A noisy fringe can improve while detail in a well-covered area falls.
    # Check that area independently with a mask defined by baseline counts.
    high_coverage = affected & (counts.sum(axis=0) >= 10)
    scores, covered_scores = {}, {}
    for name in channels:
        total, weight = (a + b for a, b in zip(baseline[name], explicit[name], strict=True))
        added, added_weight = proposed[name]
        scores[name] = compare_recovery(total, weight, added, added_weight, counts, affected=affected)
        covered_scores[name] = compare_recovery(total, weight, added, added_weight, counts, affected=high_coverage)
    if covered_scores['confocal']['pixels'] < 2048:
        covered_scores = {}
    checks = [scores, covered_scores]
    enough = all(r['pixels'] >= 2048 and r['before'] is not None and r['after'] is not None
                 for check in checks for r in check.values())
    tolerance = {'confocal': .005, 'fluorescence': .002}
    accepted = enough and all(r['after'] >= r['before'] - tolerance[name]
                              for check in checks for name, r in check.items())
    reason = ('Detail retained' if accepted else 'Detail repeatability fell' if enough
              else 'Insufficient shared pixels for validation')
    return {'accepted': accepted, 'reason': reason, 'repeatability': scores,
            'well_covered_repeatability': covered_scores}


def montage_source_frames(path, partner, first, count, tile_for_frame, kept, rescue, guarded):
    # Prefer existing and explicitly selected data when source frames duplicate.
    for recovery_only, eligible in ((False, kept), (True, rescue - guarded), (True, rescue & guarded)):
        if not eligible:
            continue
        with closing(paired_frames(path, partner, first, count)) as frames:
            for index, confocal, fluorescence in frames:
                tile = tile_for_frame.get(index)
                if tile in eligible:
                    yield index, tile, confocal, fluorescence, recovery_only


def match_rescue_frame(matchers, groups, frame, damaged, *, retry, destinations=None, preferred=None):
    """Use a verified match in the preferred montage or one unambiguous destination."""
    match = None
    indices = range(len(groups)) if destinations is None else destinations
    for index in indices:
        matcher, group = matchers[index], groups[index]
        registration = matcher.register(frame, damaged, retry=retry)
        if registration is None:
            continue
        region = limit_region(registration.region(group.before['confocal'].shape, frame.shape),
                              group.rescue_support)
        if region is None:
            continue
        if index == preferred:
            return index, registration, region
        if match is not None:
            return None
        match = index, registration, region
    return match


def recover_montages(path, partner, first, count, tiles, components, progress, *, rescue_clusters=(),
                     retry_strips=False, cluster_crops=None, donate_clusters=(), quality_checked_rescue=(),
                     motion=DEFAULT_MOTION):
    """Accumulate original frames in the approved canvas, including verified rescue strips."""
    rescue_below = MOTION_RECOVERY_COVERAGE[motion]
    use_rescue = rescue_below > 0 or bool(rescue_clusters or donate_clusters)
    cluster_crops = cluster_crops or {}
    stacks, partners, coverage = montage_inputs(tiles, cluster_crops)
    groups, matchers, sums, additions = [], [], [], []
    tile_groups = {}
    tile_for_frame = {index: i for i, tile in enumerate(tiles) for index in tile.review.cluster.members}
    for component in components:
        bounds = {tile: cluster_crops[tiles[tile].label] for tile in component if tiles[tile].label in cluster_crops}
        images, origin = render_montage_component(stacks, partners, component, coverage,
                                                 linear_coverage=True, tile_bounds=bounds)
        shape = images['confocal'].shape
        poses = {}
        for tile, pose in component.items():
            poses[tile] = montage_matrix(pose).astype(np.float64, copy=True)
            poses[tile][:, 2] -= origin
            tile_groups[tile] = len(groups)
        counts = {name: np.zeros((2, *shape), np.uint32) for name in images}
        recovered_counts = {name: count.copy() for name, count in counts.items()}
        if len(poses) > 1:
            gates, info, template = verify_montage_overlap(stacks, coverage['confocal'], poses, shape,
                                                           linear_coverage=True)
        else:
            gates, info, template = {}, {}, images['confocal']
        for tile, crop in bounds.items():
            mask = np.zeros(stacks[tile].shape, np.float32)
            mask[crop_slice(crop)] = 1
            footprint = cv2.warpAffine(mask, poses[tile], shape[::-1]) >= .999
            gates[tile] = footprint * gates.get(tile, 1.)
        groups.append(MotionMontage(poses, images, {}, counts, recovered_counts, [],
                                    tile_weights=gates, overlap_info=info,
                                    rescue_support=np.isfinite(template) if rescue_clusters or donate_clusters else None))
        if use_rescue:
            matchers.append(SubstripMatcher(template, stacks[next(iter(component))].shape))
        sums.append({name: (np.zeros((2, *shape), np.float32), np.zeros((2, *shape), np.float32)) for name in images})
        additions.append({name: (total.copy(), weights.copy()) for name, (total, weights) in sums[-1].items()})
    reference_levels = []
    if use_rescue:
        for tile in tiles:
            texture = scanline_texture_ratio(tile.review.reference)
            usable = texture[np.isfinite(texture)]
            reference_levels.append(np.median(usable) if usable.size else np.inf)

    rescue_tiles = {i for i, tile in enumerate(tiles) if tile.label in rescue_clusters and i not in tile_groups}
    guarded_tiles = {i for i, tile in enumerate(tiles) if tile.label in quality_checked_rescue}
    guarded_groups = {}
    donation_targets = {}
    if donate_clusters:
        strengths = [max(len(tiles[i].frames) for i in group.poses) for group in groups]
        for i, own in tile_groups.items():
            if tiles[i].label in donate_clusters and len(groups[own].poses) == 1:
                targets = [group for group, strength in enumerate(strengths)
                           if group != own and strength >= max(6, len(tiles[i].frames) + 1)]
                if targets:
                    donation_targets[i] = targets
    visited = set()
    visited_by_group = [set() for _ in groups]
    with closing(montage_source_frames(path, partner, first, count, tile_for_frame, tile_groups,
                                       rescue_tiles | donation_targets.keys(), guarded_tiles)) as frames:
        for index, tile, raw_confocal, raw_fluorescence, rescue_only in frames:
            donating = rescue_only and tile in donation_targets
            action = 'Matching rescue-only strips' if rescue_only else 'Registering into the montage'
            progress(f'{action} · frame {index - first + 1}/{count}')
            review = tiles[tile].review
            digest = blake2b(np.ascontiguousarray(raw_confocal), digest_size=16).digest()
            if digest in visited and not donating:
                continue
            confocal, fluorescence = prepared_images(raw_confocal, raw_fluorescence, review)
            baseline = recovered = extra = tile_weight = None
            if rescue_only:
                bad = stretched_scanlines(scanline_texture_ratio(confocal), reference_levels[tile])
                destinations = donation_targets.get(tile)
                # The first component is the primary montage. Try its locally
                # verified map first when its tiles already have an approved join.
                preferred = 0 if destinations and destinations[0] == 0 and len(groups[0].poses) > 1 else None
                match = match_rescue_frame(matchers, groups, confocal, bad, retry=retry_strips,
                                           destinations=destinations, preferred=preferred)
                if match is None:
                    continue
                group_index, recovered, extra = match
                group = groups[group_index]
            else:
                group_index = tile_groups[tile]
                group = groups[group_index]
                shape = group.before['confocal'].shape
                tile_weight = group.tile_weights.get(tile)
                if index in review.frames:
                    baseline = baseline_region(review, index, group.poses[tile], shape, correction=tiles[tile].dewarp)
                if rescue_below and (baseline is None or np.count_nonzero(baseline.valid.any(axis=1))
                                     < rescue_below * review.reference.shape[0]):
                    bad = stretched_scanlines(scanline_texture_ratio(confocal), reference_levels[tile])
                    recovered = matchers[group_index].register(confocal, bad, retry=retry_strips)
                    if recovered is not None:
                        extra = independent_region(recovered.region(shape, review.reference.shape), baseline)
                baseline, extra = (limit_region(region, tile_weight) for region in (baseline, extra))
            if baseline is None and extra is None:
                continue
            if digest in visited_by_group[group_index]:
                continue
            visited_by_group[group_index].add(digest)
            visited.add(digest)
            placement = FramePlacement(index, tile, recovered if extra is not None else None, baseline is not None)
            extra_totals = additions[group_index]
            extra_counts = group.coverage_after
            if rescue_only and tile in guarded_tiles:
                if group_index not in guarded_groups:
                    guarded_groups[group_index] = AutomaticRescue(
                        {name: (np.zeros_like(total), np.zeros_like(weights))
                         for name, (total, weights) in extra_totals.items()},
                        {name: np.zeros_like(counts) for name, counts in extra_counts.items()})
                trial = guarded_groups[group_index]
                trial.frames.append(placement)
                extra_totals, extra_counts = trial.totals, trial.counts
            else:
                group.frames.append(placement)
            half = ((index - first) // 5) % 2
            for region, totals, counts in ((baseline, sums[group_index], group.coverage_before),
                                            (extra, extra_totals, extra_counts)):
                if region is None:
                    continue
                for name, image in (('confocal', confocal), ('fluorescence', fluorescence)):
                    pixels, valid = region.sample(image)
                    # Each sampled frame contributes once. The accumulated weights
                    # already grow linearly with the number of valid samples.
                    weight = feather_weights(valid)
                    if tile_weight is not None:
                        weight *= tile_weight[region.bounds]
                    total, weights = totals[name]
                    total[half][region.bounds] += np.where(valid, pixels, 0) * weight
                    weights[half][region.bounds] += weight
                    counts[name][half][region.bounds] += valid

    for index, (group, totals, extra) in enumerate(zip(groups, sums, additions, strict=True)):
        if (trial := guarded_groups.get(index)) is not None:
            progress(f'Checking repeatable detail in montage group {index + 1}')
            check = validate_automatic_rescue(totals, group.coverage_before, extra, group.coverage_after,
                                              trial.totals, trial.counts)
            group.automatic_rescue_quality = {**check, 'tested_frames': [entry.index + 1 for entry in trial.frames]}
            if check['accepted']:
                group.frames.extend(trial.frames)
                for name, (total, weights) in extra.items():
                    new_total, new_weights = trial.totals[name]
                    total += new_total
                    weights += new_weights
                    group.coverage_after[name] += trial.counts[name]
        group.frames.sort(key=lambda entry: entry.index)
        for name, (total, weights) in totals.items():
            new_total, new_weights = extra[name]
            baseline_counts = group.coverage_before[name]
            group.repeatability[name] = compare_recovery(total, weights, new_total, new_weights, baseline_counts)
            group.before[name] = finish_average(total.sum(axis=0), weights.sum(axis=0)).astype(np.float32)
            group.coverage_before[name] = baseline_counts.sum(axis=0, dtype=np.uint32)
            group.coverage_after[name] = group.coverage_after[name].sum(axis=0, dtype=np.uint32) + group.coverage_before[name]
            group.after[name] = finish_average((total + new_total).sum(axis=0),
                                               (weights + new_weights).sum(axis=0)).astype(np.float32)
    return groups


def write_registered_videos(folder, group, number, source, partner, first, count, tiles, progress):
    from single_pass_interleave import recording_fps
    from strip_review_app import CORRECTED_AVI_CODEC, open_capture

    if not group.frames:
        return {}
    fps = recording_fps(source) or 30.
    height, width = group.after['confocal'].shape
    size = width + (-width % 4), height + height % 2
    frame_by_index = {entry.index: entry for entry in group.frames}
    sample_review = tiles[next(iter(group.poses))].review
    limits = {name: sample_review.video_intensity_limits(path)
              for name, path in (('confocal', source), ('fluorescence', partner))}
    with ExitStack() as stack:
        writers, files = {}, {}
        for name in limits:
            path = folder / f'{name}_montage_{number:02d}_corrected.avi'
            writer = cv2.VideoWriter(str(path), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*CORRECTED_AVI_CODEC),
                                     fps, size, isColor=False)
            stack.callback(writer.release)
            if not writer.isOpened():
                raise ValueError('Could not open the uncompressed grayscale AVI writer.')
            writers[name], files[name] = writer, path
        frames = stack.enter_context(closing(paired_frames(source, partner, first, count)))
        for index, confocal, fluorescence in frames:
            entry = frame_by_index.get(index)
            if entry is None:
                continue
            progress(f'Exporting group {number} · frame {index + 1}')
            tile = tiles[entry.tile]
            regions = [region for region in frame_regions(entry, group, tiles) if region is not None]
            if not regions:
                raise ValueError(f'Cannot reproduce the output placement for frame {index + 1}.')
            confocal, fluorescence = prepared_images(confocal, fluorescence, tile.review)
            for name, image in (('confocal', confocal), ('fluorescence', fluorescence)):
                lo, hi = limits[name]
                output = np.zeros((size[1], size[0]), np.uint8)
                for region in regions:
                    pixels, valid = region.sample(image)
                    target = output[region.bounds]
                    target[valid] = np.rint(np.clip((pixels[valid] - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
                writers[name].write(output)
    for path in files.values():
        with open_capture(path) as capture:
            if int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != len(frame_by_index):
                raise ValueError(f'{path.name} did not save all corrected frames.')
    return {'files': {name: path.name for name, path in files.items()}, 'fps': fps, 'size': size,
            'codec': CORRECTED_AVI_CODEC, 'intensity_limits': limits}


def crop_slice(bounds):
    if bounds is None:
        return np.s_[:, :]
    left, top, right, bottom = bounds
    return np.s_[top:bottom, left:right]


def export_montages(source, partner, first, count, tiles, groups, include_video, progress, joins=None, *,
                    crops=None, group_index=None, warp_references=None, rejected_clusters=(), rescue_clusters=(),
                    retry_strips=False, cluster_crops=None, cluster_review=None, manual_cluster_choices=(),
                    motion=DEFAULT_MOTION):
    from dataclasses import asdict
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import tifffile

    from quality_registration import display_detail
    from review_enhancements import publish_staged_directory, write_montage_image

    destination = source.with_name(f'{source.stem}_heavy_motion_montage')
    suffix = 2
    while destination.exists():
        destination = source.with_name(f'{source.stem}_heavy_motion_montage_{suffix}')
        suffix += 1
    selected = range(len(groups)) if group_index is None else (group_index,)
    metadata = []
    with TemporaryDirectory(dir=source.parent) as temporary:
        staged = Path(temporary) / destination.name
        staged.mkdir()
        for index in selected:
            group = groups[index]
            number = index + 1
            progress(f'Exporting averages and coverage for montage group {number}')
            bounds = (crops or {}).get(index)
            region = crop_slice(bounds)
            for name, image in group.after.items():
                stem = f'{name}_montage_{number:02d}'
                corrected = display_detail(image)
                write_montage_image(staged, stem, image)
                write_montage_image(staged, f'{stem}_background_removed', corrected)
                if bounds is not None:
                    write_montage_image(staged, f'{stem}_cropped', image[region])
                    write_montage_image(staged, f'{stem}_cropped_background_removed', corrected[region])
                tifffile.imwrite(staged / f'{stem}_coverage.tif', group.coverage_after[name])
                tifffile.imwrite(staged / f'{stem}_added_coverage.tif',
                                 group.coverage_after[name] - group.coverage_before[name])
            info = {'group_number': number,
                    'references': {tiles[tile].label: pose.tolist() for tile, pose in group.poses.items()},
                    'reference_dewarped': [tiles[tile].label for tile in group.poses
                                           if getattr(tiles[tile], 'dewarp', None) is not None],
                    'overlap_verification': group.overlap_info,
                    'source_frames': [entry.index + 1 for entry in group.frames],
                    'baseline_source_frames': [entry.index + 1 for entry in group.frames if entry.baseline],
                    'rescue_only_source_frames': [entry.index + 1 for entry in group.frames
                                                  if entry.tile not in group.poses],
                    'donated_source_frames': [entry.index + 1 for entry in group.frames
                                              if entry.tile not in group.poses
                                              and getattr((cluster_review or {}).get(tiles[entry.tile].label),
                                                          'action', None) == 'donate'],
                    'fine_detail_repeatability': group.repeatability,
                    'automatic_rescue_quality': group.automatic_rescue_quality,
                    'recovered_frames': {str(entry.index + 1): asdict(entry.recovered) for entry in group.frames
                                         if entry.recovered is not None}}
            if bounds is not None:
                info['crop_bounds_xyxy_zero_based_half_open'] = bounds
            if include_video:
                info['corrected_videos'] = write_registered_videos(staged, group, number, source, partner, first,
                                                                    count, tiles, progress)
            metadata.append(info)
        manifest = {'confocal': str(source), 'fluorescence': str(partner), 'first_frame': first + 1, 'frame_count': count,
                    'method': 'Approved confocal montage with local overlap verification and substrip recovery',
                    'reference_frames': [int(tile.label.removeprefix('Ref ')) for tile in tiles],
                    'rejected_clusters': [tile.label for tile in tiles if tile.label in rejected_clusters],
                    'rescue_clusters': [tile.label for tile in tiles if tile.label in rescue_clusters],
                    'cluster_crops': cluster_crops or {},
                    'cluster_review': {label: asdict(choice) for label, choice in (cluster_review or {}).items()},
                    'manual_cluster_choices': sorted(manual_cluster_choices),
                    'overlap_weighting': 'Linear pixel contributions with edge feathering and local confocal agreement',
                    'motion': motion,
                    'retry_weak_strips': retry_strips,
                    'warp_references': (any(getattr(tile, 'dewarp', None) is not None for tile in tiles)
                                        if warp_references is None else warp_references),
                    'repeatability': 'Alternating five-frame blocks. Before and after use the same pixels.',
                    'coordinates': 'Reference matrices map local pixels to the montage canvas. Frame identifiers start at 1.',
                    'groups': metadata, 'joins': joins}
        (staged / 'registration.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        publish_staged_directory(staged, destination)
    return destination



