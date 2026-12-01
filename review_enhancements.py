"""Quality-guided strip settings and correction of reference-frame distortion."""
from dataclasses import replace
from tempfile import TemporaryDirectory
from pathlib import Path
import json
from time import sleep

import cv2
import numpy as np
import tifffile

from average_avi import average_preview, display_limits, finish_average
from quality_registration import detail_band, display_detail
from strip_registration import StripOptions, StripRegistration


def suggest_strips(reference, aligned_frames, search, heights, progress):
    """Prefer the shortest strip that retains enough supported scanlines."""
    selected = None
    for height in sorted(set(min(h, reference.shape[0]) for h in heights)):
        progress(f'Evaluating {height}-pixel strips')
        options = StripOptions(height, height // 2, search, 0)
        engine = StripRegistration(reference, options)
        matches = [engine.inspect(frame, coverage) for frame, coverage in aligned_frames]
        scores = [m.score for frame in matches for m in frame if m.accepted and m.score is not None]
        estimated = float(np.clip(np.mean(scores) + np.std(scores), .35, .85)) if scores else .4
        thresholds = sorted({round(estimated, 2), *(t for t in (.35, .4, .45) if t < estimated)},
                            reverse=True)
        for threshold in thresholds:
            support = [engine.build_field([replace(m, accepted=m.accepted and m.score >= threshold)
                                          for m in frame]).valid_rows.mean() for frame in matches]
            coverage = float(np.median(support))
            result = (replace(options, min_correlation=threshold), coverage)
            if coverage >= 2 / 3:
                return result
            if selected is None or coverage > selected[1]:
                selected = result
    return selected


def reference_dewarp(fields, minimum_support=3):
    """Invert the median accepted displacement after removing global translation."""
    if len(fields) < minimum_support:
        return None
    rows = np.arange(len(fields[0].dx), dtype=float)
    valid_rows = np.stack([f.valid_rows for f in fields])
    supported = valid_rows.sum(axis=0) >= minimum_support
    if supported.mean() < 2 / 3:
        return None

    def median_axis(axis):
        values = np.stack([getattr(f, axis) for f in fields])
        # Remove each frame's bulk shift so only intra-frame shape contributes.
        values -= np.array([np.median(v[valid]) for v, valid in zip(values, valid_rows)])[:, None]
        median = np.nanmedian(np.where(valid_rows[:, supported], values[:, supported], np.nan), axis=0)
        return np.interp(rows, rows[supported], median)

    dx, dy = median_axis('dx'), median_axis('dy')
    destination_rows = rows + dy
    if np.any(np.diff(destination_rows) <= .1):
        return None
    source_rows = np.interp(rows, destination_rows, rows, left=np.nan, right=np.nan)
    source_dx = -np.interp(source_rows, rows, dx)
    return source_rows, source_dx


def dewarp_channels(totals, counts, correction):
    if correction is None:
        return totals, counts
    source_rows, source_dx = correction
    shape = next(iter(totals.values())).shape
    map_y = np.broadcast_to(source_rows[:, None], shape).astype(np.float32)
    map_x = (np.arange(shape[1])[None, :] + source_dx[:, None]).astype(np.float32)

    def warp(image):
        return cv2.remap(image.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT)

    return ({name: warp(image) for name, image in totals.items()},
            {name: warp(count) for name, count in counts.items()})


def _montage_features(image, sift):
    lo, hi = display_limits(image)
    valid = np.isfinite(image)
    encoded = np.where(valid, np.clip((image - lo) / (hi - lo), 0, 1), 0)
    mask = cv2.erode(valid.astype(np.uint8) * 255, np.ones((7, 7), np.uint8))
    return sift.detectAndCompute((255 * encoded).astype(np.uint8), mask)


def _phase_montage_link(fixed, moving):
    if fixed.shape != moving.shape:
        return None
    valid = np.isfinite(fixed), np.isfinite(moving)
    if not all(mask.mean() >= .15 for mask in valid):
        return None
    normalized = []
    for image, mask in zip((fixed, moving), valid):
        pixels = image[mask]
        spread = pixels.std()
        if spread < 1e-6:
            return None
        normalized.append(np.where(mask, (image - pixels.mean()) / spread, 0).astype(np.float32))
    shift, response = cv2.phaseCorrelate(*normalized)
    if response < .14 or not np.isfinite((*shift, response)).all():
        return None
    height, width = fixed.shape
    dx, dy = map(round, shift)
    y0, y1 = max(0, -dy), min(height, height - dy)
    x0, x1 = max(0, -dx), min(width, width - dx)
    if y1 <= y0 or x1 <= x0:
        return None
    a = np.s_[y0:y1, x0:x1]
    b = np.s_[y0+dy:y1+dy, x0+dx:x1+dx]
    support = valid[0][a] & valid[1][b]
    if support.sum() < fixed.size * .14:
        return None
    score = np.corrcoef(fixed[a][support], moving[b][support])[0, 1]
    return -np.asarray(shift) if np.isfinite(score) and score >= .42 else None


def montage_links(images):
    """Find confidence-ranked translations between confocal averages."""
    sift = cv2.SIFT_create(nfeatures=2200)
    features = [_montage_features(image, sift) for image in images]
    matcher = cv2.BFMatcher()
    links = []
    for i, (keypoints, descriptors) in enumerate(features):
        for j in range(i):
            previous_keys, previous_desc = features[j]
            link = None
            if descriptors is not None and previous_desc is not None:
                pairs = matcher.knnMatch(descriptors, previous_desc, k=2)
                deltas = np.array([np.subtract(previous_keys[a.trainIdx].pt, keypoints[a.queryIdx].pt)
                                   for pair in pairs if len(pair) == 2 for a, b in [pair]
                                   if a.distance < .75 * b.distance])
                if len(deltas) >= 5:
                    consensus = np.linalg.norm(deltas[:, None] - deltas, axis=2) < 3.
                    inliers = consensus[np.argmax(consensus.sum(axis=1))]
                    if inliers.sum() >= max(5, .35 * len(deltas)):
                        link = (int(inliers.sum()), j, i, np.median(deltas[inliers], axis=0))
            if link is None:
                shift = _phase_montage_link(images[j], images[i])
                if shift is not None:
                    link = (4, j, i, shift)
            if link is not None:
                links.append(link)
    return links


def montage_placements(images, manual_links=()):
    return connected_placements(len(images), montage_links(images), manual_links)


def connected_placements(count, links, manual_links=()):
    manual = list(manual_links)
    # Put manual relationships in a spanning forest first. An automatic link
    # never takes the place of a specified relationship, even indirectly.
    parents = list(range(count))

    def root(i):
        while parents[i] != i:
            i = parents[i]
        return i

    priorities = [(float('inf'), a, b, np.asarray(offset)) for a, b, offset in manual]
    priorities += sorted(links, key=lambda link: link[0], reverse=True)
    forest = []
    for weight, a, b, offset in priorities:
        first, second = root(a), root(b)
        if first != second:
            parents[second] = first
            forest.append((weight, a, b, offset))
    components = []
    remaining = set(range(count))
    while remaining:
        origin = min(remaining)
        placements = {origin: np.zeros(2)}
        while True:
            for _, a, b, offset in forest:
                if (a in placements) != (b in placements):
                    if a in placements:
                        placements[b] = placements[a] + offset
                    else:
                        placements[a] = placements[b] - offset
                    break
            else:
                break
        remaining.difference_update(placements)
        components.append(placements)
    return components


def load_exported_clusters(folder, source, include_coverage=False, *, include_source=False):
    """Load averages from a single recording's distinct reference clusters."""
    recordings = {}
    for manifest in sorted(folder.glob('*/registration.json'), key=lambda p: p.stat().st_mtime):
        try:
            data = json.loads(manifest.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        cluster = data.get('auto_reference_cluster')
        saved_source = data.get('source')
        if cluster and saved_source and (source is None or Path(saved_source) == source.resolve()):
            recordings.setdefault(Path(saved_source), {})[cluster['suggested_reference']] = (manifest.parent, data)
    recordings = {path: exports for path, exports in recordings.items() if len(exports) >= 2}
    if not recordings:
        raise ValueError('Choose a parent folder containing exports from at least two reference clusters.')
    if len(recordings) > 1:
        raise ValueError('This folder has clusters from several recordings. Load the intended recording and use Build montage.')
    saved_source, exports = next(iter(recordings.items()))
    fluorescence_sources = {data['fluorescence_source'] for _, data in exports.values()
                            if data.get('fluorescence_source')}
    if len(fluorescence_sources) > 1:
        raise ValueError('Export the clusters with the same fluorescence AVI before building a paired montage.')
    stacks, partners, folders = [], [], []
    coverage = {'confocal': [], 'fluorescence': []}
    for path, data in exports.values():
        stacks.append(tifffile.imread(path / ('confocal_average.tif' if data.get('fluorescence_source') else 'average.tif')))
        partner = path / 'fluorescence_average.tif'
        partners.append(tifffile.imread(partner) if partner.is_file() else None)
        if partners[-1] is not None and partners[-1].shape != stacks[-1].shape:
            raise ValueError(f'The two averages in {path.name} have different sizes.')
        folders.append(path)
        if include_coverage:
            for name in coverage:
                prefix = f'{name}_' if data.get('fluorescence_source') else ''
                counts = path / f'{prefix}coverage.tif'
                coverage[name].append(tifffile.imread(counts)
                                      if (name == 'confocal' or partners[-1] is not None) and counts.is_file() else None)
    result = (stacks, partners, folders)
    if include_coverage:
        result += (coverage,)
    if include_source:
        result += (saved_source if saved_source.is_file() else folder / saved_source.name,)
    return result


def export_cluster_montage(folder, source, progress):
    stacks, partners, folders = load_exported_clusters(folder, source)
    progress(f'Matching {len(stacks)} cluster averages')
    components = montage_placements(stacks)
    if max(map(len, components)) < 2:
        raise ValueError('No clusters had a reliable spatial match. The saved averages remain available separately.')
    return write_montages(source.parent, source, stacks, partners, folders, components)


def feather_weights(valid, feather_width=24):
    """Taper valid pixels toward each outer edge and each coverage hole."""
    padded = np.pad(valid.astype(np.uint8), 1)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    ramp = np.clip(distance / feather_width, 0., 1.)
    return ramp * ramp * (3. - 2. * ramp)


def overlap_correlation(fixed, moving, mask):
    """Local Pearson correlation at the fitted pose, over shared samples only."""
    def window(values):
        return cv2.boxFilter(values, cv2.CV_32F, (31, 31), normalize=False, borderType=cv2.BORDER_CONSTANT)

    a, b = np.where(mask, fixed, 0), np.where(mask, moving, 0)
    n = window(mask.astype(np.float32))
    support = np.maximum(n, 1)
    sa, sb = window(a), window(b)
    covariance = window(a * b) - sa * sb / support
    va, vb = window(a * a) - sa * sa / support, window(b * b) - sb * sb / support
    usable = mask & (n >= .65 * 31**2) & (va > 1e-5) & (vb > 1e-5)
    energy = np.sqrt(np.maximum(va, 0) * np.maximum(vb, 0))
    return np.divide(covariance, energy, out=np.zeros_like(covariance), where=usable)


def verify_montage_overlap(stacks, coverage, poses, shape, *, linear_coverage=False):
    """Allow secondary tiles to blend where their confocal detail agrees locally."""
    indices = tuple(poses)
    images, priority, supported, bands = {}, {}, {}, {}
    size = shape[::-1]
    for index, matrix in poses.items():
        image = stacks[index]
        valid = np.isfinite(image)
        counts = coverage[index] if coverage is not None else None
        if counts is not None:
            valid &= counts > 0
        mask = cv2.warpAffine(valid.astype(np.float32), matrix, size) >= .999
        pixels = cv2.warpAffine(np.where(valid, image, 0).astype(np.float32), matrix, size)
        feather = feather_weights(valid)
        enough = mask
        if counts is not None:
            placed_counts = cv2.warpAffine(np.where(valid, counts, 0).astype(np.float32), matrix, size)
            enough = mask & (placed_counts >= 3)
            support = np.where(valid, counts, 0).astype(np.float32)
            feather *= support if linear_coverage else np.sqrt(support)
        raw = cv2.warpAffine(feather, matrix, size)
        priority[index] = np.where(mask, cv2.GaussianBlur(raw, (0, 0), 8), 0)
        images[index] = pixels
        supported[index] = enough
        fill = float(np.median(image[valid])) if valid.any() else 0.
        bands[index] = detail_band(np.where(mask, pixels, fill), .8, 4)
    priorities = np.stack([priority[i] for i in indices])
    present = priorities.max(axis=0) > 0
    primary = priorities.argmax(axis=0)
    overlap = np.count_nonzero(priorities, axis=0) > 1
    blended = np.zeros(shape, bool)
    gates = {key: ((primary == number) | ~present).astype(np.float32) for number, key in enumerate(indices)}
    for number, fixed in enumerate(indices):
        for position in range(number + 1, len(indices)):
            moving = indices[position]
            shared = supported[fixed] & supported[moving]
            if not np.any(shared & ((primary == number) | (primary == position))):
                continue
            ys, xs = np.nonzero(shared)
            bounds = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            corr = overlap_correlation(bands[fixed][bounds], bands[moving][bounds], shared[bounds])
            acceptance = np.clip((corr - .65) / .15, 0, 1)
            winner = primary[bounds]
            gates[moving][bounds] = np.maximum(gates[moving][bounds], acceptance * (winner == number))
            gates[fixed][bounds] = np.maximum(gates[fixed][bounds], acceptance * (winner == position))
            blended[bounds] |= (acceptance > 0) & ((winner == number) | (winner == position))
    info = {'overlap_pixels': int(overlap.sum()), 'disagreement_pixels': int((overlap & ~blended).sum())}
    total, weight = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    for index in indices:
        support = priority[index] * gates[index]
        total += images[index] * support
        weight += support
    return gates, info, finish_average(total, weight).astype(np.float32)


def montage_matrix(pose):
    pose = np.asarray(pose)
    if pose.shape == (3, 3):
        return pose[:2]
    return np.column_stack((np.eye(2), pose))


def render_montage_component(stacks, partners, placements, coverage=None, *, verify_overlap=False,
                             linear_coverage=False, tile_bounds=None):
    """Render masked tiles with optional cropped bounds in their native coordinates."""
    tile_bounds = tile_bounds or {}
    corners = []
    for index, pose in placements.items():
        height, width = stacks[index].shape
        matrix = montage_matrix(pose)
        left, top, right, bottom = tile_bounds.get(index, (0, 0, width, height))
        boundary = np.array([[left, top], [right, top], [left, bottom], [right, bottom]])
        corners.append(boundary @ matrix[:, :2].T + matrix[:, 2])
    points = np.concatenate(corners)
    origin = np.floor(points.min(axis=0))
    extent = np.ceil(points.max(axis=0))
    width, height = (extent - origin).astype(int)
    if width * height > 60_000_000 or max(width, height) >= 32767:
        raise ValueError('The inferred montage would be too large to render safely.')
    transforms = {index: montage_matrix(pose).copy() for index, pose in placements.items()}
    for transform in transforms.values():
        transform[:, 2] -= origin
    gates = {}
    if verify_overlap and len(placements) > 1:
        counts = coverage.get('confocal') if coverage is not None else None
        gates, _, _ = verify_montage_overlap(stacks, counts, transforms, (height, width),
                                              linear_coverage=linear_coverage)
    results = {}
    for name, images in [('confocal', stacks), ('fluorescence', partners)]:
        if not any(images[i] is not None for i in placements):
            continue
        total = np.zeros((height, width), dtype=np.float64)
        weight = np.zeros_like(total)
        if gates:
            fallback_total = np.zeros_like(total)
            fallback_weight = np.zeros_like(weight)
        for i, transform in transforms.items():
            image = images[i]
            if image is None:
                continue
            valid = np.isfinite(image)
            channel_counts = coverage.get(name) if coverage is not None else None
            support = channel_counts[i] if channel_counts is not None else None
            if support is not None:
                valid &= support > 0
            feather = feather_weights(valid)
            if support is not None:
                depth = np.where(valid, support, 0).astype(np.float32)
                feather *= depth if linear_coverage else np.sqrt(depth)
            signal = np.where(valid, image, 0).astype(np.float32) * feather
            signal = cv2.warpAffine(signal, transform, (width, height))
            feather = cv2.warpAffine(feather, transform, (width, height))
            if gates:
                fallback_total += signal
                fallback_weight += feather
                signal *= gates[i]
                feather *= gates[i]
            total += signal
            weight += feather
        if gates:
            uncovered = weight == 0
            total[uncovered] = fallback_total[uncovered]
            weight[uncovered] = fallback_weight[uncovered]
        results[name] = finish_average(total, weight).astype(np.float32)
    return results, origin


def publish_staged_directory(staged, destination):
    """Commit a complete export, allowing for a transient Windows scan lock."""
    for delay in (.05, .15, .35, .6, None):
        try:
            staged.rename(destination)
            return
        except PermissionError as error:
            if delay is None or getattr(error, 'winerror', None) not in (5, 32, 33):
                raise
            sleep(delay)


def write_montages(folder, source, stacks, partners, labels, components, manual_landmarks=None,
                   transform_model=None, coverage=None, approved_suggestions=None, *, remove_background=False,
                   verify_overlap=False):
    destination = folder / f'{source.stem}_cluster_montage'
    suffix = 2
    while destination.exists():
        destination = folder / f'{source.stem}_cluster_montage_{suffix}'
        suffix += 1
    with TemporaryDirectory(dir=folder) as temp:
        staged = Path(temp) / destination.name
        staged.mkdir()
        metadata = []
        for n, placements in enumerate(components, 1):
            images, origin = render_montage_component(stacks, partners, placements, coverage,
                                                    verify_overlap=verify_overlap)
            for name, image in images.items():
                stem = f'{name}_montage_{n:02d}'
                write_montage_image(staged, stem, image)
                if remove_background:
                    write_montage_image(staged, f'{stem}_background_removed', display_detail(image))
            entry = {}
            for i, pose in placements.items():
                matrix = montage_matrix(pose).copy()
                matrix[:, 2] -= origin
                entry[str(labels[i])] = matrix.tolist() if transform_model else matrix[:, 2].tolist()
            metadata.append(entry)
        (staged / 'placements.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        if transform_model:
            info = {'method': 'AOAutomontaging-style multimodal SIFT/RANSAC and robust joint fitting',
                    'transform_model': transform_model,
                    'coordinates': 'Each 2 × 3 matrix maps local X/Y pixels into its output montage.',
                    'channels': 'The same transform is applied to confocal and fluorescence.',
                    'confocal_overlap_verification': verify_overlap,
                    'overlap_blending': ('24-pixel distance feather weighted by square root of available frame coverage'
                                         if coverage is not None else 'Coverage-masked 24-pixel distance feather'),
                    'manually_approved_suggestions': approved_suggestions or []}
            (staged / 'montage_settings.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
        if manual_landmarks:
            (staged / 'landmarks.json').write_text(json.dumps(manual_landmarks, indent=2), encoding='utf-8')
        publish_staged_directory(staged, destination)
    return destination


def write_montage_image(folder, stem, image):
    tifffile.imwrite(folder / f'{stem}.tif', image)
    preview, _ = average_preview(image)
    ok, encoded = cv2.imencode('.png', preview)
    if not ok:
        raise ValueError('Could not encode montage preview.')
    (folder / f'{stem}_preview.png').write_bytes(encoded.tobytes())
