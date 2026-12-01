"""Automatic AOSLO reference candidates grouped by spatial overlap."""
from dataclasses import dataclass
import hashlib

import cv2
import numpy as np


@dataclass(frozen=True)
class ReferenceCluster:
    reference: int
    members: tuple[int, ...]
    alternatives: tuple[int, ...] = ()
    weak_members: tuple[int, ...] = ()

    @property
    def signature(self):
        return self.reference, self.members, self.weak_members


@dataclass
class _Sample:
    index: int
    image: np.ndarray
    metrics: tuple[float, ...]


def _overlap(offset, shape):
    height, width = shape
    x, y = np.abs(offset)
    return max(0., 1 - x / width) * max(0., 1 - y / height)


def _match(first, second, window, estimate=None, *, min_response=.18, min_ncc=.24, min_overlap=.5):
    shift, response = estimate if estimate is not None else cv2.phaseCorrelate(first * window, second * window)
    if not np.isfinite((*shift, response)).all() or response < min_response:
        return None
    height, width = first.shape
    if _overlap(shift, first.shape) < min_overlap:
        return None
    dx, dy = map(round, shift)
    left, right = max(0, -dx), min(width, width - dx)
    top, bottom = max(0, -dy), min(height, height - dy)
    a = first[top:bottom, left:right]
    b = second[top + dy:bottom + dy, left + dx:right + dx]
    # Verify the phase peak against the actual overlapping image content.
    if min(float(a.std()), float(b.std())) < 1e-6:
        return None
    ncc = float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0])
    if ncc < min_ncc:
        return None
    return np.asarray(shift), float(response), ncc


def _screen_frames(frames, progress, include_rejected=False):
    samples, hashes = [], set()
    rejected = {}
    for index, image in frames:
        progress(f'Checking image quality · frame {index + 1}')
        frame_hash = hashlib.blake2b(np.ascontiguousarray(image), digest_size=16).digest()
        if frame_hash in hashes:
            rejected[index] = 'Duplicate'
            if not include_rejected:
                continue
        hashes.add(frame_hash)
        height, width = image.shape
        if min(height, width) < 8:
            raise ValueError('Auto reference selection needs frames at least 8 pixels wide and tall.')
        mean, deviation = float(image.mean()), float(image.std())
        if deviation < 1e-6:
            rejected[index] = 'Flat frame'
            if not include_rejected:
                continue
        scale = min(1., 192 / max(height, width))
        small = cv2.resize(image.astype(np.float32), (max(8, round(width * scale)),
                                                       max(8, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
        sharpness = float(cv2.magnitude(cv2.Sobel(small, cv2.CV_32F, 1, 0),
                                        cv2.Sobel(small, cv2.CV_32F, 0, 1)).mean())
        samples.append(_Sample(index, small, (mean, deviation / max(mean, 1e-6), sharpness)))
    all_samples = samples
    samples = [sample for sample in samples if sample.index not in rejected]
    for metric, reason in enumerate(('Low brightness', 'Low contrast', 'Low sharpness')):
        if not samples:
            break
        values = np.array([sample.metrics[metric] for sample in samples])
        threshold = values.mean() - 3 * values.std()
        rejected.update((sample.index, reason) for sample in samples if sample.metrics[metric] < threshold)
        samples = [sample for sample in samples if sample.index not in rejected]
    if not samples:
        raise ValueError('No textured frames are available for automatic reference selection.')

    return (all_samples if include_rejected else samples), rejected


def cluster_around_references(frames, approved, progress, minimum_overlap=.75):
    """Assign every input to an approved seed and mark low-confidence assignments."""
    if not approved:
        raise ValueError('Approve at least one reference.')
    samples, rejected = _screen_frames(frames, progress, include_rejected=True)
    by_index = {sample.index: sample for sample in samples}
    if any(index not in by_index for index in approved):
        raise ValueError('An approved reference is outside the selected range.')
    groups = {index: [index] for index in approved}
    weak = {index: [] for index in approved}
    shape = samples[0].image.shape
    window = cv2.createHanningWindow(shape[::-1], cv2.CV_32F)
    seeds = {index: by_index[index].image * window for index in approved}
    for sample in samples:
        progress(f'Assigning frames to approved references · frame {sample.index + 1}')
        if sample.index in groups:
            continue
        windowed = sample.image * window
        ranks = []
        for index in approved:
            estimate = cv2.phaseCorrelate(seeds[index], windowed)
            offset, response = estimate
            if not np.isfinite((*offset, response)).all():
                offset, response = (0., 0.), 0.
            match = _match(by_index[index].image, sample.image, window, estimate)
            trusted = match is not None and _overlap(offset, shape) >= minimum_overlap
            # When image evidence is absent (e.g. a blank), use temporal proximity.
            rank = (trusted, response * _overlap(offset, shape), -abs(index - sample.index))
            ranks.append((rank, index))
        rank, winner = max(ranks)
        groups[winner].append(sample.index)
        if not rank[0] or sample.index in rejected:
            weak[winner].append(sample.index)
            rejected.setdefault(sample.index, 'Weak match to approved reference')
    return [ReferenceCluster(index, tuple(sorted(members)), weak_members=tuple(weak[index]))
            for index, members in groups.items()], rejected


def select_reference_clusters(frames, progress, minimum_members=3, minimum_overlap=0.75):
    """Propose reference candidates with verified thumbnail translations."""
    samples, rejected = _screen_frames(frames, progress)
    shape = samples[0].image.shape
    window = cv2.createHanningWindow(shape[::-1], cv2.CV_32F)
    groups = []
    quality = dict.fromkeys((sample.index for sample in samples), 0.)
    for sample in samples:
        progress(f'Finding spatial clusters · frame {sample.index + 1}')
        best = None
        for group in groups:
            seed, last = group[0], group[-1]
            # Try the stable origin when the recent match cannot support a link.
            for source, origin in (last, seed) if last is not seed else (seed,):
                match = _match(source.image, sample.image, window)
                if match is None:
                    continue
                offset, score, _ = match
                position = origin + offset
                if _overlap(position, shape) < minimum_overlap:
                    continue
                if best is None or score > best[0]:
                    best = (score, group, position, source.index)
                break
        if best is None:
            groups.append([(sample, np.zeros(2))])
        else:
            score, group, position, source_index = best
            quality[source_index] = max(quality[source_index], score)
            quality[sample.index] = score
            group.append((sample, position))

    clusters = []
    for group in groups:
        positions = np.stack([position for _, position in group])
        center = np.median(positions, axis=0)
        # The seed always meets the spatial requirement. Other candidates must
        # preserve it for the entire cluster before quality breaks the tie.
        eligible = [(member, quality[member.index], position) for member, position in group
                    if all(_overlap(position - other, shape) >= minimum_overlap for other in positions)]
        ranked = sorted(eligible, key=lambda item: (item[1], item[0].metrics[2],
                                                    -np.linalg.norm(item[2] - center)), reverse=True)
        reference, score, _ = ranked[0]
        cluster = ReferenceCluster(reference.index, tuple(member.index for member, _ in group),
                                   tuple(member.index for member, _, _ in ranked[1:]))
        clusters.append((cluster, score, reference.metrics[2]))
    clusters.sort(key=lambda item: (len(item[0].members), item[1], item[2]), reverse=True)
    kept = [cluster for cluster, _, _ in clusters if len(cluster.members) >= minimum_members]
    if not kept:
        kept = [max(clusters, key=lambda item: (item[1], item[2]))[0]]
    retained = {frame for cluster in kept for frame in cluster.members}
    rejected.update((sample.index, 'Small spatial cluster') for sample in samples if sample.index not in retained)
    return kept, rejected


def choose_quality_seed(samples, clusters, progress):
    """Verify shortlisted confocal seeds against repeated detail across the recording."""
    height, width = next(iter(samples.values())).shape
    scale = min(1., 144 / max(height, width))
    size = (max(8, round(width * scale)), max(8, round(height * scale)))
    window = cv2.createHanningWindow(size, cv2.CV_32F)
    detail = {}
    for index, image in samples.items():
        thumbnail = cv2.resize(image.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        high = thumbnail - cv2.GaussianBlur(thumbnail, (0, 0), 3.)
        detail[index] = high - high.mean(axis=0, keepdims=True) - high.mean(axis=1, keepdims=True) + high.mean()
    tapered = {index: image * window for index, image in detail.items()}
    shortlist = dict.fromkeys(index for cluster in clusters[:8]
                              for index in (cluster.reference, *cluster.alternatives[:1]))
    best = clusters[0].reference
    best_score = 0.
    for index in shortlist:
        progress(f'Verifying confocal reference {index + 1} against repeat structure')
        verified, strength = 0, 0.
        for moving, image in detail.items():
            if moving == index:
                continue
            estimate = cv2.phaseCorrelate(tapered[index], tapered[moving])
            match = _match(detail[index], image, window, estimate, min_response=.10, min_ncc=.12, min_overlap=.35)
            if match is not None:
                shift, _, ncc = match
                verified += 1
                strength += ncc * _overlap(shift, image.shape)
        if verified >= 2 and strength > best_score:
            best, best_score = index, strength
    return best
