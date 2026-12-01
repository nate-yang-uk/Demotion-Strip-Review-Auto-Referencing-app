"""Landmark and multimodal SIFT registration for adaptive-optics montage tiles.

Methods adapted from Chen et al., BOE 7(12), 4899–4918 (2016).
Tile poses map local pixel coordinates to the montage canvas.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from batch_registration import correlation
from quality_registration import detail_band
from review_enhancements import _montage_features, _phase_montage_link

MODELS = ('Rigid', 'Translation', 'Similarity')


@dataclass
class TileLink:
    fixed: int
    moving: int
    transform: np.ndarray
    fixed_points: np.ndarray
    moving_points: np.ndarray
    confidence: float


def transform_points(transform, points):
    points = np.asarray(points)
    return points @ transform[:2, :2].T + transform[:2, 2]


def fit_transform(fixed, moving, model):
    fixed, moving = np.asarray(fixed, dtype=float), np.asarray(moving, dtype=float)
    transform = np.eye(3)
    if model == 'Translation' or len(fixed) == 1:
        transform[:2, 2] = np.median(fixed - moving, axis=0)
        return transform
    source = moving - moving.mean(axis=0)
    target = fixed - fixed.mean(axis=0)
    variance = np.sum(source ** 2)
    if variance < 1e-6:
        raise ValueError('Use landmarks on distinct features to fit rotation or scale.')
    u, singular, vt = np.linalg.svd(target.T @ source)
    sign = 1 if np.linalg.det(u @ vt) > 0 else -1
    rotation = u @ np.diag([1, sign]) @ vt
    if model == 'Similarity':
        scale = (singular[0] + sign * singular[1]) / variance
        if scale < 1e-6:
            raise ValueError('The landmark pairs imply a degenerate scale.')
        rotation *= scale
    transform[:2, :2] = rotation
    transform[:2, 2] = fixed.mean(axis=0) - rotation @ moving.mean(axis=0)
    return transform


def link_from_transform(fixed, moving, transform, shape, confidence):
    h, w = shape
    moving_points = np.array([[.25*w, .25*h], [.75*w, .25*h], [.25*w, .75*h], [.75*w, .75*h]])
    return TileLink(fixed, moving, transform, transform_points(transform, moving_points),
                    moving_points, confidence)


def manual_link(fixed, moving, pairs, model, shape):
    points = np.asarray(pairs)
    transform = fit_transform(points[:, :2], points[:, 2:], model)
    return link_from_transform(fixed, moving, transform, shape, 300.)


def _feature_pairs(fixed, moving, matcher):
    fixed_keys, fixed_desc = fixed
    moving_keys, moving_desc = moving
    if fixed_desc is None or moving_desc is None or len(fixed_desc) < 2:
        return np.empty((0, 4))
    pairs = matcher.knnMatch(moving_desc, fixed_desc, k=2)
    return np.array([(*fixed_keys[a.trainIdx].pt, *moving_keys[a.queryIdx].pt)
                     for pair in pairs if len(pair) == 2 for a, b in [pair]
                     if a.distance < .75 * b.distance], dtype=float).reshape(-1, 4)


def _ransac_pose(pairs, model, proposal):
    if len(pairs) < 6:
        return None
    fixed, moving = pairs[:, :2], pairs[:, 2:]
    if model == 'Translation':
        delta = fixed - moving
        consensus = np.linalg.norm(delta[:, None] - delta, axis=2) <= 3.
        inliers = consensus[consensus.sum(axis=1).argmax()]
    elif proposal is not None:
        inliers = proposal
    else:
        return None
    if inliers.sum() < 6:
        return None
    try:
        transform = fit_transform(fixed[inliers], moving[inliers], model)
        inliers = np.linalg.norm(transform_points(transform, moving) - fixed, axis=1) <= 3.
        if inliers.sum() < max(6, .23 * len(pairs)):
            return None
        transform = fit_transform(fixed[inliers], moving[inliers], model)
    except (ValueError, np.linalg.LinAlgError):
        return None
    scale = np.linalg.norm(transform[:2, 0])
    angle = abs(np.degrees(np.arctan2(transform[1, 0], transform[0, 0])))
    spread = np.ptp(moving[inliers], axis=0)
    if angle > 25 or not .80 <= scale <= 1.25 or np.linalg.norm(spread) < 24:
        return None
    return transform, fixed[inliers], moving[inliers]


def find_ao_links(confocal, fluorescence, progress=lambda text: None):
    """Pool within-modality correspondences and share their fitted transform."""
    sift = cv2.SIFT_create(nfeatures=2200)
    matcher = cv2.BFMatcher()
    empty = ((), None)
    features = [[_montage_features(image, sift) if image is not None else empty for image in channel]
                for channel in (confocal, fluorescence)]
    links = {model: [] for model in MODELS}
    for moving in range(len(confocal)):
        progress(f'Matching AO tile {moving + 1} of {len(confocal)}')
        for fixed in range(moving):
            pairs = np.concatenate([_feature_pairs(channel[fixed], channel[moving], matcher) for channel in features])
            proposal = None
            if len(pairs) >= 6:
                moving_points = np.ascontiguousarray(pairs[:, 2:], dtype=np.float32)
                fixed_points = np.ascontiguousarray(pairs[:, :2], dtype=np.float32)
                _, mask = cv2.estimateAffinePartial2D(moving_points, fixed_points, method=cv2.RANSAC,
                                                      ransacReprojThreshold=3., maxIters=2000,
                                                      confidence=.995, refineIters=10)
                if mask is not None:
                    proposal = mask.ravel().astype(bool)
            shift = None
            tried_phase = False
            for model in MODELS:
                fitted = _ransac_pose(pairs, model, proposal)
                if fitted is not None:
                    transform, points_a, points_b = fitted
                    confidence = float(min(60, len(points_a)))
                    # Subsample only the optimization constraints, not the detection consensus.
                    indices = np.linspace(0, len(points_a) - 1, min(48, len(points_a)), dtype=int)
                    links[model].append(TileLink(fixed, moving, transform,
                                                 points_a[indices], points_b[indices], confidence))
                else:
                    if not tried_phase:
                        shift = _phase_montage_link(confocal[fixed], confocal[moving])
                        tried_phase = True
                    if shift is not None:
                        transform = np.eye(3)
                        transform[:2, 2] = shift
                        links[model].append(link_from_transform(fixed, moving, transform,
                                                                confocal[moving].shape, 4.))
    return links


def _overlap_patches(fixed, moving, transform):
    height, width = fixed.shape
    mask = np.isfinite(moving)
    warped = cv2.warpAffine(np.where(mask, moving, 0).astype(np.float32), transform[:2], (width, height))
    covered = cv2.warpAffine(mask.astype(np.float32), transform[:2], (width, height)) > .999
    common = np.isfinite(fixed) & covered
    if common.mean() < .12 or min(height, width) < 40:
        return []
    a = detail_band(np.where(common, fixed, np.median(fixed[common])), 1.2, 4)
    b = detail_band(np.where(common, warped, np.median(warped[common])), 1.2, 4)
    valid = cv2.erode(common.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool)
    side = min(36, height // 4, width // 4)
    scores = []
    for y in range(0, height - side + 1, side):
        for x in range(0, width - side + 1, side):
            region = np.s_[y:y+side, x:x+side]
            if valid[region].mean() >= .6:
                scores.append((y, x, correlation(a[region], b[region], valid[region])))
    return scores


def partition_montage_links(confocal, fluorescence, links):
    """Keep locally corroborated joins and retain other suggestions for review."""
    accepted = {model: [] for model in links}
    pending = {model: [] for model in links}
    for model, candidates in links.items():
        for link in candidates:
            a, b = link.fixed, link.moving
            scores = _overlap_patches(confocal[a], confocal[b], link.transform)
            strong = [(y, x) for y, x, score in scores if score >= .42]
            verified = (len(strong) >= 3 and len({y for y, _ in strong}) >= 2 and
                        len({x for _, x in strong}) >= 2 and np.median([value for _, _, value in scores]) >= .25)
            if verified and fluorescence[a] is not None and fluorescence[b] is not None:
                partner = [score for _, _, score in _overlap_patches(fluorescence[a], fluorescence[b], link.transform)]
                verified = sum(score >= .20 for score in partner) >= 2 and np.median(partner) >= .15
            (accepted if verified else pending)[model].append(link)
    return accepted, pending


def fit_montage(count, automatic, manual, model):
    """Initialize from high-confidence links, then jointly fit the overlap graph."""
    overridden = {frozenset((link.fixed, link.moving)) for link in manual}
    links = [*manual, *sorted((link for link in automatic
                              if frozenset((link.fixed, link.moving)) not in overridden),
                             key=lambda link: link.confidence, reverse=True)]
    pending = set(range(count))
    components = []
    while pending:
        anchor = min(pending)
        placed = {anchor: np.eye(3)}
        while True:
            for link in links:
                a, b = link.fixed, link.moving
                if (a in placed) == (b in placed):
                    continue
                if a in placed:
                    placed[b] = placed[a] @ link.transform
                else:
                    placed[a] = placed[b] @ np.linalg.inv(link.transform)
                break
            else:
                break
        pending.difference_update(placed)
        component_links = [link for link in links if link.fixed in placed and link.moving in placed]
        components.append(_refine(placed, anchor, component_links, model))
    return sorted(components, key=len, reverse=True)


def _refine(initial, anchor, links, model):
    if len(initial) < 3 or len(links) < len(initial):
        return initial
    tiles = [i for i in initial if i != anchor]
    columns = {i: n for n, i in enumerate(tiles)}
    width = {'Translation': 2, 'Rigid': 3, 'Similarity': 4}[model]
    poses = {i: transform.copy() for i, transform in initial.items()}
    for _ in range(12):
        jacobians, values = [], []
        for link in links:
            a, b = link.fixed, link.moving
            points_a = transform_points(poses[a], link.fixed_points)
            points_b = transform_points(poses[b], link.moving_points)
            residual = points_b - points_a
            magnitude = np.linalg.norm(residual, axis=1)
            robust = np.ones_like(magnitude) if link.confidence >= 300 else np.minimum(1., 3. / np.maximum(magnitude, 1e-6))
            weights = np.sqrt(robust * link.confidence / len(points_a))
            jac = np.zeros((len(points_a), 2, width * len(tiles)))
            for tile, points, sign in [(a, points_a, -1), (b, points_b, 1)]:
                if tile == anchor:
                    continue
                start = columns[tile] * width
                jac[:, :, start:start+2] = np.eye(2) * sign
                local = points - poses[tile][:2, 2]
                if width >= 3:
                    jac[:, :, start+2] = np.column_stack((-local[:, 1], local[:, 0])) * sign
                if width == 4:
                    jac[:, :, start+3] = local * sign
            jacobians.append((jac * weights[:, None, None]).reshape(-1, width * len(tiles)))
            values.append((-residual * weights[:, None]).ravel())
        delta = np.linalg.lstsq(np.concatenate(jacobians), np.concatenate(values), rcond=None)[0].reshape(-1, width)
        for tile, update in zip(tiles, delta):
            poses[tile][:2, 2] += update[:2]
            if width >= 3:
                theta = np.clip(update[2], -.12, .12)
                cosine, sine = np.cos(theta), np.sin(theta)
                step = np.array([[cosine, -sine], [sine, cosine]])
                if width == 4:
                    step *= np.exp(np.clip(update[3], -.12, .12))
                poses[tile][:2, :2] = step @ poses[tile][:2, :2]
        if np.max(np.abs(delta)) < 1e-3:
            break
    return poses
