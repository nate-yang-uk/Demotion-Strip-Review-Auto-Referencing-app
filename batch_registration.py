"""Coverage-verified coarse registration for large AOSLO batches."""
from dataclasses import dataclass

import cv2
import numpy as np
from pystackreg import StackReg


def correlation(reference, aligned, valid):
    a, b = reference[valid], aligned[valid]
    if len(a) < 64:
        return -1.
    a, b = a - a.mean(), b - b.mean()
    energy = float(np.sqrt(np.sum(a*a) * np.sum(b*b)))
    return float(np.sum(a*b) / energy) if energy > 1e-10 else -1.


class BatchTranslation:
    """Use the best verified translation among phase, recent motion and StackReg."""

    def __init__(self, reference, backend='cpu'):
        self.reference = reference
        self.shape = reference.shape
        self.thumb_shape = tuple(max(16, length // 2) for length in self.shape)
        self.thumbnail = self._thumbnail(reference)
        self.window = cv2.createHanningWindow(self.thumb_shape[::-1], cv2.CV_32F)
        self.phase_reference = self.thumbnail * self.window
        self.registrar = StackReg(StackReg.TRANSLATION)
        self.previous = np.zeros(2)
        self.scale = np.asarray(self.shape[::-1]) / np.asarray(self.thumb_shape[::-1])
        self.mask = np.ones(self.shape, dtype=np.float32)
        self.backend = backend
        self.cuda_search = None

    def _thumbnail(self, image):
        small = cv2.resize(image.astype(np.float32), self.thumb_shape[::-1], interpolation=cv2.INTER_AREA)
        return small - cv2.GaussianBlur(small, (0, 0), 4)

    def _score(self, moving, offset):
        dx, dy = np.rint(offset / self.scale).astype(int)
        h, w = self.thumb_shape
        y0, y1 = max(0,-dy), min(h,h-dy)
        x0, x1 = max(0,-dx), min(w,w-dx)
        if max(0,y1-y0)*max(0,x1-x0) < .28*h*w:
            return -1.
        a = self.thumbnail[y0:y1,x0:x1]
        b = moving[y0+dy:y1+dy,x0+dx:x1+dx]
        return correlation(a, b, np.ones(a.shape, dtype=bool)) * np.sqrt(a.size / (h*w))

    def __call__(self, image):
        moving = self._thumbnail(image)
        shift, _ = cv2.phaseCorrelate(self.phase_reference, moving * self.window)
        phase = np.asarray(shift) * self.scale
        candidates = [np.zeros(2), self.previous]
        if np.isfinite(phase).all():
            candidates.append(phase)
        score, best = max(((self._score(moving, candidate), candidate) for candidate in candidates), key=lambda item:item[0])
        try:
            # Recover frames whose texture or overlap defeated the coarse match.
            if score < .30:
                if self.backend == 'cpu':
                    fallback = self.registrar.register(self.reference, image)[:2, 2]
                else:
                    if self.cuda_search is None:
                        from gpu_registration import CudaTranslationSearch

                        self.cuda_search = CudaTranslationSearch(self.thumbnail)
                    shift = self.cuda_search(moving)
                    fallback = np.asarray(shift) * self.scale if shift is not None else None
                if fallback is not None and np.isfinite(fallback).all() and self._score(moving, fallback) > score:
                    best = fallback
        except ValueError:
            pass
        matrix = np.eye(3)
        matrix[:2, 2] = best
        if self._score(moving, best) >= .17:
            self.previous = best
        return self.align(image, matrix)

    def align(self, image, matrix):
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        aligned = cv2.warpAffine(image.astype(np.float32), matrix[:2], self.shape[::-1], flags=flags)
        coverage = cv2.warpAffine(self.mask, matrix[:2], self.shape[::-1], flags=flags)
        return matrix, aligned, coverage



@dataclass(frozen=True)
class InterleaveCorrection:
    source_offset: int
    holdout_before: float
    holdout_after: float

    def __call__(self, image):
        width = image.shape[1]
        left, right = max(0, -self.source_offset), min(width, width - self.source_offset)
        corrected = image[:, left:right].copy()
        corrected[1::2] = image[1::2, left+self.source_offset:right+self.source_offset]
        return corrected


def fit_interleave_correction(samples):
    """Verify the odd-row x-offset on independent frames before cropping both channels."""
    curves = []
    for image in samples:
        margin = min(100, image.shape[1] // 4)
        if margin < 4 or image.shape[0] < 12:
            return None
        texture = image.astype(np.float32)
        texture -= cv2.GaussianBlur(texture, (0, 0), 3)
        complete_pairs = (len(texture) - 1) // 2
        target = (texture[:2*complete_pairs:2] + texture[2:2*complete_pairs+1:2]) / 2
        moving = texture[1:2*complete_pairs:2]
        curves.append(cv2.matchTemplate(moving, target[:, margin:-margin], cv2.TM_CCOEFF_NORMED)[0])
    if len(curves) < 4:
        return None
    training, held_out = np.asarray(curves[::2]), np.asarray(curves[1::2])
    optimum = int(np.argmax(np.median(training, axis=0)))
    at_zero = float(np.median(held_out[:, margin]))
    at_peak = float(np.median(held_out[:, optimum]))
    if optimum in (0, margin, 2*margin) or at_peak < .10 or at_peak - at_zero < .10:
        return None
    return InterleaveCorrection(optimum - margin, at_zero, at_peak)
