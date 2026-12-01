"""CUDA image registration; matrices map output (reference) xy to input xy.

Independent of TurboReg: FFT translation initialization followed by multiscale,
brightness-normalized Gauss–Newton refinement for translation or rigid motion.
Image sampling, gradients, and normal-equation reductions run on CUDA; the tiny
2x2/3x3 parameter system is solved on the host. Warping uses bilinear interpolation.
"""
import cv2
import numpy as np


def gpu_available():
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def cuda_integral(cp, image):
    return cp.pad(image, ((1, 0), (1, 0))).cumsum(axis=0, dtype=cp.float64).cumsum(axis=1)


def integral_region(integral, top, bottom, left, right):
    return integral[bottom, right] - integral[top, right] - integral[bottom, left] + integral[top, left]


class CudaTranslationSearch:
    """Search shifts by the overlap-weighted NCC used in BatchTranslation."""
    def __init__(self, reference):
        import cupy as cp

        self.cp = cp
        height, width = reference.shape
        self.shape = (height, width)
        self.fft_shape = (cv2.getOptimalDFTSize(2 * height - 1), cv2.getOptimalDFTSize(2 * width - 1))
        fixed = cp.asarray(reference - reference.mean(dtype=np.float64), dtype=cp.float32)
        self.reference_fft = cp.fft.rfft2(fixed, s=self.fft_shape).conj()

        dy = cp.arange(1 - height, height)[:, None]
        dx = cp.arange(1 - width, width)[None, :]
        top, bottom = cp.maximum(0, -dy), cp.minimum(height, height - dy)
        left, right = cp.maximum(0, -dx), cp.minimum(width, width - dx)
        self.moving_bounds = top + dy, bottom + dy, left + dx, right + dx
        self.cross_indices = dy % self.fft_shape[0], dx % self.fft_shape[1]
        area = (bottom - top) * (right - left)
        self.area = area
        self.overlap_weight = cp.sqrt(area / reference.size)
        self.usable = area >= .28 * reference.size
        self.fixed_sum = integral_region(cuda_integral(cp, fixed), top, bottom, left, right)
        fixed_squares = integral_region(cuda_integral(cp, fixed * fixed), top, bottom, left, right)
        self.fixed_energy = cp.maximum(fixed_squares - self.fixed_sum**2 / area, 0.)

    def __call__(self, moving):
        cp = self.cp
        image = cp.asarray(moving - moving.mean(dtype=np.float64), dtype=cp.float32)
        sums = integral_region(cuda_integral(cp, image), *self.moving_bounds)
        squares = integral_region(cuda_integral(cp, image * image), *self.moving_bounds)
        energy = cp.maximum(squares - sums**2 / self.area, 0.)
        cross = cp.fft.irfft2(cp.fft.rfft2(image, s=self.fft_shape) * self.reference_fft, s=self.fft_shape)
        covariance = cross[self.cross_indices] - self.fixed_sum * sums / self.area
        denominator = cp.sqrt(energy * self.fixed_energy)
        scores = cp.where(self.usable & (denominator > 1e-10),
                          self.overlap_weight * covariance / cp.maximum(denominator, 1e-10), -cp.inf)
        peak = cp.argmax(scores)
        row, column = peak // scores.shape[1], peak % scores.shape[1]
        offsets = cp.arange(-1, 2)
        local = scores[(row + offsets[:, None]).clip(0, scores.shape[0] - 1),
                       (column + offsets[None, :]).clip(0, scores.shape[1] - 1)]
        result = cp.asnumpy(cp.concatenate((peak.reshape(1), local.ravel())))
        neighborhood = result[1:].reshape(3, 3)
        if not np.isfinite(neighborhood[1, 1]):
            return None
        dy, dx = divmod(int(result[0]), scores.shape[1])
        from strip_registration import subpixel_peak

        sub_y, sub_x = subpixel_peak(neighborhood, 1, 1)
        return dx + sub_x - (self.shape[1] - 1), dy + sub_y - (self.shape[0] - 1)


class CudaStripMatcher:
    """Batch all same-height strip correlations through cuFFT."""
    def __init__(self, reference):
        import cupy as cp

        self.cp = cp
        self.center = np.float32(reference.mean(dtype=np.float64))
        self.fixed = cp.asarray(reference - self.center, dtype=cp.float32)
        self.fixed_sum = cuda_integral(cp, self.fixed)
        self.fixed_squares = cuda_integral(cp, self.fixed * self.fixed)

    def scores(self, aligned, valid, regions):
        cp = self.cp
        image = cp.asarray(aligned - self.center, dtype=cp.float32)
        summed = cuda_integral(cp, image)
        squared = cuda_integral(cp, image * image)
        coverage = cuda_integral(cp, cp.asarray(valid))
        bounds = np.asarray(regions)
        strip_height = int(bounds[0, 1] - bounds[0, 0])
        fft_height = cv2.getOptimalDFTSize(int(np.max(bounds[:, 5] - bounds[:, 4])))
        fft_width = cv2.getOptimalDFTSize(int(np.max(bounds[:, 7] - bounds[:, 6])))
        # Limit temporary memory when using very small strip steps or large frames.
        batch_size = max(1, min(32, 2_000_000 // (fft_height * fft_width)))
        for first in range(0, len(bounds), batch_size):
            batch = bounds[first:first + batch_size]
            yield from self._batch(image, summed, squared, coverage, batch, strip_height, (fft_height, fft_width))

    def _batch(self, image, summed, squared, coverage, bounds, strip_height, fft_shape):
        cp = self.cp
        height, width = self.fixed.shape
        top, bottom, left, right, st, sb, sl, sr = cp.asarray(bounds.T[:, :, None, None])
        th, tw = bottom - top, right - left
        y = cp.arange(fft_shape[0])[None, :, None]
        x = cp.arange(fft_shape[1])[None, None, :]
        search = cp.where((st + y < sb) & (sl + x < sr),
                          image[cp.minimum(st + y, height - 1), cp.minimum(sl + x, width - 1)], 0.)
        template = cp.where((y < th) & (x < tw),
                            self.fixed[cp.maximum(bottom - 1 - y, 0), cp.maximum(right - 1 - x, 0)], 0.)
        # With a flipped template, circular wrap cannot reach the valid
        # convolution crop starting at (template height - 1, template width - 1).
        cross = cp.fft.irfft2(cp.fft.rfft2(search) * cp.fft.rfft2(template), s=fft_shape)

        rows = bounds[:, 5] - bounds[:, 4] - strip_height + 1
        cols = bounds[:, 7] - bounds[:, 6] - (bounds[:, 3] - bounds[:, 2]) + 1
        dy = y[:, :int(rows.max())]
        dx = x[:, :, :int(cols.max())]
        yt, xl = cp.minimum(st + dy, height), cp.minimum(sl + dx, width)
        yb, xr = cp.minimum(yt + th, height), cp.minimum(xl + tw, width)
        area = th * tw
        a_sum = integral_region(self.fixed_sum, top, bottom, left, right)
        a2 = integral_region(self.fixed_squares, top, bottom, left, right)
        b_sum = integral_region(summed, yt, yb, xl, xr)
        b2 = integral_region(squared, yt, yb, xl, xr)
        product = cross[cp.arange(len(bounds))[:, None, None], th - 1 + dy,
                        cp.minimum(tw - 1 + dx, fft_shape[1] - 1)]
        covariance = product - a_sum * b_sum / area
        a_energy = cp.maximum(a2 - a_sum**2 / area, 0.)
        b_energy = cp.maximum(b2 - b_sum**2 / area, 0.)
        denominator = cp.sqrt(a_energy * b_energy)
        ncc = cp.where(denominator > 1e-8, covariance / cp.maximum(denominator, 1e-8), 0.)
        enough = integral_region(coverage, yt, yb, xl, xr) >= .98 * area
        ncc = cp.asnumpy(cp.where(enough, cp.clip(ncc, -1., 1.), -cp.inf))
        for scores, nrows, ncols in zip(ncc, rows, cols):
            yield scores[:nrows, :ncols]


class CudaRegistration:
    def __init__(self, reference, mode='rigid', cancelled=None):
        import cupy as cp
        from cupyx.scipy import ndimage
        self.cp, self.nd = cp, ndimage
        self.mode = mode
        self.cancelled = cancelled
        self.shape = reference.shape
        image = cp.asarray(reference, dtype=cp.float32)
        pyramid = [image]
        while min(pyramid[-1].shape) >= 128:
            pyramid.append(ndimage.gaussian_filter(pyramid[-1], 1)[::2, ::2])
        self.references = list(reversed(pyramid))
        self.coordinates = [cp.indices(r.shape, dtype=cp.float32) for r in self.references]

    def register(self, moving):
        cp, nd = self.cp, self.nd
        image = cp.asarray(moving, dtype=cp.float32)
        pyramid = [image]
        while len(pyramid) < len(self.references):
            pyramid.append(nd.gaussian_filter(pyramid[-1], 1)[::2, ::2])
        parameters = np.zeros(3, dtype=float)  # tx, ty, theta around image center
        for level, (ref, mov, coords) in enumerate(zip(self.references, reversed(pyramid), self.coordinates)):
            self.check_cancelled()
            if level:
                parameters[:2] *= 2
            else:
                window = cp.hanning(ref.shape[0])[:, None] * cp.hanning(ref.shape[1])[None, :]
                cross = cp.fft.fft2((mov - mov.mean()) * window) * cp.conj(cp.fft.fft2((ref - ref.mean()) * window))
                cross /= cp.maximum(cp.abs(cross), 1e-8)
                corr = cp.fft.ifft2(cross).real
                peak = int(cp.argmax(corr).get())
                dy, dx = np.unravel_index(peak, ref.shape)
                if dy > ref.shape[0] // 2:
                    dy -= ref.shape[0]
                if dx > ref.shape[1] // 2:
                    dx -= ref.shape[1]
                parameters[:2] = [dx, dy]
            gy, gx = cp.gradient(mov)
            y, x = coords
            cx, cy = (ref.shape[1] - 1) / 2, (ref.shape[0] - 1) / 2
            X, Y = x - cx, y - cy
            radius = max(ref.shape) / 2
            for _ in range(35):
                self.check_cancelled()
                tx, ty, theta = parameters
                c, s = np.cos(theta), np.sin(theta)
                sx = c * X - s * Y + cx + tx
                sy = s * X + c * Y + cy + ty
                valid = (sx >= 2) & (sx < mov.shape[1] - 3) & (sy >= 2) & (sy < mov.shape[0] - 3)
                sample = cp.stack([sy, sx])
                warped = nd.map_coordinates(mov, sample, order=1, mode='constant', prefilter=False)
                wx = nd.map_coordinates(gx, sample, order=1, mode='constant', prefilter=False)
                wy = nd.map_coordinates(gy, sample, order=1, mode='constant', prefilter=False)
                weight = valid.astype(cp.float32)
                n = weight.sum()
                if float(n.get()) < 0.25 * ref.size:
                    raise ValueError('GPU registration has insufficient image overlap.')
                rm = (ref * weight).sum() / n
                wm = (warped * weight).sum() / n
                rs = cp.sqrt(((ref - rm) ** 2 * weight).sum() / n + 1e-8)
                ws = cp.sqrt(((warped - wm) ** 2 * weight).sum() / n + 1e-8)
                residual = ((warped - wm) / ws - (ref - rm) / rs) * weight
                jac = [wx / ws * weight, wy / ws * weight]
                if self.mode == 'rigid':
                    jac.append((wx * (-s * X - c * Y) + wy * (c * X - s * Y)) / (ws * radius) * weight)
                # Reductions over all pixels are on GPU; transfer only a few scalars.
                H = cp.stack([cp.stack([(a * b).sum() for b in jac]) for a in jac])
                rhs = cp.stack([(a * residual).sum() for a in jac])
                host_H, host_rhs = cp.asnumpy(H), cp.asnumpy(rhs)
                delta = -np.linalg.lstsq(host_H + np.eye(len(jac)) * 1e-5, host_rhs, rcond=None)[0]
                if not np.isfinite(delta).all():
                    raise ValueError('GPU registration did not converge.')
                parameters[:2] += np.clip(delta[:2], -3, 3)
                if self.mode == 'rigid':
                    parameters[2] += np.clip(delta[2] / radius, -0.025, 0.025)
                if np.linalg.norm(delta) < 0.015:
                    break
        tx, ty, theta = parameters
        c, s = np.cos(theta), np.sin(theta)
        cx, cy = (self.shape[1] - 1) / 2, (self.shape[0] - 1) / 2
        return np.array([[c, -s, cx - c * cx + s * cy + tx],
                         [s, c, cy - s * cx - c * cy + ty], [0, 0, 1]])

    def check_cancelled(self):
        if self.cancelled and self.cancelled():
            from average_avi import ProcessingCancelled
            raise ProcessingCancelled('GPU registration cancelled. No outputs saved.')

    def transform(self, image, matrix):
        # ndimage uses yx coordinates; saved matrices use xy, as does StackReg.
        cp = self.cp
        xy_to_yx = np.array([1, 0, 2])
        yx = matrix[np.ix_(xy_to_yx, xy_to_yx)]
        result = self.nd.affine_transform(cp.asarray(image, dtype=cp.float32),
                   cp.asarray(yx[:2, :2]), offset=cp.asarray(yx[:2, 2]),
                   output_shape=self.shape, order=1, mode='constant', cval=0, prefilter=False)
        return cp.asnumpy(result)
