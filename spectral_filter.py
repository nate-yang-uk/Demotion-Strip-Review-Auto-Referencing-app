"""Radial power and tapered frequency filters for grayscale image previews."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.signal import find_peaks


MAX_RADIAL_FREQUENCY = float(np.hypot(.5, .5))


@dataclass(frozen=True)
class SpectralBand:
    mode: str
    low: float
    high: float

    def __post_init__(self):
        if self.mode not in ('Keep', 'Remove'):
            raise ValueError('Band mode must be Keep or Remove.')
        if not 0. <= self.low < self.high <= MAX_RADIAL_FREQUENCY:
            raise ValueError('Band bounds must be in increasing order within the plotted frequency range.')


class RadialSpectrum:
    def __init__(self, image):
        self.image = image
        self.valid = np.isfinite(image)
        self.short_side = min(image.shape)
        self.coefficients = None
        if not self.valid.any():
            return
        self.padding = min(24, self.short_side // 2)
        padded = np.pad(self._fill_gaps(image), self.padding, mode='reflect')
        self.padded_shape = padded.shape
        self.level = padded.mean()
        self.coefficients = np.fft.rfft2(padded - self.level)
        fy = np.fft.fftfreq(padded.shape[0])[:, None]
        fx = np.fft.rfftfreq(padded.shape[1])[None, :]
        self.radius = np.hypot(fx, fy)

    def _fill_gaps(self, image):
        if self.valid.all():
            return image
        weight = cv2.GaussianBlur(self.valid.astype(np.float64), (0, 0), 3.)
        nearby = cv2.GaussianBlur(np.where(self.valid, image, 0.), (0, 0), 3.)
        fallback = np.full(image.shape, np.median(image[self.valid]), dtype=np.float64)
        fill = np.divide(nearby, weight, out=fallback, where=weight > .01)
        return np.where(self.valid, image, fill)

    def power_profile(self):
        """Return average power in radial bins, expressed in dB relative to the peak."""
        bins = max(1, int(np.ceil(self.short_side * MAX_RADIAL_FREQUENCY)))
        edges = np.linspace(0., MAX_RADIAL_FREQUENCY, bins + 1)
        frequency = (edges[:-1] + edges[1:]) / 2.
        power = np.full(bins, np.nan)
        if self.coefficients is None:
            return frequency, power
        non_dc = self.radius > 0.
        ring = np.minimum(bins - 1, np.searchsorted(edges, self.radius[non_dc], side='right') - 1)
        samples = np.bincount(ring, minlength=bins)
        totals = np.bincount(ring, weights=np.abs(self.coefficients[non_dc])**2, minlength=bins)
        np.divide(totals, samples, out=power, where=samples > 0)
        peak = np.max(power[samples > 0], initial=0.)
        if peak <= 1e-12:
            power.fill(np.nan)
        else:
            power = 10. * np.log10(np.maximum(power / peak, 1e-10))
        return frequency, power

    def filter(self, bands):
        if not bands or self.coefficients is None:
            return self.image.copy()
        keep = remove = None
        for band in bands:
            distance = np.maximum(band.low - self.radius, self.radius - band.high)
            phase = np.clip(distance * self.short_side, 0., 1.)
            selection = .5 + .5 * np.cos(np.pi * phase)
            if band.mode == 'Keep':
                keep = selection if keep is None else np.maximum(keep, selection, out=keep)
            else:
                remove = selection if remove is None else np.maximum(remove, selection, out=remove)
        gain = np.ones_like(self.radius) if keep is None else keep
        if remove is not None:
            gain *= 1. - remove
        filtered = np.fft.irfft2(self.coefficients * gain, s=self.padded_shape, axes=(0, 1))
        height, width = self.image.shape
        pad = self.padding
        region = filtered[pad:pad + height, pad:pad + width]
        return np.where(self.valid, region + self.level, np.nan)


@dataclass(frozen=True)
class WelchRingSpectrum:
    power_map: np.ndarray
    frequency: np.ndarray
    power: np.ndarray
    angular_power: np.ndarray
    angles: np.ndarray
    tiles: int

    @property
    def relative_power(self):
        return 10. * np.log10(np.maximum(self.power / self.power.max(), 1e-12))

    @property
    def slope(self):
        return np.gradient(self.power / self.power.max(), self.frequency)

    def peak_in_band(self, low, high):
        """Find a prominent off-axis peak supported in distinct directions."""
        power = np.convolve(np.pad(self.relative_power, 1, mode='edge'), [.25, .5, .25], mode='valid')
        peaks, properties = find_peaks(power, prominence=3.)
        for index in peaks[np.argsort(properties['prominences'])[::-1]]:
            frequency = self.frequency[index]
            if not low <= frequency <= high or not 2 <= index < len(power) - 2:
                continue
            radial_peak = self.angular_power[:, index]
            shoulder = np.maximum(self.angular_power[:, index - 2], self.angular_power[:, index + 2])
            strong = (radial_peak >= .15 * radial_peak.max()) & (radial_peak > 1.5 * shoulder)
            directions = self.angles[strong]
            separation = np.abs(directions[:, None] - directions)
            if (np.minimum(separation, 180. - separation) >= 32.).any():
                return float(frequency)
        return None


def welch_ring_spectrum(image):
    """Build a 2D Welch power map and off-axis radial profile from a registered average."""
    height, width = image.shape
    side = min(height, width) // 4
    if side < 16:
        return None
    window = np.outer(np.hanning(side), np.hanning(side))
    power = np.zeros((side, side), dtype=np.float64)
    used = 0
    for y in _welch_starts(height, side):
        for x in _welch_starts(width, side):
            tile = image[y:y + side, x:x + side]
            valid = np.isfinite(tile)
            if valid.mean() < .85:
                continue
            weight = window
            if not valid.all():
                distance = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 3)
                weight = window * np.minimum(1., distance / 3.)
            pixels = np.where(valid, tile, 0.)
            level = (pixels * weight).sum() / weight.sum()
            coefficients = np.fft.fft2((pixels - level) * weight)
            power += np.abs(coefficients)**2 / (weight**2).sum()
            used += 1
    if used < 2:
        return None

    power_map = np.fft.fftshift(power / used)
    center = side // 2
    power_map[center, center] = 0.
    radius = np.arange(1, (side + 1) // 2)
    angles = np.arange(180.)
    # Exclude the scan axes from the radial curve while keeping them visible in the map.
    angles = angles[np.abs((angles + 45.) % 90. - 45.) >= 10.]
    phi = np.deg2rad(angles)[:, None]
    polar = cv2.remap(power_map, (center + np.cos(phi) * radius).astype('f'),
                      (center + np.sin(phi) * radius).astype('f'), cv2.INTER_LINEAR)
    profile = polar.mean(axis=0)
    if profile.max() <= 1e-12:
        return None
    return WelchRingSpectrum(power_map, radius / side, profile, polar, angles, used)


def _welch_starts(length, side):
    stops = list(range(0, length - side + 1, side // 2))
    if stops[-1] != length - side:
        stops.append(length - side)
    return stops
