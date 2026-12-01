"""Register paired grayscale AOSLO AVI frames and average valid pixels.

Install: python -m pip install numpy opencv-python pystackreg tifffile matplotlib
Run:     python average_avi.py
Or:      python average_avi.py confocal.avi --fluorescence fluo.avi --reference 25 --frames 100 --no-show
Frame numbers shown to users start at 1. Internal indices start at 0.
"""
import argparse
import json
from time import perf_counter
from dataclasses import dataclass, field, asdict
from pathlib import Path

import cv2
import numpy as np
import tifffile
from pystackreg import StackReg


def gray(frame):
    if frame.ndim == 2:
        return frame.astype(np.float64)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float64)


def read_reference(path, index, cancelled=None):
    if index < 0:
        raise ValueError('Reference frame must be at least 1.')
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot open AVI: {path}')
        # Sequential decoding avoids inaccurate random seeking in some codecs.
        for _ in range(index + 1):
            if cancelled and cancelled():
                raise ProcessingCancelled('Loading cancelled. No outputs saved.')
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f'Reference frame {index + 1} is unavailable: {path}')
        return gray(frame)
    finally:
        cap.release()


def finish_average(total, count):
    result = np.full(total.shape, np.nan, dtype=np.float64)
    np.divide(total, count, out=result, where=count > 0)
    return result


def average_video(path, reference_index, mode='rigid', progress=None):
    result = process_stacks(path, reference_index, mode=mode, progress=progress)
    return result.confocal, result.confocal_count, result.matrices


@dataclass
class StackResult:
    confocal_path: Path
    fluorescence_path: Path | None
    reference_index: int
    mode: str
    reference: np.ndarray
    confocal: np.ndarray
    confocal_count: np.ndarray
    fluorescence: np.ndarray | None
    fluorescence_count: np.ndarray | None
    matrices: np.ndarray
    frame_indices: np.ndarray
    backend: str = 'cpu'
    frames_examined: int = 0
    skipped_frames: list = field(default_factory=list)
    quality_criteria: dict | None = None
    strip_options: dict | None = None
    strip_fields: list = field(default_factory=list)
    elapsed_seconds: float = 0.


@dataclass
class QualityCriteria:
    min_brightness: float = 0.25
    min_contrast: float = 0.25
    min_correlation: float = 0.3
    min_overlap: float = 0.5

    def __post_init__(self):
        if not all(0 <= v <= 1 for v in (self.min_brightness, self.min_contrast, self.min_overlap)):
            raise ValueError('Brightness, contrast and overlap ratios must be between 0 and 1.')
        if not -1 <= self.min_correlation <= 1:
            raise ValueError('Correlation must be between -1 and 1.')


def quality_sample(image):
    stride = max(1, int(np.ceil(max(image.shape) / 128)))
    return image[::stride, ::stride]


def quick_frame_reason(image, reference_stats, criteria):
    sample = quality_sample(image)
    if sample.mean() < reference_stats[0] * criteria.min_brightness:
        return 'low brightness'
    if sample.std() < max(1e-8, reference_stats[1] * criteria.min_contrast):
        return 'low contrast'
    return None


def aligned_frame_reason(reference, registered, valid, criteria):
    if np.mean(valid) < criteria.min_overlap:
        return 'low overlap'
    sample_valid = quality_sample(valid)
    a, b = quality_sample(reference)[sample_valid], quality_sample(registered)[sample_valid]
    if len(a) < 16:
        return 'low overlap'
    a, b = a - a.mean(), b - b.mean()
    denominator = np.sqrt(np.dot(a, a) * np.dot(b, b))
    correlation = float(np.dot(a, b) / denominator) if denominator > 1e-8 else 0
    return 'low correlation' if correlation < criteria.min_correlation else None


class ProcessingCancelled(Exception):
    pass


def process_stacks(path, reference_index, start_index=0, frame_count=None,
                   fluorescence_path=None, mode='rigid', progress=None, cancelled=None, backend='cpu', criteria=None,
                   strip_options=None):
    """Register the selected range; reference_index may be outside that range.

    Indices are zero-based. None means all remaining frames. The two sources must
    already have matching frame timing and pixel geometry. Only confocal data is
    used to estimate motion. No fluorescence intensity thresholds are applied.
    """
    started = perf_counter()
    if reference_index < 0 or start_index < 0:
        raise ValueError('Reference and first frame must be at least 1.')
    if frame_count is not None and frame_count < 1:
        raise ValueError('Frame count must be positive (or None for all remaining).')
    if mode not in ('rigid', 'translation'):
        raise ValueError('Unknown registration mode.')
    path = Path(path)
    fluorescence_path = Path(fluorescence_path) if fluorescence_path else None
    if fluorescence_path and path.resolve() == fluorescence_path.resolve():
        raise ValueError('Select different files for the confocal and fluorescence channels.')
    reference = read_reference(path, reference_index, cancelled=cancelled)
    ref_sample = quality_sample(reference)
    reference_stats = (ref_sample.mean(), ref_sample.std())
    if np.std(reference) < 1e-8:
        raise ValueError('Reference frame is blank. Choose a frame with visible structure.')
    sr = StackReg(StackReg.RIGID_BODY if mode == 'rigid' else StackReg.TRANSLATION)
    if backend not in ('cpu', 'gpu', 'auto', 'hybrid'):
        raise ValueError('Compute must be auto, gpu, hybrid, or cpu.')
    gpu = None
    if backend in ('gpu', 'auto', 'hybrid'):
        from gpu_registration import CudaRegistration, gpu_available
        if gpu_available():
            gpu = CudaRegistration(reference, mode, cancelled)
        elif backend in ('gpu', 'hybrid'):
            raise ValueError('CUDA is unavailable. Install requirements-gpu.txt or choose CPU.')
    selected_backend = 'gpu' if gpu is not None else 'cpu'
    if gpu is not None and backend == 'hybrid':
        selected_backend = 'hybrid'
    strip_engine = None
    if strip_options is not None:
        from strip_registration import StripRegistration
        strip_backend = 'cpu' if selected_backend == 'hybrid' else selected_backend
        strip_engine = StripRegistration(reference, strip_options, strip_backend, cancelled)
    total = np.zeros(reference.shape, dtype=np.float64)
    count = np.zeros(reference.shape, dtype=np.uint32)
    ftotal = np.zeros_like(total) if fluorescence_path else None
    fcount = np.zeros_like(count) if fluorescence_path else None
    mask = np.ones(reference.shape, dtype=np.float64)
    matrices, indices = [], []
    strip_fields = []
    examined, skipped = 0, []
    cap = cv2.VideoCapture(str(path))
    fcap = cv2.VideoCapture(str(fluorescence_path)) if fluorescence_path else None
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot open confocal AVI: {path}')
        if fcap is not None and not fcap.isOpened():
            raise ValueError(f'Cannot open fluorescence AVI: {fluorescence_path}')
        index = 0
        while frame_count is None or examined < frame_count:
            if cancelled and cancelled():
                raise ProcessingCancelled('Processing cancelled. No outputs saved.')
            ok, frame = cap.read()
            if not ok:
                if frame_count is not None:
                    raise ValueError(f'Cannot decode confocal frame {index + 1}; requested range is unavailable.')
                break
            fframe = None
            if fcap is not None:
                fok, fframe = fcap.read()
                if not fok:
                    raise ValueError(f'Cannot decode fluorescence frame {index + 1}; channels must cover the same range.')
            if index < start_index:
                index += 1
                continue
            image = gray(frame)
            fimage = gray(fframe) if fframe is not None else None
            if image.shape != reference.shape or (fimage is not None and fimage.shape != reference.shape):
                raise ValueError(f'Channel/frame dimensions differ at frame {index + 1}.')
            source_index = index
            index += 1
            examined += 1
            if progress:
                progress(examined)
            reason = quick_frame_reason(image, reference_stats, criteria) if criteria else None
            if reason:
                skipped.append({'frame': source_index + 1, 'reason': reason})
                continue
            if source_index == reference_index:
                matrix = np.eye(3)
                registered, coverage = image, mask
            else:
                if np.std(image) < 1e-8:
                    raise ValueError(f'Confocal frame {source_index + 1} is blank; registration is undefined.')
                try:
                    matrix = gpu.register(image) if gpu else sr.register(reference, image)
                except ValueError:
                    if not criteria:
                        raise
                    skipped.append({'frame': source_index + 1, 'reason': 'registration failed'})
                    continue
                if not np.isfinite(matrix).all():
                    if criteria:
                        skipped.append({'frame': source_index + 1, 'reason': 'registration failed'})
                        continue
                    raise ValueError(f'Registration failed at frame {source_index + 1}.')
                registered = gpu.transform(image, matrix) if gpu else sr.transform(image, tmat=matrix)
                coverage = gpu.transform(mask, matrix) if gpu else sr.transform(mask, tmat=matrix)
            strip_field = None
            if strip_engine:
                strip_field = (strip_engine.identity() if source_index == reference_index
                               else strip_engine.estimate(registered, coverage))
                if not strip_field.valid_rows.any():
                    skipped.append({'frame': source_index + 1, 'reason': 'no reliable strips'})
                    continue
                registered, valid = strip_engine.warp(image, matrix, strip_field)
            else:
                valid = (coverage > 0.999) & np.isfinite(registered)
            reason = aligned_frame_reason(reference, registered, valid, criteria) if criteria else None
            if reason:
                skipped.append({'frame': source_index + 1, 'reason': reason})
                continue
            total += np.where(valid, registered, 0)
            count += valid.astype(np.uint32)
            if fimage is not None:
                if strip_engine:
                    transformed, fvalid = strip_engine.warp(fimage, matrix, strip_field)
                else:
                    transformed = (fimage if source_index == reference_index else
                                   gpu.transform(fimage, matrix) if gpu else sr.transform(fimage, tmat=matrix))
                    fvalid = (coverage > 0.999) & np.isfinite(transformed)
                ftotal += np.where(fvalid, transformed, 0)
                fcount += fvalid.astype(np.uint32)
            matrices.append(matrix.copy())
            indices.append(source_index)
            if strip_field is not None:
                strip_fields.append(strip_field)
    finally:
        cap.release()
        if fcap is not None:
            fcap.release()
    if not matrices:
        if skipped:
            raise ValueError(f'All {examined} frames were rejected. Choose a clearer reference or relax the filters.')
        raise ValueError('No frames available in the selected range.')
    return StackResult(path, fluorescence_path, reference_index, mode, reference,
                       finish_average(total, count), count,
                       finish_average(ftotal, fcount) if ftotal is not None else None,
                       fcount, np.asarray(matrices), np.asarray(indices), selected_backend, examined, skipped,
                       asdict(criteria) if criteria else None,
                       asdict(strip_options) if strip_options else None, strip_fields,
                       perf_counter() - started)


def display_limits(image):
    values = image[np.isfinite(image)]
    if not values.size:
        return 0., 1.
    lo, hi = np.percentile(values, [1, 99])
    if hi <= lo:
        return float(lo - 0.5), float(hi + 0.5)
    return float(lo), float(hi)


def average_preview(image):
    """Return an 8-bit display image and the intensity limits used to make it."""
    lo, hi = display_limits(image)
    preview = np.zeros(image.shape, dtype=np.uint8)
    valid = np.isfinite(image)
    preview[valid] = (255 * np.clip((image[valid] - lo) / (hi - lo), 0, 1)).astype(np.uint8)
    return preview, (lo, hi)


def save_stack_results(result):
    base = result.confocal_path.parent / f'{result.confocal_path.stem}_average_ref{result.reference_index + 1:05d}'
    destination = base
    suffix = 2
    while destination.exists():
        destination = base.with_name(f'{base.name}_{suffix}')
        suffix += 1
    destination.mkdir()
    limits = {}
    for name, image, count in [('confocal', result.confocal, result.confocal_count),
                                ('fluorescence', result.fluorescence, result.fluorescence_count)]:
        if image is None:
            continue
        tifffile.imwrite(destination / f'{name}_average.tif', image.astype(np.float32))
        tifffile.imwrite(destination / f'{name}_coverage.tif', count)
        preview, limits[name] = average_preview(image)
        if not cv2.imwrite(str(destination / f'{name}_preview.png'), preview):
            raise OSError('Could not save preview PNG.')
    np.save(destination / 'transforms.npy', result.matrices)
    np.save(destination / 'frame_indices.npy', result.frame_indices)
    if result.strip_fields:
        np.savez_compressed(destination / 'strip_fields.npz',
                            dx=np.stack([f.dx for f in result.strip_fields]),
                            dy=np.stack([f.dy for f in result.strip_fields]),
                            valid_rows=np.stack([f.valid_rows for f in result.strip_fields]))
    tifffile.imwrite(destination / 'confocal_reference.tif', result.reference.astype(np.float32))
    metadata = {'confocal_source': str(result.confocal_path.resolve()),
                'fluorescence_source': str(result.fluorescence_path.resolve()) if result.fluorescence_path else None,
                'reference_frame_1_based': result.reference_index + 1,
                'source_frames_1_based': (result.frame_indices + 1).tolist(),
                'frames_averaged': len(result.matrices), 'mode': result.mode,
                'frames_examined': result.frames_examined, 'skipped_frames': result.skipped_frames,
                'quality_criteria': result.quality_criteria,
                'strip_options': result.strip_options,
                'backend': result.backend,
                'global_backend': 'gpu' if result.backend in ('gpu', 'hybrid') else 'cpu',
                'strip_backend': ('cpu' if result.backend == 'hybrid' else result.backend) if result.strip_options else None,
                'elapsed_seconds': result.elapsed_seconds,
                'registration_algorithm': 'CUDA multiscale normalized Gauss-Newton' if result.backend in ('gpu', 'hybrid') else 'PyStackReg',
                'interpolation': 'bilinear' if result.backend in ('gpu', 'hybrid') or result.strip_options else 'cubic spline (TurboReg)',
                'preview_limits_1_99_percentile': limits,
                'note': 'Transforms estimated only from confocal. Channels assumed synchronized '
                        'and spatially calibrated. Coverage-corrected means in decoded grayscale '
                        'intensity units. NaN means no coverage. Previews scale channels separately. '
                        'Quality thresholds and skipped source frames are recorded above. '
                        'No brightness normalization is applied to the averaged intensities.'}
    (destination / 'settings.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return destination


def choose_reference(path):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider, Button

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot open AVI: {path}')
        number = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, frame = cap.read()
        if not ok or number < 1:
            raise ValueError(f'No readable frames: {path}')
        selected = []
        fig, ax = plt.subplots(figsize=(9, 8))
        fig.subplots_adjust(bottom=0.23)
        image = ax.imshow(gray(frame), cmap='gray', vmin=0, vmax=255)
        ax.set_title(f'{path.name} — choose reference frame')
        ax.axis('off')
        slider = Slider(fig.add_axes([0.17, 0.13, 0.65, 0.035]),
                        'Frame', 1, max(2, number), valinit=1, valstep=1, valfmt='%0.0f')
        button = Button(fig.add_axes([0.35, 0.035, 0.3, 0.055]), 'Use this frame')

        def update(value):
            index = min(int(value), number) - 1
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            readable, current = cap.read()
            if readable:
                image.set_data(gray(current))
                ax.set_title(f'{path.name} — frame {index + 1} / {number}')
                fig.canvas.draw_idle()

        def accept(event):
            selected.append(min(int(slider.val), number) - 1)
            plt.close(fig)

        slider.on_changed(update)
        button.on_clicked(accept)
        plt.show()
        return selected[0] if selected else None
    finally:
        cap.release()


def save_results(path, reference_index, mode, average, count, matrices):
    # A new folder each run prevents overwriting previous results.
    base = path.parent / f'{path.stem}_average_ref{reference_index + 1:05d}'
    destination = base
    suffix = 2
    while destination.exists():
        destination = base.with_name(f'{base.name}_{suffix}')
        suffix += 1
    destination.mkdir()
    tifffile.imwrite(destination / 'average.tif', average.astype(np.float32))
    tifffile.imwrite(destination / 'coverage.tif', count)
    np.save(destination / 'transforms.npy', matrices)
    finite = np.isfinite(average)
    values = average[finite]
    lo, hi = np.percentile(values, [1, 99])
    preview = np.zeros(average.shape, dtype=np.uint8)
    if hi > lo:
        preview[finite] = (255 * np.clip((values - lo) / (hi - lo), 0, 1)).astype(np.uint8)
    else:
        preview[finite] = np.clip(values, 0, 255).astype(np.uint8)
    if not cv2.imwrite(str(destination / 'preview.png'), preview):
        raise OSError('Could not save preview PNG.')
    metadata = {'source': str(path.resolve()), 'reference_frame_1_based': reference_index + 1,
                'frames_decoded': len(matrices), 'mode': mode,
                'preview_percentiles': [float(lo), float(hi)],
                'note': 'Grayscale decoded intensities; NaN indicates no coverage. '
                        'No per-frame brightness normalization or quality rejection.'}
    (destination / 'settings.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='*', type=Path)
    parser.add_argument('--directory', type=Path, default=Path(r'C:\Data'))
    parser.add_argument('--reference', type=int, help='Reference frame number, starting at 1; otherwise show picker')
    parser.add_argument('--mode', choices=['rigid', 'translation'], default='rigid')
    parser.add_argument('--fluorescence', type=Path, help='Synchronized fluorescence AVI (one confocal input only)')
    parser.add_argument('--start', type=int, default=1, help='First frame to average, starting at 1')
    parser.add_argument('--frames', type=int, default=0, help='Number of frames to average; 0 = all remaining')
    parser.add_argument('--no-show', action='store_true', help='Do not open result plots (CLI only)')
    parser.add_argument('--backend', choices=['auto', 'cpu', 'gpu', 'hybrid'], default='auto')
    parser.add_argument('--save-output', action='store_true', help='Explicitly export files; disabled by default')
    parser.add_argument('--filter', action='store_true', help='Skip bad confocal frames and their paired fluorescence frames')
    parser.add_argument('--min-brightness', type=float, default=0.25)
    parser.add_argument('--min-contrast', type=float, default=0.25)
    parser.add_argument('--min-correlation', type=float, default=0.3)
    parser.add_argument('--strips', action='store_true', help='Horizontal strip refinement after global registration')
    parser.add_argument('--strip-height', type=int, default=32)
    parser.add_argument('--strip-overlap', type=int, default=16)
    parser.add_argument('--strip-max-shift', type=int, default=16)
    parser.add_argument('--strip-correlation', type=float, default=0.4)
    args = parser.parse_args()
    if args.reference is not None and args.reference < 1:
        parser.error('--reference must be at least 1')
    if args.start < 1 or args.frames < 0:
        parser.error('--start must be at least 1 and --frames must be at least 0')
    if args.fluorescence and len(args.files) != 1:
        parser.error('--fluorescence requires exactly one confocal input file')
    files = args.files
    if not files:
        from averager_app import launch
        launch(args.directory)
        return 0
    failures = 0
    for path in files:
        try:
            index = args.reference - 1 if args.reference is not None else choose_reference(path)
            if index is None:
                print(f'Skipped: {path}')
                continue
            print(f'\nProcessing {path}; reference frame {index + 1}', flush=True)
            from strip_registration import StripOptions
            result = process_stacks(
                path, index, mode=args.mode, start_index=args.start - 1,
                frame_count=args.frames or None, fluorescence_path=args.fluorescence,
                backend=args.backend,
                criteria=QualityCriteria(args.min_brightness, args.min_contrast, args.min_correlation) if args.filter else None,
                strip_options=StripOptions(args.strip_height, args.strip_overlap, args.strip_max_shift,
                                           args.strip_correlation) if args.strips else None,
                progress=lambda n: print(f'\rRegistered {n} frames', end='', flush=True))
            print(f'\nKept {len(result.matrices)} / {result.frames_examined}; skipped {len(result.skipped_frames)}.')
            print(f'{result.backend}: {result.elapsed_seconds:.2f} s, '
                  f'{result.frames_examined / max(result.elapsed_seconds, 1e-9):.1f} source frames/s')
            if args.save_output:
                destination = save_stack_results(result)
                print(f'Saved: {destination}')
            if not args.no_show:
                import matplotlib.pyplot as plt
                from averager_app import plot_results
                figure = plt.figure(figsize=(11, 8))
                plot_results(figure, result)
                plt.show()
        except Exception as exc:
            failures += 1
            print(f'\nFailed: {path}\n{exc}')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
