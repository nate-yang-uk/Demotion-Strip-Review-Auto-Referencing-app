"""Review full-frame or strip registration for paired AOSLO recordings."""
import hashlib
import json
import queue
import re
import sys
from itertools import chain
from contextlib import ExitStack, closing, contextmanager
from functools import partial
import threading
from tempfile import TemporaryDirectory, gettempdir
import tkinter as tk
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter.font import Font

import cv2
import numpy as np
import tifffile
from matplotlib import colormaps
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.widgets import RectangleSelector
from PIL import Image, ImageTk
from pystackreg import StackReg
from tkinterdnd2 import COPY, DND_FILES, REFUSE_DROP, TkinterDnD

from ao_montaging import find_ao_links, partition_montage_links
from eye_motion_repair import estimate_motion_repair, load_scanner_calibration
from average_avi import average_preview, display_limits, finish_average, gray, read_reference as read_avi_reference
from averager_app import apply_theme, dark_title_bar, show_export_folder, theme_figure
from batch_registration import BatchTranslation, correlation, fit_interleave_correction
from gpu_registration import gpu_available
from montage_editor import MontageEditor
from preview_reader import PreviewReader
from quality_registration import (DETAIL_BACKGROUND_FRACTION, DETAIL_BACKGROUND_SIGMA, FrameAverage,
                                  PatchRefiner, QualityAverages, averaged_reference, compare_averages,
                                  detail_band, display_detail, split_frames)
from reference_selection import choose_quality_seed, cluster_around_references, select_reference_clusters
from review_enhancements import (dewarp_channels, load_exported_clusters,
                                 publish_staged_directory, suggest_strips)
from rpe_patch_analysis import MIN_PATCH_SIZE, RpePatchFrameSelection, analyse_rpe_patch
from rpe_patch_view import show_rpe_patch
from single_pass_interleave import FIT_INTERVAL, correct_interleave_pair, is_corrected
from spectral_filter import SpectralBand
from spectral_review import SpectrumWindow
from strip_registration import (StripMatch, StripOptions, StripRegistration, samples_stretched_rows,
                                scanline_texture_ratio, stretched_scanlines)

RECORDING_FORMATS = ('.avi', '.tif', '.tiff')
CORRECTED_AVI_CODEC = 'Y800'
DEFAULT_LOCAL_STRIP_NCC = .35
LATEST_CORRECTED_AVIS = Path(gettempdir()) / 'aoslo-registration-latest-avi.json'


@dataclass(frozen=True)
class CorrectedAviExport:
    export_id: str
    confocal: Path
    fluorescence: Path
    reference: int
    count: int


def read_corrected_avi_export(manifest):
    try:
        data = json.loads(manifest.read_text(encoding='utf-8'))
        primary, secondary = (Path(data[key]) for key in ('primary', 'secondary'))
        reference, count = data['reference_frame'], data['n_frames']
        export_id = data['export_id']
        if (not isinstance(export_id, str) or not export_id or type(reference) is not int or type(count) is not int or
                not 1 <= reference <= count or primary == secondary or
                not all(p.is_absolute() and p.suffix.lower() == '.avi' and p.is_file() for p in (primary, secondary))):
            return None
        return CorrectedAviExport(export_id, primary, secondary, reference, count)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def run_with_backend(preference, progress, work):
    if preference == 'cpu':
        return work('cpu')
    if not gpu_available():
        if preference == 'gpu':
            raise ValueError('CUDA is unavailable. Install requirements-gpu.txt or choose CPU.')
        progress('CUDA unavailable · using CPU')
        return work('cpu')
    try:
        return work('gpu')
    except Exception as error:
        from cupy.cuda.compiler import CompileException
        from cupy.cuda.memory import OutOfMemoryError
        from cupy.cuda.runtime import CUDARuntimeError
        from cupy.cuda.cufft import CuFFTError

        known_failure = (isinstance(error, (CUDARuntimeError, CuFFTError, CompileException, OutOfMemoryError))
                         or (isinstance(error, (OSError, ImportError, RuntimeError)) and
                             any(name in str(error).lower() for name in ('cuda', 'nvrtc', 'cufft'))))
        if not known_failure:
            raise
        if preference == 'gpu':
            raise ValueError(f'CUDA processing failed. {error}') from error
    progress('CUDA processing failed · restarting on CPU')
    return work('cpu')


@dataclass
class ReviewedFrame:
    matrix: np.ndarray
    matches: list
    stretched_rows: np.ndarray | None = None
    global_score: float | None = None
    patch_grid: np.ndarray | None = None


def video_frames(path, first, count):
    if path.suffix.lower() in ('.tif', '.tiff'):
        with tifffile.TiffFile(path) as source:
            if first < 0 or first + count > len(source.pages):
                raise ValueError(f'Frame range is unavailable in {path.name}.')
            for index in range(first, first + count):
                yield index, gray(source.pages[index].asarray())
        return
    with open_capture(path) as capture:
        for index in range(first + count):
            if index < first:
                ok = capture.grab()
            else:
                ok, frame = capture.read()
            if not ok:
                raise ValueError(f'Cannot decode frame {index + 1} in {path.name}.')
            if index >= first:
                yield index, gray(frame)


def read_reference(path, index):
    if Path(path).suffix.lower() in ('.tif', '.tiff'):
        with closing(video_frames(Path(path), index, 1)) as frames:
            return next(frames)[1]
    return read_avi_reference(path, index)


def find_channel_pairs(folder):
    """Pair case-insensitive SLO0/SLO1 tokens with identical surrounding names."""
    channels = {}
    for path in sorted(folder.iterdir()):
        extension = path.suffix.lower()
        if not path.is_file() or extension not in RECORDING_FORMATS:
            continue
        parts = re.split(r'(?<![a-z0-9])SLO([01])(?![a-z0-9])', path.stem, maxsplit=1, flags=re.I)
        if len(parts) == 3:
            prefix, channel, suffix = parts
            format_key = 'avi' if extension == '.avi' else 'tiff'
            channels.setdefault((prefix.lower(), suffix.lower(), format_key), {})[channel] = path
    return [(pair['0'], pair.get('1')) for pair in channels.values() if '0' in pair]


def video_info(path):
    if path.suffix.lower() in ('.tif', '.tiff'):
        with tifffile.TiffFile(path) as source:
            if not source.pages or len(source.pages[0].shape) != 2:
                raise ValueError(f'{path.name} is not a grayscale TIFF stack.')
            return len(source.pages), source.pages[0].shape
    with open_capture(path) as capture:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        shape = (int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
        if count < 1 or min(shape) < 1:
            raise ValueError(f'No readable frames in {path.name}.')
        return count, shape


@contextmanager
def open_capture(path):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f'Cannot open AVI: {path}')
        yield capture
    finally:
        capture.release()


ANCHORS = 'anchors'
OVERLAY_COLORS = {
    'Red / Cyan': (1, 0, 0),
    'Cyan / Red': (0, 1, 1),
    'Green / Magenta': (0, 1, 0),
    'Magenta / Green': (1, 0, 1),
    'Blue / Yellow': (0, 0, 1),
    'Yellow / Blue': (1, 1, 0),
}


def landmark_fit(anchors):
    """Collapse landmarks on the same scanline and retain a monotonic set."""
    points = np.asarray(anchors, dtype=float)
    row_ids = np.floor(points[:, 1] + 0.5).astype(int)
    groups = [(row, points[row_ids == row]) for row in np.unique(row_ids)]
    fixed = np.array([np.median(group[:, 1]) for _, group in groups])
    shifts = np.stack([np.median(group[:, 2:] - group[:, :2], axis=0) for _, group in groups])
    ordered_y = 0.899 * fixed + shifts[:, 1]
    paths = []
    for i, value in enumerate(ordered_y):
        previous = max((paths[j] for j in range(i) if ordered_y[j] < value), key=len, default=())
        paths.append((*previous, i))
    chosen = np.array(max(paths, key=len))
    return fixed[chosen], shifts[chosen], {groups[i][0] for i in chosen}


def landmark_displacement(anchors, rows):
    fixed, shifts, _ = landmark_fit(anchors)
    return np.interp(rows, fixed, shifts[:, 0]), np.interp(rows, fixed, shifts[:, 1])


def moving_to_reference_rows(anchors, height, rows):
    fixed, shifts, _ = landmark_fit(anchors)
    knots = np.unique([0., height - 1, *fixed])
    return np.interp(rows, knots + np.interp(knots, fixed, shifts[:, 1]), knots, left=np.nan, right=np.nan)


def reference_in_moving_space(reference, anchors):
    """Sample the reference in the unwarped moving pane's coordinates."""
    height, width = reference.shape
    x = np.arange(width, dtype=np.float32)[None, :]
    ref_y = moving_to_reference_rows(anchors, height, np.arange(height))
    dx, _ = landmark_displacement(anchors, ref_y)
    map_y = np.broadcast_to(ref_y[:, None], (height, width)).astype(np.float32)
    map_x = (x - dx[:, None]).astype(np.float32)
    valid = (np.isfinite(map_y) & (map_x >= 0) & (map_x <= width - 1))
    mapped = cv2.remap(np.asarray(reference, dtype=np.float32), map_x, map_y, cv2.INTER_LINEAR)
    return np.where(valid, mapped, np.nan)


class Review:
    def __init__(self, path, reference_index, first, count, options, progress, fluorescence_path=None,
                 min_ncc=0.4, cluster=None, rejected_frames=(), translation_factory=None, preprocess=None, *,
                 reference_image=None, refine_patches=False, detail_matching=False, quality_saccades=None,
                 backend='cpu', coarse_frames=None):
        self.path, self.reference_index = path, reference_index
        self.first, self.count = first, count
        self.cluster = cluster
        self.rejected_frames = frozenset(rejected_frames)
        if reference_index in self.rejected_frames:
            raise ValueError('Choose a reference frame that has not been rejected.')
        members = set(cluster.members) if cluster is not None else None
        weak_members = set(cluster.weak_members) if cluster is not None else set()
        self.fluorescence_path = fluorescence_path
        self.strip_mode = options is not None
        self.min_ncc = options.min_correlation if self.strip_mode else min_ncc
        self.preprocess = preprocess
        self.backend = backend
        self.reference = read_reference(path, reference_index) if reference_image is None else reference_image
        if preprocess is not None and reference_image is None:
            self.reference = preprocess(self.reference)
        if np.std(self.reference) < 1e-8:
            raise ValueError('Choose a reference frame with visible texture.')
        matching_reference = detail_band(self.reference, .7, 4) if detail_matching else self.reference
        self.engine = StripRegistration(matching_reference, options or StripOptions(), backend=backend)
        self.patch_refiner = PatchRefiner(self.reference) if refine_patches else None
        self.quality = None
        self.quality_partitions = None
        self.frames = {}
        self.edits = {}
        self.reviewed_frames = set()
        self.skipped = []
        registrar = StackReg(StackReg.TRANSLATION)
        if translation_factory is None and backend == 'gpu':
            translation_factory = partial(BatchTranslation, backend=backend)
        translation = translation_factory(self.reference) if translation_factory is not None else None
        mask = np.ones_like(self.reference)
        screen_motion = (self.strip_mode and options.reject_saccades
                         if quality_saccades is None else quality_saccades)
        if screen_motion:
            ref_ratio = scanline_texture_ratio(self.reference)
            finite_ratio = ref_ratio[np.isfinite(ref_ratio)]
            reference_level = np.median(finite_ratio) if finite_ratio.size else np.inf
        for index, image in self.recording_frames(path, first, count):
            if index in self.rejected_frames or (members is not None and index not in members):
                continue
            progress(f'Analysing frame {index + 1} of {first + count}')
            if image.shape != self.reference.shape:
                raise ValueError(f'Frame {index + 1} has different dimensions.')
            distorted = stretched_scanlines(scanline_texture_ratio(image), reference_level) if screen_motion else None
            if index == reference_index:
                self.frames[index] = ReviewedFrame(np.eye(3), [], distorted, 1.)
                continue
            if np.std(image) < 1e-8:
                self.skipped.append(index + 1)
                continue
            try:
                if translation is None:
                    matrix = registrar.register(self.reference, image)
                    aligned = registrar.transform(image, tmat=matrix)
                    coverage = registrar.transform(mask, tmat=matrix)
                else:
                    previous = coarse_frames.get(index) if coarse_frames is not None else None
                    if previous is None:
                        matrix, aligned, coverage = translation(image)
                    else:
                        matrix, aligned, coverage = translation.align(image, previous.matrix)
            except ValueError:
                self.skipped.append(index + 1)
                continue
            if not np.isfinite(matrix).all():
                self.skipped.append(index + 1)
                continue
            global_score = None
            if translation is not None:
                covered = coverage[::2, ::2] > .999
                global_score = correlation(self.reference[::2, ::2], aligned[::2, ::2], covered)
            if self.strip_mode:
                matching = detail_band(aligned, .7, 4) if detail_matching else aligned
                matches = self.engine.inspect(matching, coverage)
                if distorted is not None and distorted.any():
                    for number, match in enumerate(matches):
                        source_rows = np.arange(match.top, match.bottom) + matrix[1, 2] + match.dy
                        count_bad = samples_stretched_rows(distorted, source_rows).sum()
                        if count_bad >= min(6, match.bottom - match.top):
                            matches[number] = replace(match, accepted=False, issue='Suspected saccade')
            else:
                valid = coverage > 0.999
                ref_pixels, moving_pixels = self.reference[valid], aligned[valid]
                score = None
                if len(ref_pixels) >= 8 and min(np.std(ref_pixels), np.std(moving_pixels)) > 1e-8:
                    score = float(np.corrcoef(ref_pixels, moving_pixels)[0, 1])
                issue = 'Low correlation' if score is None or score < self.min_ncc else ''
                # Keep the global result visible for review, including low-NCC frames.
                accepted = quality_saccades is None or (global_score is not None and global_score >= .18)
                matches = [StripMatch(0, image.shape[0], score=score, issue=issue or
                                      ('' if accepted else 'Weak global match'), accepted=accepted)]
            if index in weak_members:
                matches = [replace(match, accepted=False, issue='Weak cluster match')
                           if match.issue != 'Suspected saccade' else match for match in matches]
            self.frames[index] = ReviewedFrame(matrix.copy(), matches, distorted, global_score)
            if self.patch_refiner is not None:
                warped, usable = self.render(index, image)
                self.frames[index].patch_grid = self.patch_refiner.fit(warped, usable)
        if not self.frames:
            raise ValueError('No frames could be registered in this range.')

    def recording_frames(self, path, first, count):
        with closing(video_frames(path, first, count)) as frames:
            for index, image in frames:
                yield index, self.preprocess(image) if self.preprocess is not None else image

    def read_frame(self, path, index):
        image = read_reference(path, index)
        return self.preprocess(image) if self.preprocess is not None else image

    def manual_progress(self):
        edited = {index for index, shifts in self.edits.items() if shifts}
        available = set(self.frames)
        total = len(self.cluster.members) if self.cluster else len(available) + len(self.skipped)
        return len((self.reviewed_frames | edited) & available) + len(self.skipped), total

    def matches(self, index, shifts=None):
        frame = self.frames[index]
        shifts = self.edits.get(index, {}) if shifts is None else shifts
        if ANCHORS in shifts:
            return [StripMatch(match.top, match.bottom, issue='', accepted=True) for match in frame.matches]
        return frame.matches

    def render(self, index, image, edits=None):
        if image.shape != self.reference.shape:
            raise ValueError(f'Frame {index + 1} has different dimensions.')
        frame = self.frames[index]
        field = self.field(index, edits)
        shifts = (self.edits if edits is None else edits).get(index, {})
        if frame.patch_grid is None or ANCHORS in shifts:
            return self.engine.warp(image, frame.matrix, field)
        dy, dx = self.patch_refiner.maps(frame.patch_grid)
        height, width = image.shape
        rows = np.arange(height)
        y = rows[:, None] + dy
        x = np.arange(width)[None, :] + dx + np.interp(y, rows, field.dx)
        valid = field.valid_rows[:, None] & (np.interp(y, rows, field.valid_rows, left=0, right=0) > .999)
        y += np.interp(y, rows, field.dy)
        determinant = np.gradient(x, axis=1) * np.gradient(y, axis=0) - np.gradient(x, axis=0) * np.gradient(y, axis=1)
        sx = frame.matrix[0, 0] * x + frame.matrix[0, 1] * y + frame.matrix[0, 2]
        sy = frame.matrix[1, 0] * x + frame.matrix[1, 1] * y + frame.matrix[1, 2]
        valid &= (determinant > .1) & (sx >= 0) & (sx <= width-1) & (sy >= 0) & (sy <= height-1)
        if frame.stretched_rows is not None:
            valid &= ~samples_stretched_rows(frame.stretched_rows, sy)
        output = cv2.remap(np.asarray(image, dtype=np.float32), sx.astype(np.float32),
                           sy.astype(np.float32), cv2.INTER_LINEAR)
        return output, valid & np.isfinite(output)

    def field(self, index, edits=None):
        edits = self.edits if edits is None else edits
        shifts = edits.get(index, {})
        field = (self.engine.identity() if index == self.reference_index else
                 self.engine.build_field(self.matches(index, shifts), shifts))
        if ANCHORS in shifts:
            rows = np.arange(self.reference.shape[0], dtype=float)
            dx, dy = landmark_displacement(shifts[ANCHORS], rows + field.dy)
            dy += field.dy
            field = replace(field, dx=dx + field.dx, dy=dy,
                            valid_rows=field.valid_rows & (np.gradient(rows + dy) > 0.1))
        frame = self.frames[index]
        if frame.stretched_rows is not None:
            rows = np.arange(self.reference.shape[0], dtype=float) + field.dy
            bad_source = samples_stretched_rows(frame.stretched_rows, rows + frame.matrix[1, 2])
            slope = np.gradient(rows)
            safe = ~bad_source & (slope >= .55) & (slope <= 1.65) & (np.abs(np.gradient(field.dx)) <= .85)
            field = replace(field, valid_rows=field.valid_rows & safe)
        return field

    def repair_map(self, edits, calibration=None):
        if not self.strip_mode:
            return None
        fields = [self.field(index, edits) for index in self.frames if index != self.reference_index]
        return estimate_motion_repair([field for field in fields if field.valid_rows.any()],
                                      self.reference.shape[0], calibration=calibration)

    def dewarp(self, totals, counts, edits, calibration=None):
        correction = self.repair_map(edits, calibration)
        return dewarp_channels(totals, counts, correction.remap) if correction is not None else None

    def render_preview(self, index, image, selected):
        """Show provisional alignment where the strict output has no coverage."""
        aligned, valid = self.render(index, image)
        if valid.all():
            return aligned, False
        frame = self.frames[index]
        context, context_valid = self.engine.warp(image, frame.matrix, self.engine.identity())
        if not context_valid.any():
            context, context_valid = image, np.isfinite(image)
        if selected is not None:
            match = self.matches(index)[selected]
            if not match.accepted and selected not in self.edits.get(index, {}):
                field = self.engine.build_field([match], {0: (match.dx, match.dy)})
                candidate, candidate_valid = self.engine.warp(image, frame.matrix, field)
                context = np.where(candidate_valid, candidate, context)
                context_valid |= candidate_valid
        provisional = ~valid & context_valid
        return np.where(valid, aligned, np.where(provisional, context, np.nan)), bool(provisional.any())

    def sources(self):
        sources = [('confocal', self.path)]
        if self.fluorescence_path:
            sources.append(('fluorescence', self.fluorescence_path))
        return sources

    def accumulate(self, edits, progress, on_frame=None, channel=None, *, frame_indices=None):
        sources = [(name, path) for name, path in self.sources() if channel is None or name == channel]
        included = self.frames.keys() if frame_indices is None else self.frames.keys() & frame_indices
        totals = {name: np.zeros(self.reference.shape, dtype=np.float64) for name, _ in sources}
        counts = {name: np.zeros(self.reference.shape, dtype=np.uint32) for name, _ in sources}
        with ExitStack() as stack:
            streams = [stack.enter_context(closing(self.recording_frames(path, self.first, self.count)))
                       for _, path in sources]
            for paired in zip(*streams, strict=True):
                index = paired[0][0]
                progress(f'Rendering frame {index + 1} of {self.first + self.count}')
                for (name, _), (_, image) in zip(sources, paired):
                    if image.shape != self.reference.shape:
                        raise ValueError(f'{name.title()} frame {index + 1} has different dimensions.')
                    if index in included:
                        aligned, valid = self.render(index, image, edits)
                        totals[name] += np.where(valid, aligned, 0)
                        counts[name] += valid
                        if on_frame is not None:
                            on_frame(name, index, aligned, valid)
        return totals, counts

    def video_intensity_limits(self, path):
        if path.suffix.lower() == '.avi':
            return 0., 255.
        indices = sorted(self.frames)
        sampled = np.linspace(0, len(indices) - 1, min(9, len(indices)), dtype=int)
        pixels = np.concatenate([self.read_frame(path, indices[i])[::3, ::3].ravel() for i in sampled])
        return display_limits(pixels)

    @contextmanager
    def corrected_video_writers(self, directory, correction):
        fps = 0.
        if self.path.suffix.lower() == '.avi':
            with open_capture(self.path) as capture:
                fps = capture.get(cv2.CAP_PROP_FPS)
        else:
            with tifffile.TiffFile(self.path) as source:
                try:
                    fps = float((source.imagej_metadata or {}).get('fps', 0.))
                except (TypeError, ValueError):
                    fps = 0.
        fps_source = 'confocal source'
        if not np.isfinite(fps) or fps <= 0:
            fps, fps_source = 30., 'default'
        height, width = self.reference.shape
        # ImageJ expects four-byte grayscale rows and OpenCV encodes even dimensions.
        canvas_width, canvas_height = width + (-width % 4), height + height % 2
        limits, source_frames = {}, []
        paths = {}
        with ExitStack() as stack:
            writers = {}
            for name, source in self.sources():
                limits[name] = self.video_intensity_limits(source)
                path = paths[name] = directory / f'{name}_corrected.avi'
                writer = cv2.VideoWriter(str(path), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*CORRECTED_AVI_CODEC), fps,
                                         (canvas_width, canvas_height), isColor=False)
                stack.callback(writer.release)
                if not writer.isOpened():
                    raise ValueError('Could not open an uncompressed grayscale AVI writer.')
                writers[name] = writer

            def write_frame(name, index, image, mask):
                if correction is not None:
                    signal, coverage = dewarp_channels({name: np.where(mask, image, 0)},
                                                      {name: mask}, correction.remap)
                    image = finish_average(signal[name], coverage[name])
                    mask = coverage[name] > 0
                lo, hi = limits[name]
                encoded = np.zeros((canvas_height, canvas_width), np.uint8)
                pixels = encoded[:height, :width]
                pixels[mask] = np.rint(np.clip((image[mask] - lo) * (255 / (hi - lo)), 0, 255)).astype(np.uint8)
                writers[name].write(encoded)
                if name == 'confocal':
                    source_frames.append(index + 1)

            yield write_frame, {'fps': fps, 'fps_source': fps_source, 'size': [canvas_width, canvas_height],
                                'image_size': [width, height], 'codec': CORRECTED_AVI_CODEC, 'bit_depth': 8,
                                'files': {name: path.name for name, path in paths.items()},
                                'intensity_limits': limits, 'black_pixels_can_indicate_missing_coverage': True,
                                'source_frames': source_frames}
        for path in paths.values():
            with open_capture(path) as capture:
                if int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != len(source_frames):
                    raise ValueError(f'{path.name} did not save all corrected frames.')

    def export(self, destination, progress, dewarp=False, calibration=None, corrected_video=True, *,
               patch_selection=None):
        correction = self.repair_map(self.edits, calibration) if dewarp else None
        selected = patch_selection.indices if patch_selection is not None else None
        settings = {
            'rejected_reference_frames': [index + 1 for index in sorted(self.rejected_frames)],
            'marked_reviewed_frames': sorted(index + 1 for index in self.reviewed_frames),
            'reference_dewarp_requested': dewarp,
            'reference_dewarp_applied': correction is not None,
            'eye_motion_repair': ({
                'dynamic_repair': correction.dynamic,
                'scanner_calibration': str(calibration.path) if calibration is not None else None,
                'remap_file': 'eye_motion_repair.npz',
            } if correction is not None else None),
            'source': str(self.path.resolve()), 'reference_frame': self.reference_index + 1,
            'first_frame': self.first + 1, 'frame_count': self.count,
            'fluorescence_source': str(self.fluorescence_path.resolve()) if self.fluorescence_path else None,
            'mode': 'strips' if self.strip_mode else 'full_frame_translation',
            'compute_backend': self.backend,
            'auto_reference_cluster': ({'suggested_reference': self.cluster.reference + 1,
                                        'members': [index + 1 for index in self.cluster.members],
                                        'weak_members': [index + 1 for index in self.cluster.weak_members]}
                                       if self.cluster is not None else None),
            'min_ncc': self.min_ncc, 'skipped_frames': self.skipped,
            'strip_options': asdict(self.engine.options) if self.strip_mode else None,
            'coordinates': 'Frame numbers are 1-based. Strip indices and half-open row ranges are 0-based. '
                           'Shifts map output to input in the globally aligned frame. Null edits exclude a match. '
                           'Landmark pairs are [reference x, reference y, moving x, moving y] in pixels '
                           'of the reference and globally aligned moving views. Strip edits are residual to landmarks.',
            'frames': {index + 1: {'matrix': frame.matrix.tolist(),
                                   'matches': [asdict(match) for match in frame.matches],
                                   'suspected_saccade_source_rows': (np.flatnonzero(frame.stretched_rows).tolist()
                                                                      if frame.stretched_rows is not None else []),
                                   'edits': self.edits.get(index, {})}
                       for index, frame in self.frames.items()},
        }
        combined_frames = []

        def record_frame(name, index, image, valid):
            if (self.quality is not None or patch_selection is not None) and name == 'fluorescence' and valid.any():
                combined_frames.append(index + 1)

        with TemporaryDirectory(dir=destination.parent) as temporary:
            staged = Path(temporary) / destination.name
            staged.mkdir()
            if corrected_video:
                with self.corrected_video_writers(staged, correction) as (write_frame, video_info):
                    def record_and_write(name, index, image, valid):
                        record_frame(name, index, image, valid)
                        write_frame(name, index, image, valid)

                    totals, counts = self.accumulate(self.edits, progress, on_frame=record_and_write,
                                                     frame_indices=selected)
                settings['corrected_videos'] = video_info
            else:
                totals, counts = self.accumulate(self.edits, progress, on_frame=record_frame,
                                                 frame_indices=selected)
            if not counts['confocal'].any():
                raise ValueError('No valid pixels to export. Accept a usable match or include the reference frame.')
            if correction is not None:
                totals, counts = dewarp_channels(totals, counts, correction.remap)
                np.savez_compressed(staged / 'eye_motion_repair.npz', source_rows=correction.source_rows,
                                    source_dx=correction.source_dx, supporting_frames=correction.support)
            previews = {}
            for name in totals:
                prefix = f'{name}_' if self.fluorescence_path else ''
                average = finish_average(totals[name], counts[name]).astype(np.float32)
                tifffile.imwrite(staged / f'{prefix}average.tif', average)
                tifffile.imwrite(staged / f'{prefix}coverage.tif', counts[name])
                preview, limits = average_preview(average)
                filename = f'{prefix}average_preview.png'
                Image.fromarray(preview).save(staged / filename)
                previews[name] = {'file': filename, 'bit_depth': 8, 'display_limits': limits}
                if name == 'fluorescence':
                    background_removed = display_detail(average)
                    detail_tiff = 'fluorescence_background_removed.tif'
                    detail_png = 'fluorescence_background_removed_preview.png'
                    tifffile.imwrite(staged / detail_tiff, background_removed)
                    detail_preview, detail_limits = average_preview(background_removed)
                    Image.fromarray(detail_preview).save(staged / detail_png)
                    settings['fluorescence_background_removal'] = {
                        'source': f'{prefix}average.tif',
                        'image': detail_tiff,
                        'preview': detail_png,
                        'preview_display_limits': detail_limits,
                        'gaussian_sigma_pixels': DETAIL_BACKGROUND_SIGMA,
                        'subtraction_fraction': DETAIL_BACKGROUND_FRACTION,
                    }
            settings['average_previews'] = previews
            if self.quality is not None or patch_selection is not None:
                settings['quality'] = dict(self.quality or {}, combined_frames=combined_frames)
                if patch_selection is not None:
                    settings['quality']['rpe_patch_selection'] = {
                        'group': patch_selection.label,
                        'bounds_xyxy_zero_based_half_open': patch_selection.bounds,
                        'selected_frames': sorted(index + 1 for index in selected),
                    }
                if self.patch_refiner is not None:
                    grids = {str(index + 1): frame.patch_grid for index, frame in self.frames.items()
                             if frame.patch_grid is not None}
                    np.savez_compressed(staged / 'patch_grids.npz', rows=self.patch_refiner.rows,
                                        columns=self.patch_refiner.columns, **grids)
                    settings['quality']['patch_grids_file'] = 'patch_grids.npz'
                    settings['quality']['patch_grid_values'] = ['weighted input Y offset', 'weighted input X offset',
                                                                'match weight']
            (staged / 'registration.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
            publish_staged_directory(staged, destination)
        return destination


@dataclass
class QualityCandidate:
    name: str
    review: Review
    reference_frames: list
    averages: QualityAverages | None = None
    score: dict | None = None
    preview_edits: dict | None = None
    confocal_average: FrameAverage | None = None
    confocal_edits: dict | None = None
    patch_selection: RpePatchFrameSelection | None = None
    spectral_bands: dict[str, list[SpectralBand]] = field(default_factory=dict)


def collect_quality_averages(reviews, progress, *, frame_indices=None):
    first = reviews[0]
    results = [QualityAverages(review.reference.shape, review.quality_partitions or {}) for review in reviews]
    edits = [{index: shifts.copy() for index, shifts in review.edits.items()} for review in reviews]
    if frame_indices is not None:
        frame_indices = frozenset(frame_indices)
    with closing(first.recording_frames(first.fluorescence_path, first.first, first.count)) as frames:
        for index, image in frames:
            progress(f'Comparing fluorescence · frame {index + 1} of {first.first + first.count}')
            if frame_indices is not None and index not in frame_indices:
                continue
            for review, result, shifts in zip(reviews, results, edits):
                if index in review.frames:
                    aligned, valid = review.render(index, image, shifts)
                    result.add(index, aligned, valid)
    return results


def collect_confocal_average(review, edits, progress, *, frame_indices=None):
    frames = []

    def record_frame(name, index, image, valid):
        if valid.any():
            frames.append(index + 1)

    totals, counts = review.accumulate(edits, progress, on_frame=record_frame, channel='confocal',
                                       frame_indices=frame_indices)
    return FrameAverage(totals['confocal'], counts['confocal'], frames)


def analyse_quality(path, partner, first, count, cluster, rejected, progress, reject_saccades=True,
                    backend='cpu', *, include_averaged=False, include_short=False,
                    local_strip_ncc=DEFAULT_LOCAL_STRIP_NCC, include_local=True):
    standard = StripOptions(32, 16, 24, DEFAULT_LOCAL_STRIP_NCC, reject_saccades)
    local_options = replace(standard, min_correlation=local_strip_ncc)
    members = set(cluster.members if cluster is not None else range(first, first + count)) - set(rejected)
    order = sorted(members)
    if not order:
        raise ValueError('There are no eligible frames in this range.')
    _, shape = video_info(path)
    pilot_limit = max(4, min(180, (128 * 1024 ** 2) // (4 * np.prod(shape))))
    pilot = {order[i] for i in np.linspace(0, len(order) - 1, min(len(order), pilot_limit), dtype=int)}
    if cluster is not None:
        pilot.add(cluster.reference)
    samples, fingerprints, duplicates = {}, {}, set()
    with closing(video_frames(path, first, count)) as frames:
        for index, image in frames:
            progress(f'Screening confocal · frame {index + 1} of {first + count}')
            if index not in members:
                continue
            key = hashlib.blake2b(np.ascontiguousarray(image), digest_size=16).digest()
            if key in fingerprints:
                previous = fingerprints[key]
                if cluster is None or index != cluster.reference:
                    duplicates.add(index)
                    continue
                duplicates.add(previous)
                samples.pop(previous, None)
            fingerprints[key] = index
            if index in pilot:
                samples[index] = image.astype(np.float32)
    seed_index = cluster.reference if cluster is not None else None
    correction = None
    if (path.suffix.lower() != '.avi' and partner.suffix.lower() != '.avi' and
            all('corrected' not in source.stem.lower() for source in (path, partner))):
        correction = fit_interleave_correction(list(samples.values()))
        if correction is not None:
            samples = {index: correction(image) for index, image in samples.items()}
    if seed_index is None:
        clusters, _ = select_reference_clusters(samples.items(), progress, minimum_members=3)
        seed_index = choose_quality_seed(samples, clusters, progress)
    seed = samples[seed_index]
    usable = members - duplicates
    partitions = split_frames(usable - {seed_index})
    excluded = set(rejected) | duplicates
    candidates = []

    translation = partial(BatchTranslation, backend=backend)

    def register(name, reference, reference_frames, options, patches=False, detail=False, coarse=None,
                 compare=True):
        review = Review(path, seed_index, first, count, options,
                        lambda status: progress(f'{name} · {status}'), fluorescence_path=partner,
                        cluster=cluster, rejected_frames=excluded, translation_factory=translation,
                        preprocess=correction, reference_image=reference, refine_patches=patches, detail_matching=detail,
                        quality_saccades=reject_saccades, backend=backend, coarse_frames=coarse)
        review.quality_partitions = partitions
        if compare:
            candidates.append(QualityCandidate(name, review, reference_frames, preview_edits={}))
        return review

    full = register('Full-frame translation', seed, [seed_index], None)
    single = register('Single-reference strips', seed, [seed_index], standard, coarse=full.frames)
    if include_averaged or include_short or include_local:
        progress('Building averaged confocal reference')
        template, template_frames = averaged_reference(
            seed, seed_index, ((i, image) for i, image in samples.items() if i in single.frames), single.render)
        label = 'Averaged-reference strips' if include_averaged else 'Aligning confocal for the local 2D reference'
        baseline = register(label, template, template_frames, standard, compare=include_averaged)
    if include_short or include_local:
        dense = template.copy()
        dense_frames = set(template_frames)
        total = np.zeros(seed.shape, dtype=np.float64)
        support = np.zeros(seed.shape, dtype=np.uint32)
        with closing(baseline.recording_frames(path, first, count)) as frames:
            for index, image in frames:
                progress(f'Refining confocal reference · frame {index + 1} of {first + count}')
                if index == seed_index or index not in baseline.frames:
                    continue
                aligned, mask = baseline.render(index, image)
                if mask.mean() >= .45:
                    total[mask] += aligned[mask]
                    support += mask
                    dense_frames.add(index)
        enough = support >= 3
        weight = np.minimum(1., support[enough] / max(10, len(usable) * .2))
        dense[enough] = (1. - weight) * template[enough] + weight * total[enough] / support[enough]
        dense_frames = sorted(dense_frames)
        coarse = None
        if include_short:
            short = StripOptions(24, 12, 22, .29, reject_saccades)
            shorter = register('Shorter detail strips', dense, dense_frames, short, detail=True)
            coarse = shorter.frames
        if include_local:
            register('Strips + local 2D patches', dense, dense_frames, local_options, patches=True, coarse=coarse)
    averages = collect_quality_averages([candidate.review for candidate in candidates], progress)
    scores = compare_averages(averages)
    measured = [i for i, report in enumerate(scores) if report['score'] is not None]
    if measured:
        highest = max(scores[i]['score'] for i in measured)
        selected = next(i for i in measured if scores[i]['score'] >= highest - .004)
    else:
        selected = max(range(len(candidates)),
                       key=lambda i: (np.median(averages[i].combined.coverage), scores[i]['frames']))
    if not averages[selected].combined.frames:
        raise ValueError('No fluorescence pixels had usable registration coverage.')
    reports = {candidate.name: score for candidate, score in zip(candidates, scores)}
    for candidate, average, score in zip(candidates, averages, scores):
        candidate.averages, candidate.score = average, score
        candidate.review.quality = {'method': candidate.name, 'recommended': candidates[selected].name,
                                    'optional_methods': {'include_averaged': include_averaged,
                                                         'include_short': include_short,
                                                         'local_strip_ncc': local_strip_ncc},
                                    'validated': bool(measured), 'comparison': reports,
                                    'reference_frames': [i + 1 for i in candidate.reference_frames],
                                    'interleave_correction': asdict(correction) if correction is not None else None,
                                    'split_seed_excluded': seed_index + 1,
                                    'duplicate_confocal_frames_excluded': sorted(i + 1 for i in duplicates)}
    return candidates, selected


class LiveAverages:
    """Keep sums and coverage, replacing only the contributions of edited frames."""

    def __init__(self, review):
        self.review = review
        self.edits = {}
        self.totals = self.counts = None
        self.baseline = {}
        self.baseline_counts = {}
        self.dewarped_counts = None
        self.contributing = {name: set() for name, _ in review.sources()}
        self.calibration = None
        self.last_index = None
        self.last_images = {}

    def update(self, edits):
        if self.totals is None:
            def record(name, index, image, valid):
                if valid.any():
                    self.contributing[name].add(index + 1)

            self.totals, self.counts = self.review.accumulate({}, lambda _: None, on_frame=record)
            self.baseline_counts = {name: count.copy() for name, count in self.counts.items()}
            self.baseline = {name: finish_average(total, self.counts[name]) for name, total in self.totals.items()}
        changed = [index for index in self.edits.keys() | edits.keys()
                   if self.edits.get(index, {}) != edits.get(index, {})]
        for index in changed:
            if index != self.last_index:
                self.last_images = {name: self.review.read_frame(path, index) for name, path in self.review.sources()}
                self.last_index = index
            for name, image in self.last_images.items():
                old, old_valid = self.review.render(index, image, self.edits)
                new, new_valid = self.review.render(index, image, edits)
                self.totals[name] -= np.where(old_valid, old, 0)
                self.totals[name] += np.where(new_valid, new, 0)
                self.counts[name] -= old_valid
                self.counts[name] += new_valid
                if new_valid.any():
                    self.contributing[name].add(index + 1)
                else:
                    self.contributing[name].discard(index + 1)
        self.edits = edits
        if not any(edits.values()):
            return self.baseline.copy()
        return {name: finish_average(values, self.counts[name]) for name, values in self.totals.items()}

    def quality_candidate(self):
        review = self.review
        averages = QualityAverages(review.reference.shape, {})

        def average(channel):
            return FrameAverage(self.totals[channel].copy(), self.counts[channel].copy(),
                                sorted(self.contributing[channel]))

        if review.fluorescence_path is not None:
            averages.combined = average('fluorescence')
        edits = self.edits
        name = 'Strip registration' if review.strip_mode else 'Full-frame translation'
        return QualityCandidate(name, review, [review.reference_index], averages, {'score': None},
                                preview_edits=edits, confocal_average=average('confocal'), confocal_edits=edits)


class StripReviewApp:
    def __init__(self, root):
        self.root = root
        self.path = self.fluorescence_path = self.review = self.image = None
        self.frame_count = 0
        self.reference_clusters = []
        self.detected_clusters = []
        self.reviewing_candidates = False
        self.rejected_candidates = set()
        self.cluster_reviews = {}
        self.cluster_results = {}
        self.gallery_buttons = []
        self.gallery_progress = {}
        self.cluster_range = None
        self.rejected_references = []
        self.reference_value = tk.StringVar(root)
        self.reference_preview_active = False
        self.reference_preview_job = None
        self.reference_reader = PreviewReader()
        self.reject_saccades = tk.BooleanVar(root, value=True)
        self.show_averages = tk.BooleanVar(root)
        self.average_popup = None
        self.average_before = False
        self.show_dewarp = tk.BooleanVar(root)
        self.warp_montage_references = tk.BooleanVar(root, value=False)
        self.repair_calibration = None
        self.dewarped_averages = None
        self.show_overlay = tk.BooleanVar(root)
        self.overlay_color = tk.StringVar(root, value=next(iter(OVERLAY_COLORS)))
        self.show_strip_overlay = tk.BooleanVar(root)
        self.strip_popup = None
        self.strip_drag = None
        self.average_cache = None
        self.average_images = {}
        self.average_pending = False
        self.average_job = None
        self.average_error = ''
        self.quality_candidates = []
        self.quality_recommended = None
        self.quality_cluster_previews = {}
        self.compute = tk.StringVar(root, value='Auto')
        self.busy = False
        self.events = queue.Queue()
        apply_theme(root)
        TkinterDnD.require(root)
        root.title('AOSLO Registration Review')
        width = min(1560, root.winfo_screenwidth() - 40)
        height = min(960, root.winfo_screenheight() - 100)
        root.geometry(f'{width}x{height}')
        root.minsize(1000, 680)
        root.update_idletasks()
        dark_title_bar(root)

        header = ttk.Frame(root, padding=(16, 10))
        header.pack(fill='x')
        ttk.Label(header, text='AOSLO Registration Review', style='Heading.TLabel').pack(side='left')
        self.open_button = ttk.Button(header, text='Open recording folder', command=self.open_folder)
        self.open_button.pack(side='right')
        compute_panel = ttk.Frame(header)
        compute_panel.pack(side='right', padx=10)
        ttk.Label(compute_panel, text='Compute').pack(side='left', padx=(0, 5))
        self.compute_box = ttk.Combobox(compute_panel, textvariable=self.compute,
                                       values=('Auto', 'GPU', 'CPU'), state='readonly', width=6)
        self.compute_box.pack(side='left')

        settings_panel = ttk.Frame(root, padding=(14, 0, 14, 4))
        settings_panel.pack(fill='x')
        settings_panel.columnconfigure(0, weight=1, minsize=280)
        settings_panel.columnconfigure(1, weight=2, minsize=660)
        style = ttk.Style(root)
        style.configure('Setup.TButton', padding=(8, 5))
        style.configure('Setup.Primary.TButton', padding=(8, 5))
        style.configure('Reject.Setup.TButton', background='#a52d38', foreground='#ffffff')
        style.map('Reject.Setup.TButton', background=[('disabled', '#3c2629'), ('pressed', '#85252e'),
                                                       ('active', '#c13d48')])
        self.channel_font = Font(root=root, font=style.lookup('TLabel', 'font'))

        files = ttk.LabelFrame(settings_panel, text='Input channels · drop AVI or TIFF stacks', padding=(8, 4))
        files.grid(row=0, column=0, sticky='nsew', padx=(0, 8))
        files.columnconfigure(1, weight=1)
        self.channel_labels = []
        self.channel_buttons = []
        for row, channel in enumerate(('Confocal', 'Fluorescence')):
            name = ttk.Label(files, text=channel, width=12)
            name.grid(row=row, column=0, sticky='ew')
            label = ttk.Label(files, text='Drop file or browse', width=1, style='Muted.TLabel')
            label.bind('<Configure>', lambda event, i=row: self.fit_channel_filename(i))
            label.grid(row=row, column=1, sticky='ew')
            button = ttk.Button(files, text='Browse', style='Setup.TButton', width=0, command=lambda i=row: self.browse_channel(i))
            button.grid(row=row, column=2, sticky='e', padx=(6, 0))
            for widget in (name, label, button):
                widget.drop_target_register(DND_FILES)
                widget.dnd_bind('<<Drop>>', lambda event, i=row: self.drop_channels(event, i))
            self.channel_labels.append(label)
            self.channel_buttons.append(button)
        self.clear_button = ttk.Button(files, text='Clear', style='Setup.TButton', width=0, command=lambda: self.load_inputs(self.path, None))
        self.clear_button.grid(row=2, column=2, sticky='e', padx=(6, 0), pady=(5, 0))

        parameters = ttk.LabelFrame(settings_panel, text='Registration', padding=(8, 4))
        parameters.grid(row=0, column=1, sticky='nsew')
        setup = ttk.Frame(parameters)
        setup.pack(fill='x')
        ttk.Label(setup, text='Mode').pack(side='left')
        self.mode = ttk.Combobox(setup, values=('Strip registration', 'Full-frame translation'),
                                 state='readonly', width=23)
        self.mode.current(0)
        self.mode.pack(side='left', padx=(5, 8))
        self.mode.bind('<<ComboboxSelected>>', lambda event: self.update_buttons())
        self.settings = []
        strip_setup = ttk.Frame(parameters)
        strip_setup.pack(fill='x', pady=(4, 0))
        for label, initial, width in [('Reference', 1, 5), ('First frame', 1, 5), ('Frames', 1, 6),
                                      ('Strip height', 32, 4), ('Overlap', 16, 4), ('Search ± px', 16, 4),
                                      ('Flag NCC', 0.4, 5)]:
            target = setup if len(self.settings) < 3 else strip_setup
            ttk.Label(target, text=label).pack(side='left', padx=(0, 4))
            entry = ttk.Spinbox(target, from_=1, to=1, width=width) if target is setup else ttk.Entry(target, width=width)
            entry.insert(0, str(initial))
            entry.pack(side='left', padx=(0, 6))
            self.settings.append(entry)
        reference_control = self.settings[0]
        reference_control.configure(textvariable=self.reference_value)
        self.reference_value.trace_add('write', self.queue_reference_preview)
        reference_control.bind('<MouseWheel>', self.scroll_reference)
        self.analyse_button = ttk.Button(setup, text='Analyse', style='Setup.Primary.TButton', width=0, command=self.analyse)
        self.analyse_button.pack(side='right')
        self.analysis_summary = ttk.Label(files, text='', style='Muted.TLabel')
        self.analysis_summary.grid(row=2, column=0, columnspan=2, sticky='w', pady=(7, 0))
        self.interleave_button = ttk.Button(files, text='Interleave Correction', style='Setup.TButton',
                                            command=self.correct_interleave, state='disabled')
        self.interleave_button.grid(row=3, column=0, columnspan=3, sticky='w', pady=(5, 0))
        self.suggest_button = ttk.Button(strip_setup, text='Suggest strip settings', style='Setup.TButton', width=0, command=self.suggest_settings)
        self.suggest_button.pack(side='left', padx=4)
        self.quality_button = ttk.Button(strip_setup, text='Auto Quality', style='Setup.Primary.TButton',
                                         width=0, command=self.run_quality)
        self.quality_button.pack(side='right')
        auto_setup = ttk.Frame(parameters)
        auto_setup.pack(fill='x', pady=(5, 0))
        self.auto_reference_button = ttk.Button(auto_setup, text='Find reference candidates', style='Setup.TButton', width=0, command=self.find_references)
        self.auto_reference_button.pack(side='left')
        ttk.Label(auto_setup, text='Min. frames').pack(side='left', padx=(10, 4))
        self.cluster_minimum = ttk.Spinbox(auto_setup, from_=1, to=999, width=4)
        self.cluster_minimum.insert(0, '3')
        self.cluster_minimum.pack(side='left')
        ttk.Label(auto_setup, text='Max. clusters (0: all)').pack(side='left', padx=(10, 4))
        self.cluster_maximum = ttk.Spinbox(auto_setup, from_=0, to=999, width=4, command=self.update_cluster_limit)
        self.cluster_maximum.insert(0, '0')
        self.cluster_maximum.pack(side='left')
        self.cluster_maximum.bind('<Return>', self.update_cluster_limit)
        self.cluster_maximum.bind('<FocusOut>', self.update_cluster_limit)
        self.saccade_toggle = ttk.Checkbutton(auto_setup, text='Reject saccade strips', variable=self.reject_saccades)
        self.saccade_toggle.pack(side='left', padx=8)
        self.cluster_limit = 0
        cluster_row = ttk.Frame(parameters)
        cluster_row.pack(fill='x', pady=(4, 0))
        self.restore_reference_button = ttk.Button(cluster_row, text='Undo rejection', style='Setup.TButton',
                                                   width=0, command=self.restore_reference)
        self.restore_reference_button.pack(side='right')
        self.reject_reference_button = ttk.Button(cluster_row, text='Reject reference', style='Reject.Setup.TButton',
                                                  width=0, command=self.reject_reference)
        self.reject_reference_button.pack(side='right', padx=4)
        self.quality_include_averaged = tk.BooleanVar(root)
        self.quality_include_short = tk.BooleanVar(root)
        self.quality_local_ncc = tk.DoubleVar(root, value=DEFAULT_LOCAL_STRIP_NCC)
        self.quality_options = ttk.Menubutton(cluster_row, text='Quality methods')
        optional_methods = tk.Menu(self.quality_options, tearoff=False, background='#252525',
                                   foreground='#ededed', activebackground='#315371', activeforeground='white')
        optional_methods.add_checkbutton(label='Averaged-reference strips', variable=self.quality_include_averaged)
        optional_methods.add_checkbutton(label='Shorter detail strips', variable=self.quality_include_short)
        optional_methods.add_separator()
        cutoffs = tk.Menu(optional_methods, tearoff=False, background='#252525', foreground='#ededed',
                          activebackground='#315371', activeforeground='white')
        for cutoff in (.25, .30, .35, .40, .45):
            cutoffs.add_radiobutton(label=f'{cutoff:.2f}', variable=self.quality_local_ncc, value=cutoff)
        optional_methods.add_cascade(label='Local 2D strip NCC', menu=cutoffs)
        self.quality_options.configure(menu=optional_methods)
        self.quality_options.pack(side='right', padx=(0, 4))
        self.cluster_choice = ttk.Combobox(cluster_row, values=('All frames · manual',),
                                          state='readonly', width=34)
        self.cluster_choice.current(0)
        self.cluster_choice.pack(side='left', padx=(0, 8))
        self.cluster_choice.bind('<<ComboboxSelected>>', self.select_reference_cluster)
        self.cluster_summary = ttk.Label(cluster_row, style='Muted.TLabel')
        self.cluster_summary.pack(side='left', fill='x', expand=True)
        self.analysis_progress = ttk.Progressbar(parameters, mode='determinate')

        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill='both', expand=True, padx=14, pady=(0, 7))
        self.review_tab = ttk.Frame(self.tabs)
        self.cluster_tab = ttk.Frame(self.tabs, padding=8)
        self.quality_tab = ttk.Frame(self.tabs, padding=8)
        self.tabs.add(self.review_tab, text='Frame review')
        self.tabs.add(self.cluster_tab, text='Clusters')
        self.tabs.add(self.quality_tab, text='Quality')
        self.create_cluster_gallery()
        self.create_quality_panel()
        self.tabs.bind('<<NotebookTabChanged>>', lambda event: self.quality_selection_changed()
                       if self.tabs.select() == str(self.quality_tab) else None)
        body = ttk.Frame(self.review_tab, padding=(8, 3))
        body.pack(fill='both', expand=True)
        sidebar = ttk.Frame(body, width=270)
        sidebar.pack(side='left', fill='y', padx=(0, 12))
        ttk.Label(sidebar, text='Review frames').pack(anchor='w')
        navigation = ttk.Frame(sidebar)
        navigation.pack(fill='x')
        self.previous_frame = ttk.Button(navigation, text='‹ Q', width=4, command=lambda: self.step_frame(-1))
        self.previous_frame.pack(side='left')
        self.frame_choice = ttk.Combobox(navigation, state='readonly', width=9)
        self.frame_choice.pack(side='left', fill='x', expand=True, padx=4)
        self.next_frame = ttk.Button(navigation, text='E ›', width=4, command=lambda: self.step_frame(1))
        self.next_frame.pack(side='right')
        self.frame_choice.bind('<<ComboboxSelected>>', self.select_frame)
        self.next_button = ttk.Button(sidebar, text='Next flag', command=self.next_flag)
        self.next_button.pack(fill='x', pady=6)
        self.manual_progress_label = ttk.Label(sidebar, style='Muted.TLabel', text='Review progress')
        self.manual_progress_label.pack(anchor='w')
        self.manual_progress_bar = ttk.Progressbar(sidebar, mode='determinate', maximum=1)
        self.manual_progress_bar.pack(fill='x', pady=(2, 6))
        self.frame_reviewed = tk.BooleanVar(root)
        self.mark_reviewed_button = ttk.Checkbutton(sidebar, text='Mark this frame reviewed',
                                                     variable=self.frame_reviewed, command=self.mark_frame_reviewed)
        self.mark_reviewed_button.pack(anchor='w', pady=(0, 5))
        self.table = ttk.Treeview(sidebar, columns=('rows', 'ncc', 'status'), show='headings',
                                  selectmode='browse', height=12)
        for key, title, width in [('rows', 'Rows', 67), ('ncc', 'NCC', 46), ('status', 'Status', 150)]:
            self.table.heading(key, text=title)
            self.table.column(key, width=width, stretch=False)
        self.table.tag_configure('flag', foreground='#ffbc70')
        scroll = ttk.Scrollbar(sidebar, command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y', pady=(47, 0))
        self.table.pack(fill='y', expand=True)
        self.table.bind('<<TreeviewSelect>>', lambda event: self.draw())
        for key, dx, dy in [('Left', -1, 0), ('Right', 1, 0), ('Up', 0, -1), ('Down', 0, 1)]:
            self.table.bind(f'<{key}>', lambda event, x=dx, y=dy: self.nudge(x, y))
            self.table.bind(f'<Shift-{key}>', lambda event, x=dx, y=dy: self.nudge(x / 4, y / 4))

        main = ttk.Frame(body)
        main.pack(side='left', fill='both', expand=True)
        self.figure = Figure(layout='constrained')
        self.canvas = FigureCanvasTkAgg(self.figure, main)
        self.canvas.get_tk_widget().bind('<MouseWheel>', self.scroll_preview)
        self.canvas.mpl_connect('button_press_event', self.select_strip_from_image)
        controls = ttk.Frame(main)
        controls.pack(fill='x')
        self.edit_buttons = []
        for label, command in [('←', lambda: self.nudge(-1)),
                               ('→', lambda: self.nudge(1)),
                               ('↑', lambda: self.nudge(0, -1)),
                               ('↓', lambda: self.nudge(0, 1)),
                               ('Accept (A)', self.accept), ('Exclude (D)', lambda: self.edit(None, advance=True)),
                               ('Reset', self.reset)]:
            button = ttk.Button(controls, text=label, command=command, width=3 if len(label) == 1 else 11)
            button.pack(side='left', padx=(0, 4))
            self.edit_buttons.append(button)
        self.bind_review_shortcuts(root)
        ttk.Label(main, text='Arrow keys: 1 px · Shift + arrow: ¼ px',
                  style='Muted.TLabel').pack(anchor='w', pady=(4, 0))
        overlays = ttk.Frame(main)
        overlays.pack(fill='x', pady=(4, 0))
        self.overlay_toggle = ttk.Checkbutton(overlays, text='Confocal overlay (O)', variable=self.show_overlay,
                                              command=self.draw)
        self.overlay_toggle.pack(side='left')
        self.landmark_button = ttk.Button(overlays, text='Edit frame landmarks…', command=self.open_landmarks,
                                         style='Primary.TButton')
        self.landmark_button.pack(side='right')
        self.strip_overlay_toggle = ttk.Checkbutton(overlays, text='Strip overlay (S)',
                                                    variable=self.show_strip_overlay, command=self.draw)
        self.strip_overlay_toggle.pack(side='left', padx=12)
        self.overlay_color_picker(overlays, self.draw).pack(side='left')
        for key, button in [('o', self.overlay_toggle), ('s', self.strip_overlay_toggle)]:
            for character in (key, key.upper()):
                root.bind(f'<KeyPress-{character}>', lambda event, toggle=button: self.toggle_overlay(toggle))
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        footer = ttk.Frame(root, padding=(14, 5))
        footer.pack(fill='x', before=self.tabs)
        self.status = ttk.Label(footer, text='Open the folder containing the confocal and fluorescence recordings.')
        self.export_button = ttk.Button(footer, text='Export averages + AVIs', style='Primary.TButton', command=self.export)
        self.export_button.pack(side='right')
        self.average_toggle = ttk.Checkbutton(footer, text='Show final averages', variable=self.show_averages,
                                              command=self.toggle_averages)
        self.average_toggle.pack(side='right', padx=8)
        self.dewarp_toggle = ttk.Checkbutton(footer, text='Eye motion repair', variable=self.show_dewarp,
                                             command=self.toggle_dewarp)
        self.dewarp_toggle.pack(side='right', padx=6)
        self.montage_button = ttk.Button(header, text='Build cluster montage…', command=self.build_montage)
        self.montage_button.pack(side='right', padx=6)
        self.montage_warp_toggle = ttk.Checkbutton(footer, text='Warp montage references',
                                                  variable=self.warp_montage_references)
        self.montage_warp_toggle.pack(side='right', padx=6)
        self.status.pack(side='left', fill='x', expand=True)
        self.draw()
        root.after(75, self.poll)
        root.protocol('WM_DELETE_WINDOW', self.close)

    def close(self):
        self.close_average_popup()
        self.hide_strip_popup()
        self.reference_reader.close()
        self.root.destroy()

    def open_folder(self):
        chosen = filedialog.askdirectory(initialdir=self.path.parent if self.path else None)
        if chosen:
            self.load_folder(Path(chosen))

    def load_folder(self, folder):
        try:
            pairs = find_channel_pairs(folder)
            if not pairs and (folder / 'avi').is_dir():
                pairs = find_channel_pairs(folder / 'avi')
        except OSError as error:
            messagebox.showerror('Open folder', str(error))
            return
        avi_pairs = [pair for pair in pairs if pair[0].suffix.lower() == '.avi' and pair[1] is not None]
        if avi_pairs:
            pairs = avi_pairs
        if len(pairs) == 1:
            self.load_inputs(*pairs[0])
        else:
            self.browse_channel(0, folder)

    def drop_channels(self, event, channel):
        paths = [Path(value) for value in self.root.tk.splitlist(event.data)]
        if self.busy or not 1 <= len(paths) <= 2 or any(p.suffix.lower() not in RECORDING_FORMATS for p in paths):
            return REFUSE_DROP
        if len(paths) == 2:
            pairs = dict(find_channel_pairs(paths[0].parent))
            confocal = next((p for p in paths if pairs.get(p) in paths), paths[channel])
            partner = next(p for p in paths if p != confocal) if paths[0] != paths[1] else confocal
            self.load_inputs(confocal, partner)
        else:
            self.assign_channel(paths[0], channel)
        return COPY

    def assign_channel(self, path, channel):
        pairs = find_channel_pairs(path.parent)
        if channel == 0:
            self.load_inputs(path, dict(pairs).get(path))
        else:
            primary = self.path or next((p for p, partner in pairs if partner == path), None)
            if primary is None:
                messagebox.showerror('Input channels', 'Drop the confocal recording first.')
                return
            self.load_inputs(primary, path)

    def browse_channel(self, channel, folder=None):
        chosen = filedialog.askopenfilename(
            title='Select confocal recording' if channel == 0 else 'Select fluorescence recording',
            initialdir=folder or (self.path.parent if self.path else None),
            filetypes=[('AOSLO recordings', '*.avi *.tif *.tiff'), ('AVI video', '*.avi'), ('TIFF stacks', '*.tif *.tiff')])
        if not chosen:
            return
        self.assign_channel(Path(chosen), channel)

    def fit_channel_filename(self, channel):
        label = self.channel_labels[channel]
        path = self.path if channel == 0 else self.fluorescence_path
        name = path.name if path else 'Drop file or browse'
        font = self.channel_font
        available = label.winfo_width() - 4
        if font.measure(name) > available:
            # Keep both the acquisition prefix and the channel/AVI suffix.
            for kept in range(len(name) - 1, 0, -1):
                prefix = kept // 2
                shortened = f'{name[:prefix]}…{name[-(kept - prefix):]}'
                if font.measure(shortened) <= available:
                    name = shortened
                    break
            else:
                name = '…'
        label.configure(text=name)

    def watch_corrected_avi_exports(self, *, load_existing):
        current = read_corrected_avi_export(LATEST_CORRECTED_AVIS)
        self.last_avi_export = current.export_id if current and not load_existing else None
        self.check_corrected_avi_export()

    def check_corrected_avi_export(self):
        try:
            if self.busy:
                return
            incoming = read_corrected_avi_export(LATEST_CORRECTED_AVIS)
            if incoming is None or incoming.export_id == self.last_avi_export:
                return
            self.last_avi_export = incoming.export_id
            reviews = [self.review, *self.cluster_reviews.values(), *(c.review for c in self.quality_candidates)]
            if any(review is not None and (any(review.edits.values()) or review.reviewed_frames) for review in reviews):
                if not messagebox.askokcancel('Corrected AVIs ready', 'Load the new AVI pair and replace the current review?',
                                              parent=self.root):
                    return
            if self.load_inputs(incoming.confocal, incoming.fluorescence, reference=incoming.reference,
                                expected_count=incoming.count):
                self.status.configure(text=f'Loaded corrected AVI pair · {incoming.count} frames · '
                                           f'Reference {incoming.reference}')
        finally:
            self.root.after(1000, self.check_corrected_avi_export)

    def load_inputs(self, confocal, fluorescence, *, reference=None, expected_count=None):
        try:
            if fluorescence == confocal:
                raise ValueError('Select two different files for the channel pair.')
            count, shape = video_info(confocal)
            if fluorescence and video_info(fluorescence) != (count, shape):
                raise ValueError('Paired recordings must have the same frame count and dimensions.')
            if expected_count is not None and count != expected_count:
                raise ValueError(f'The AVI export reported {expected_count} frames, but the recordings contain {count}.')
        except (ValueError, OSError) as error:
            messagebox.showerror('Input channels', str(error))
            return False
        keep_range = confocal == self.path and expected_count is None
        if not keep_range or fluorescence != self.fluorescence_path:
            self.cluster_reviews.clear()
            self.cluster_results.clear()
            self.quality_cluster_previews.clear()
        self.show_quality_results([], None)
        self.path, self.fluorescence_path = confocal, fluorescence
        self.frame_count = count
        if not keep_range:
            self.repair_calibration = None
            self.reference_clusters = []
            self.detected_clusters = []
            self.reviewing_candidates = False
            self.rejected_candidates.clear()
            self.cluster_range = None
            self.rejected_references = []
            self.cluster_choice.configure(values=('All frames · manual',))
            self.cluster_choice.current(0)
            self.cluster_summary.configure(text='')
        self.close_average_popup()
        self.reference_reader.close()
        self.review = self.image = self.average_cache = None
        self.average_images = {}
        for channel in range(2):
            self.fit_channel_filename(channel)
        for entry, value in zip(self.settings, [reference or 1, 1, count]):
            entry.configure(to=count)
            if not keep_range:
                entry.delete(0, 'end')
                entry.insert(0, str(value))
        self.frame_choice.set('')
        self.frame_choice.configure(values=[])
        self.analysis_summary.configure(text=f'{count} frames available')
        self.refresh_table()
        self.preview_reference()
        self.refresh_gallery()
        return True

    def can_correct_interleave(self):
        return self.path is not None and self.fluorescence_path is not None and not any(
            is_corrected(path) for path in (self.path, self.fluorescence_path))

    def correct_interleave(self):
        if self.busy or not self.can_correct_interleave():
            return
        confocal, fluorescence = self.path, self.fluorescence_path
        reference, *frame_range = [field.get() for field in self.settings[:3]]

        def complete(result):
            if result is None:
                self.status.configure(text='Interleave correction found no reliable improvement on this pair.')
                return
            index = int(reference) if reference.isdecimal() else 1
            index = max(1, min(index, result.count))
            if self.load_inputs(*result.pair, reference=index, expected_count=result.count):
                for field, value in zip(self.settings[1:3], frame_range, strict=True):
                    field.delete(0, 'end')
                    field.insert(0, value)
                self.status.configure(text=f'Corrected pair loaded · {result.count} frames · '
                                           f'Row alignment {result.before:.2f} → {result.after:.2f}')

        last = self.frame_count - 1
        maps = 1 + (last + FIT_INTERVAL - 1) // FIT_INTERVAL
        self.run(lambda progress: correct_interleave_pair(confocal, fluorescence, progress), complete,
                 steps=1 + maps + self.frame_count)

    def scroll_preview(self, event):
        if self.reference_preview_active:
            return self.scroll_reference(event)

    def scroll_reference(self, event):
        if not self.busy and self.path and event.delta:
            try:
                current = int(self.reference_value.get())
            except ValueError:
                current = 1
            steps = max(1, abs(event.delta) // 120)
            target = current + (steps if event.delta > 0 else -steps)
            self.reference_value.set(str(max(1, min(self.frame_count, target))))
        return 'break'

    def queue_reference_preview(self, *_):
        if self.reference_preview_job is not None:
            self.root.after_cancel(self.reference_preview_job)
        self.reference_preview_job = self.root.after(45, self.preview_reference)

    def preview_reference(self):
        if self.reference_preview_job is not None:
            self.root.after_cancel(self.reference_preview_job)
            self.reference_preview_job = None
        if self.busy or self.path is None:
            return
        try:
            index = int(self.reference_value.get()) - 1
        except ValueError:
            return
        if not 0 <= index < self.frame_count:
            return
        try:
            image = self.reference_reader.get(self.path, index)
        except ValueError as error:
            self.status.configure(text=str(error))
            return
        self.reference_preview_active = True
        self.hide_strip_popup()
        self.update_buttons()
        self.figure.clear()
        note = ' · rejected' if index in self.rejected_references else ''
        self.show_image(self.figure.subplots(), image, f'Confocal · reference frame {index + 1}{note}')
        theme_figure(self.figure)
        self.canvas.draw_idle()
        if self.reviewing_candidates:
            self.status.configure(text='Inspect or reject candidates in the Clusters tab.')
        elif self.cluster_choice.current() > 0:
            self.status.configure(text='Analyse registers only the selected cluster. Choose All frames for manual review.')
        elif self.fluorescence_path is not None:
            self.status.configure(text='Select Auto Quality to compare methods, or choose a reference and select Analyse.')
        else:
            self.status.configure(text='Scroll to choose a reference, or use Find reference candidates.')

    def create_quality_panel(self):
        self.quality_intro = ttk.Label(self.quality_tab,
                                      text='Load paired channels and select Auto Quality to compare methods.',
                                      style='Muted.TLabel')
        self.quality_intro.pack(anchor='w', pady=(0, 5))
        body = ttk.Frame(self.quality_tab)
        self.quality_table = ttk.Treeview(body, show='headings', selectmode='browse', height=5,
                                         columns=('method', 'frames', 'score'))
        for key, title, width in [('method', 'Registration', 204), ('frames', 'Frames', 62),
                                  ('score', 'Score', 57)]:
            self.quality_table.heading(key, text=title)
            self.quality_table.column(key, width=width, stretch=key == 'method',
                                      anchor='w' if key == 'method' else 'center')
        self.quality_table.tag_configure('recommended', foreground='#92caff')
        self.quality_table.pack(side='left', fill='y', padx=(0, 8))
        self.quality_table.bind('<<TreeviewSelect>>', self.quality_selection_changed)
        actions = ttk.Frame(self.quality_tab)
        actions.pack(fill='x', pady=5)
        self.quality_review_button = ttk.Button(actions, text='Review registered frames', style='Primary.TButton',
                                                command=self.open_quality_candidate)
        self.quality_review_button.pack(side='left')
        self.quality_refresh = ttk.Button(actions, text='Refresh after edits', command=self.refresh_quality)
        self.quality_refresh.pack(side='left', padx=6)
        self.quality_export = ttk.Button(actions, text='Export averages + AVIs',
                                         command=self.export_quality_candidate)
        self.quality_export.pack(side='right')
        self.quality_channel = ttk.Combobox(actions, values=('Fluorescence', 'Confocal'), state='readonly', width=13)
        self.quality_channel.current(0)
        self.quality_channel.pack(side='left', padx=4)
        self.quality_channel.bind('<<ComboboxSelected>>', self.quality_selection_changed)
        self.quality_detail = tk.BooleanVar(self.root)
        self.quality_detail_toggle = ttk.Checkbutton(actions, text='Display detail', variable=self.quality_detail,
                                                     command=self.draw_quality)
        self.quality_detail_toggle.pack(side='left', padx=4)
        self.quality_patch_selectors = []
        self.quality_image_axes = ()
        self.quality_patch_button = ttk.Button(actions, text='Test RPE patch', command=self.toggle_rpe_patch)
        self.quality_patch_button.pack(side='left', padx=4)
        summary = ttk.Frame(self.quality_tab)
        summary.pack(fill='x', pady=(0, 4))
        self.quality_spectrum_button = ttk.Button(summary, text='Spectrum', command=self.open_quality_spectrum)
        self.quality_spectrum_button.pack(side='right')
        self.quality_reset_patch = ttk.Button(summary, text='Restore original frame set',
                                              command=self.reset_quality_patch_frames)
        self.quality_summary = ttk.Label(summary, style='Muted.TLabel')
        self.quality_summary.pack(side='left', fill='x', expand=True)
        self.quality_spectrum = None
        body.pack(fill='both', expand=True)
        self.quality_figure = Figure(layout='constrained')
        self.quality_canvas = FigureCanvasTkAgg(self.quality_figure, body)
        self.quality_canvas.get_tk_widget().pack(side='left', fill='both', expand=True)

    def quality_method_options(self):
        return {'include_averaged': self.quality_include_averaged.get(),
                'include_short': self.quality_include_short.get(),
                'local_strip_ncc': self.quality_local_ncc.get()}

    def run_quality(self):
        try:
            first, count = [int(entry.get()) for entry in self.settings[1:3]]
            if min(first, count) < 1 or first + count - 1 > self.frame_count:
                raise ValueError(f'Choose a frame range within 1–{self.frame_count}.')
            choice = self.cluster_choice.current()
            cluster = self.reference_clusters[choice - 1] if choice > 0 else None
            if cluster is not None and self.reviewing_candidates:
                self.tabs.select(self.cluster_tab)
                self.status.configure(text='Approve the remaining reference candidates before analysing a cluster.')
                return
            if cluster is not None and (first, count) != self.cluster_range:
                raise ValueError('The frame range changed. Find reference candidates again or choose All frames.')
        except ValueError as error:
            messagebox.showerror('Auto Quality', str(error), parent=self.root)
            return
        path, partner = self.path, self.fluorescence_path
        rejected = tuple(self.rejected_references)
        reject_saccades = self.reject_saccades.get()
        compute = self.compute.get().lower()
        optional_methods = self.quality_method_options()
        passes = 4 + int(optional_methods['include_short'])
        previous = self.cluster_reviews.get(cluster.signature) if cluster is not None else None
        save_cluster = cluster is not None and not (previous and (any(previous.edits.values()) or previous.reviewed_frames))
        calibration = self.repair_calibration
        self.tabs.select(self.quality_tab)

        def complete(result):
            preview, cached = result
            if cached is not None:
                key = cluster.signature
                self.cluster_reviews[key] = cached[0].review
                self.cluster_results[key] = cached
                self.quality_cluster_previews[key] = preview
                self.refresh_gallery()
            self.show_quality_results(*preview)
            self.update_buttons()
            self.status.configure(text='Compare the methods, then review or export the selected result.')

        def work(progress):
            preview = run_with_backend(compute, progress, lambda backend: analyse_quality(
                path, partner, first - 1, count, cluster, rejected, progress, reject_saccades,
                backend=backend, **optional_methods))
            candidates, selected = preview
            cached = self.build_cluster_average(candidates[selected].review, {}, calibration) if save_cluster else None
            return preview, cached

        self.run(work, complete,
                 steps=(3 * count + passes * count + 2 * min(count, 180) + 1 if cluster is None
                        else 3 * count + passes * len(cluster.members) + 1))

    def show_quality_results(self, candidates, recommended):
        self.quality_candidates, self.quality_recommended = candidates, recommended
        self.quality_table.delete(*self.quality_table.get_children())
        if candidates:
            review = candidates[recommended].review
            summary = (f'Confocal seed {review.reference_index + 1} · '
                       f'Frames {review.first + 1}–{review.first + review.count} · {review.backend.upper()}')
            if review.quality is not None:
                cutoff = review.quality['optional_methods']['local_strip_ncc']
                summary += f' · Local 2D strip NCC {cutoff:.2f}'
                if candidates[recommended].score['score'] is None:
                    summary += ' · Insufficient shared coverage for a repeatability score'
            elif review.cluster is not None:
                summary += f' · {len(review.cluster.members)} cluster frames'
            self.quality_intro.configure(text=summary)
            if review.fluorescence_path is None:
                self.quality_channel.current(1)
        else:
            self.quality_intro.configure(text='Load paired channels and select Auto Quality to compare methods.')
        for i, candidate in enumerate(candidates):
            score = candidate.score['score']
            mark = '✓ ' if i == recommended and score is not None else ''
            self.quality_table.insert('', 'end', iid=str(i),
                                      values=(mark + candidate.name, '', f'{score:.3f}' if score is not None else '—'),
                                      tags=('recommended',) if i == recommended else ())
        if recommended is not None:
            self.quality_table.selection_set(str(recommended))
        self.draw_quality()

    def selected_quality(self):
        selection = self.quality_table.selection()
        return self.quality_candidates[int(selection[0])] if selection else None

    def quality_candidate_available(self, candidate):
        if self.busy or candidate is None:
            return False
        review = candidate.review
        active_cluster = review.cluster is None or (not self.reviewing_candidates and any(
            cluster.signature == review.cluster.signature for cluster in self.reference_clusters))
        return active_cluster and not set(self.rejected_references).intersection(review.frames)

    def update_quality_buttons(self):
        candidate = self.selected_quality()
        available = self.quality_candidate_available(candidate)
        eligible = available and bool(candidate.averages.combined.frames or
                                      (candidate.confocal_average and candidate.confocal_average.frames))
        for button in (self.quality_review_button, self.quality_refresh, self.quality_export):
            button.configure(state='normal' if eligible else 'disabled')
        self.quality_reset_patch.configure(state='normal' if available else 'disabled')
        paired = eligible and candidate.review.fluorescence_path is not None
        self.quality_patch_button.configure(state='normal' if paired and self.quality_image_axes else 'disabled')
        self.quality_spectrum_button.configure(state='normal' if self.quality_image_axes else 'disabled')
        self.quality_channel.configure(state='readonly' if paired else 'disabled')
        fluorescence = eligible and self.quality_channel.get() == 'Fluorescence'
        self.quality_detail_toggle.configure(state='normal' if fluorescence else 'disabled')

    def quality_selection_changed(self, event=None):
        self.draw_quality()
        candidate = self.selected_quality()
        if (candidate is None or self.tabs.select() != str(self.quality_tab)
                or not self.quality_refresh.instate(('!disabled',))):
            return
        edits = {i: shifts for i, shifts in candidate.review.edits.items() if shifts}
        snapshot = candidate.confocal_edits if self.quality_channel.get() == 'Confocal' else candidate.preview_edits
        if edits != snapshot:
            self.refresh_quality()

    def draw_quality(self):
        candidate = self.selected_quality()
        self.disarm_rpe_patch()
        self.quality_image_axes = ()
        self.quality_figure.clear()
        self.quality_summary.configure(text='')
        patch_selection = candidate.patch_selection if candidate is not None else None
        if patch_selection is not None:
            self.quality_reset_patch.pack(side='right', padx=6, before=self.quality_summary)
        else:
            self.quality_reset_patch.pack_forget()
        channel = self.quality_channel.get()
        confocal = channel == 'Confocal'
        selected_average = None
        for i, row in enumerate(self.quality_candidates):
            average = row.confocal_average if confocal else row.averages.combined
            self.quality_table.set(str(i), 'frames', len(average.frames) if average is not None else '—')
            if row is candidate:
                selected_average = average
        if selected_average is not None:
            image = selected_average.image()
            if not confocal and self.quality_detail.get():
                image = display_detail(image)
            review = candidate.review
            pool = len(review.cluster.members) if review.cluster else review.count
            image_axis, map_axis = self.quality_figure.subplots(1, 2, sharex=True, sharey=True)
            self.quality_image_axes = image_axis, map_axis
            self.show_image(image_axis, image, f'Registered {channel.lower()} average')
            self.show_coverage(map_axis, selected_average.coverage, pool)
            if self.quality_spectrum is not None:
                self.load_quality_spectrum(candidate, channel, selected_average)
            selected_depth = selected_average.median_central_coverage()
            summary = (f'{len(selected_average.frames):,} of {pool:,} frames contributed · '
                       f'Median central depth {selected_depth:g} frames per pixel')
            if patch_selection is not None:
                summary = f'RPE patch: {patch_selection.label} ({len(patch_selection.indices):,} selected) · {summary}'
            if not confocal and self.quality_detail.get():
                summary += ' · Display detail'
            snapshot = candidate.confocal_edits if confocal else candidate.preview_edits
            edits = {i: shifts for i, shifts in review.edits.items() if shifts}
            if edits != snapshot:
                summary += ' · Edits pending refresh'
            self.quality_summary.configure(text=summary)
        elif candidate is not None and confocal:
            self.quality_summary.configure(text='Preparing the registered confocal average and coverage.')
        elif self.quality_spectrum is not None:
            self.close_quality_spectrum()
        theme_figure(self.quality_figure)
        self.quality_canvas.draw_idle()
        self.update_quality_buttons()

    def open_quality_spectrum(self):
        candidate = self.selected_quality()
        if candidate is None:
            return
        channel = self.quality_channel.get()
        average = candidate.confocal_average if channel == 'Confocal' else candidate.averages.combined
        if average is None:
            return
        if self.quality_spectrum is None:
            self.quality_spectrum = SpectrumWindow(self.root, self.close_quality_spectrum)
        self.load_quality_spectrum(candidate, channel, average)
        self.quality_spectrum.deiconify()
        self.quality_spectrum.lift()

    def load_quality_spectrum(self, candidate, channel, average):
        bands = candidate.spectral_bands.setdefault(channel, [])
        self.quality_spectrum.load_average(average, bands, f'{channel} average · {candidate.name}')

    def close_quality_spectrum(self):
        self.quality_spectrum.destroy()
        self.quality_spectrum = None

    def toggle_rpe_patch(self):
        if self.quality_patch_selectors:
            self.disarm_rpe_patch()
            self.quality_canvas.draw_idle()
            self.status.configure(text='Patch selection cancelled.')
            return
        self.quality_patch_button.configure(text='Cancel patch')
        self.status.configure(text='Drag a rectangle on the registered average or coverage map.')
        self.quality_patch_selectors = [
            RectangleSelector(axis, self.test_rpe_patch, useblit=False, button=[1],
                              props={'facecolor': '#59d4ff', 'edgecolor': '#83e3ff', 'alpha': .28})
            for axis in self.quality_image_axes
        ]

    def disarm_rpe_patch(self):
        for selector in self.quality_patch_selectors:
            selector.set_visible(False)
            selector.set_active(False)
            selector.disconnect_events()
        self.quality_patch_selectors.clear()
        self.quality_patch_button.configure(text='Test RPE patch')

    def test_rpe_patch(self, start, end):
        candidate = self.selected_quality()
        if candidate is None or self.busy or None in (start.xdata, start.ydata, end.xdata, end.ydata):
            return
        review = candidate.review
        height, width = review.reference.shape
        left, right = sorted((round(start.xdata), round(end.xdata)))
        top, bottom = sorted((round(start.ydata), round(end.ydata)))
        bounds = max(0, left), max(0, top), min(width, right + 1), min(height, bottom + 1)
        if min(bounds[2] - bounds[0], bounds[3] - bounds[1]) < MIN_PATCH_SIZE:
            self.status.configure(text=f'Draw a patch at least {MIN_PATCH_SIZE} × {MIN_PATCH_SIZE} pixels.')
            return
        self.disarm_rpe_patch()
        self.quality_canvas.draw_idle()
        edits = {index: shifts.copy() for index, shifts in review.edits.items() if shifts}

        def complete(result):
            show_rpe_patch(self.root, result, candidate.name, lambda group, window: self.apply_quality_patch_frames(
                candidate, result.select_frames(group), edits, window))
            self.status.configure(text='RPE patch comparison ready.')

        self.run(lambda progress: analyse_rpe_patch(review, bounds, edits, progress), complete,
                 steps=2 * review.count)

    def apply_quality_patch_frames(self, candidate, selection, tested_edits, window):
        if self.busy:
            messagebox.showinfo('RPE Patch Test', 'Wait for the current operation to finish.', parent=window)
            return
        edits = {index: shifts for index, shifts in candidate.review.edits.items() if shifts}
        if (not any(row is candidate for row in self.quality_candidates) or
                not self.quality_candidate_available(candidate) or edits != tested_edits):
            messagebox.showinfo('RPE Patch Test', 'Run the patch test again using the current registration and edits.',
                                parent=window)
            return
        if selection.indices:
            self.rebuild_quality_frame_set(candidate, selection)
            self.root.lift()

    def reset_quality_patch_frames(self):
        candidate = self.selected_quality()
        if self.quality_candidate_available(candidate) and candidate.patch_selection is not None:
            self.rebuild_quality_frame_set(candidate, None)

    def rebuild_quality_frame_set(self, candidate, selection):
        review = candidate.review
        indices = selection.indices if selection is not None else None
        edits = {index: shifts.copy() for index, shifts in review.edits.items() if shifts}

        def work(progress):
            averages, = collect_quality_averages([review], progress, frame_indices=indices)
            if not averages.combined.frames:
                raise ValueError('No fluorescence pixels contributed from this frame set.')
            confocal = collect_confocal_average(review, edits, progress, frame_indices=indices)
            return averages, confocal

        def complete(result):
            candidate.averages, candidate.confocal_average = result
            candidate.preview_edits = candidate.confocal_edits = edits
            candidate.patch_selection = selection
            self.tabs.select(self.quality_tab)
            index = next((i for i, row in enumerate(self.quality_candidates) if row is candidate), None)
            if index is not None:
                self.quality_table.selection_set(str(index))
            self.draw_quality()
            text = ('Selected RPE patch frames averaged in both channels.' if selection is not None else
                    'Original frame set restored.')
            self.status.configure(text=text)

        self.run(work, complete, steps=2 * review.count)

    def open_quality_candidate(self):
        candidate = self.selected_quality()
        if candidate is None or self.busy:
            return
        review = candidate.review
        if review.cluster is not None:
            choice = next((i for i, cluster in enumerate(self.reference_clusters, 1)
                           if cluster.signature == review.cluster.signature), 0)
            if not choice or self.reviewing_candidates:
                messagebox.showerror('Quality review', 'Compare again using the currently approved cluster.',
                                     parent=self.root)
                return
            previous = self.cluster_reviews.get(review.cluster.signature)
        else:
            choice = 0
            previous = self.review if self.review and self.review.cluster is None else None
        if previous is not None and previous is not review and (any(previous.edits.values()) or previous.reviewed_frames):
            if not messagebox.askokcancel('Change registration method', 'Switch from the review you already started?',
                                          parent=self.root):
                return
        self.cluster_choice.current(choice)
        self.reference_value.set(str(review.reference_index + 1))
        if self.reference_preview_job is not None:
            self.root.after_cancel(self.reference_preview_job)
            self.reference_preview_job = None
        self.tabs.select(self.review_tab)
        self.loaded(review)
        if review.cluster is not None:
            self.quality_cluster_previews[review.cluster.signature] = (self.quality_candidates, self.quality_recommended)
            self.refresh_gallery()

    def refresh_quality(self):
        candidate = self.selected_quality()
        if candidate is None or self.busy:
            return
        review = candidate.review
        snapshot = {index: shifts.copy() for index, shifts in review.edits.items() if shifts}
        indices = candidate.patch_selection.indices if candidate.patch_selection is not None else None
        if self.quality_channel.get() == 'Confocal':
            def complete(average):
                candidate.confocal_average = average
                candidate.confocal_edits = snapshot
                self.status.configure(text='Registered confocal average ready.')
                self.quality_selection_changed()

            self.run(lambda progress: collect_confocal_average(review, snapshot, progress, frame_indices=indices),
                     complete, steps=review.count)
            return

        def complete(results):
            candidate.averages = results[0]
            candidate.preview_edits = snapshot
            self.status.configure(text='Quality previews refreshed with the current manual edits.')
            self.quality_selection_changed()

        self.run(lambda progress: collect_quality_averages([review], progress, frame_indices=indices),
                 complete, steps=review.count)

    def create_cluster_gallery(self):
        bar = ttk.Frame(self.cluster_tab)
        bar.pack(fill='x', pady=(0, 6))
        self.quality_clusters_button = ttk.Button(bar, text='Auto Quality for clusters', style='Primary.TButton',
                                                  command=lambda: self.analyse_all_clusters(quality=True))
        self.quality_clusters_button.pack(side='left')
        self.approve_clusters_button = ttk.Button(bar, text='Approve all remaining', style='Primary.TButton',
                                                  command=self.cluster_approved)
        self.approve_clusters_button.pack(side='left', padx=6)
        self.analyse_clusters_button = ttk.Button(bar, text='Analyse all clusters', command=self.analyse_all_clusters)
        self.analyse_clusters_button.pack(side='left')
        self.export_clusters_button = ttk.Button(bar, text='Export cluster averages', command=self.export_clusters)
        self.export_clusters_button.pack(side='left', padx=6)
        self.cluster_montage_button = ttk.Button(bar, text='Build montage…', command=self.build_montage)
        self.cluster_montage_button.pack(side='left')
        self.open_cluster_exports = ttk.Button(bar, text='Load saved clusters…',
                                               command=lambda: self.build_exported_montage(any_recording=True))
        self.open_cluster_exports.pack(side='left', padx=6)
        self.cluster_gallery = tk.Canvas(self.cluster_tab, background='#1e1e1e', highlightthickness=0)
        scroll = ttk.Scrollbar(self.cluster_tab, command=self.cluster_gallery.yview)
        scroll.pack(side='right', fill='y')
        self.cluster_gallery.configure(yscrollcommand=scroll.set)
        self.cluster_gallery.pack(side='left', fill='both', expand=True)
        self.gallery_cards = ttk.Frame(self.cluster_gallery)
        self.cluster_gallery.create_window(0, 0, window=self.gallery_cards, anchor='nw')
        self.gallery_cards.bind('<Configure>', lambda event: self.cluster_gallery.configure(
            scrollregion=self.cluster_gallery.bbox('all')))
        self.root.bind('<MouseWheel>', self.scroll_gallery, add='+')
        self.refresh_gallery()

    def scroll_gallery(self, event):
        if self.tabs.select() != str(self.cluster_tab) or not event.delta:
            return
        widget = self.root.winfo_containing(event.x_root, event.y_root)
        while widget is not None and widget is not self.cluster_tab:
            widget = widget.master
        if widget is self.cluster_tab:
            steps = max(1, abs(event.delta) // 120)
            self.cluster_gallery.yview_scroll(-steps if event.delta > 0 else steps, 'units')
            return 'break'

    def refresh_gallery(self):
        for child in self.gallery_cards.winfo_children():
            child.destroy()
        self.gallery_buttons = []
        self.gallery_progress = {}
        self.gallery_thumbnails = []
        allow_approval = self.reviewing_candidates and bool(self.remaining_candidate_references()) and not self.busy
        self.approve_clusters_button.configure(state='normal' if allow_approval else 'disabled')
        if self.reviewing_candidates:
            remaining = len(self.remaining_candidate_references())
            self.cluster_summary.configure(text=f'{remaining} of {len(self.reference_clusters)} candidates remaining')
        if not self.reference_clusters:
            ttk.Label(self.gallery_cards, text='Select Find reference candidates to populate this tab.').grid(padx=10, pady=10)
            return
        for number, cluster in enumerate(self.reference_clusters, 1):
            key = cluster.signature
            review = self.cluster_reviews.get(key)
            result = self.cluster_results.get(key)
            if result and not self.reviewing_candidates:
                image = result[1]['confocal']
                subtitle = 'Average and coverage'
            else:
                subtitle = 'Reference preview'
                try:
                    image = self.reference_reader.get(self.path, cluster.reference)
                except (ValueError, OSError):
                    image = None
            thumb = None
            if image is not None:
                lo, hi = display_limits(image)
                scaled = np.clip((np.where(np.isfinite(image), image, lo) - lo) / (hi - lo), 0, 1)
                tile = Image.fromarray((scaled * 255).astype(np.uint8))
                if result and not self.reviewing_candidates:
                    count = result[0].counts['confocal']
                    colors = colormaps['viridis'](np.clip(count / len(cluster.members), 0, 1), bytes=True)
                    coverage = Image.fromarray(colors).convert('RGB')
                    for panel in (tile, coverage):
                        panel.thumbnail((96, 100), Image.Resampling.LANCZOS)
                    pair = Image.new('RGB', (tile.width + coverage.width + 4, max(tile.height, coverage.height)))
                    pair.paste(tile, (0, 0))
                    pair.paste(coverage, (tile.width + 4, 0))
                    tile = pair
                else:
                    tile.thumbnail((168, 128), Image.Resampling.LANCZOS)
                thumb = ImageTk.PhotoImage(tile, master=self.root)
                self.gallery_thumbnails.append(thumb)
            ref = review.reference_index if review and not self.reviewing_candidates else cluster.reference
            if self.reviewing_candidates:
                state = 'Rejected' if ref in self.rejected_candidates else 'Click to inspect'
                label = f'Candidate {number} · frame {ref + 1}\n{state}'
            else:
                label = f'Cluster {number} · {len(cluster.members)} frames\nReference {ref + 1} · {subtitle}'
            if cluster.weak_members and not self.reviewing_candidates:
                label += f'\n{len(cluster.weak_members)} weak matches'
            card = ttk.Frame(self.gallery_cards)
            card.grid(row=(number - 1) // 4, column=(number - 1) % 4, padx=5, pady=5, sticky='nsew')
            button = ttk.Button(card, text=label, image=thumb or '', compound='top',
                                command=lambda i=number: self.open_cluster(i))
            button.pack(fill='x')
            if self.reviewing_candidates:
                rejected = ref in self.rejected_candidates
                text = 'Restore candidate' if rejected else 'Reject candidate'
                style = 'Setup.TButton' if rejected else 'Reject.Setup.TButton'
                decision = ttk.Button(card, text=text, style=style, width=0,
                                      command=lambda frame=ref: self.toggle_candidate_rejection(frame))
                decision.pack(anchor='w', padx=4)
                self.gallery_buttons.extend((button, decision))
                continue
            status = ttk.Label(card, style='Muted.TLabel')
            status.pack(anchor='w', padx=4, pady=(3, 0))
            progress = ttk.Progressbar(card, mode='determinate', maximum=1)
            progress.pack(fill='x', padx=4, pady=(2, 4))
            self.gallery_progress[key] = (status, progress)
            self.paint_manual_progress(status, progress, review)
            self.gallery_buttons.append(button)

    @staticmethod
    def paint_manual_progress(label, bar, review):
        reviewed, total = review.manual_progress() if review is not None else (0, 0)
        if total:
            skipped = len(review.skipped)
            text = (f'{reviewed} / {total} handled · {skipped} skipped' if skipped
                    else f'{reviewed} / {total} frames reviewed')
        else:
            text = 'No frames to review' if review is not None else 'Awaiting analysis'
        label.configure(text=text)
        bar.configure(maximum=max(total, 1), value=reviewed)

    def mark_frame_reviewed(self):
        if self.review and self.index in self.review.frames:
            if self.frame_reviewed.get():
                self.review.reviewed_frames.add(self.index)
            else:
                self.review.reviewed_frames.discard(self.index)
            self.update_manual_progress()

    def update_manual_progress(self):
        review = self.review
        self.frame_reviewed.set(review is not None and self.index in review.reviewed_frames)
        self.paint_manual_progress(self.manual_progress_label, self.manual_progress_bar, review)
        if review is not None and review.cluster is not None:
            widgets = self.gallery_progress.get(review.cluster.signature)
            if widgets is not None:
                self.paint_manual_progress(*widgets, review)

    def open_cluster(self, number):
        self.cluster_choice.current(number)
        cluster = self.reference_clusters[number - 1]
        if self.reviewing_candidates:
            self.reference_value.set(str(cluster.reference + 1))
            self.preview_candidate(cluster.reference)
            return
        review = self.cluster_reviews.get(cluster.signature)
        self.tabs.select(self.quality_tab)
        if review is None:
            self.select_reference_cluster()
            self.analyse(show_cluster_quality=True)
            return
        self.reference_value.set(str(review.reference_index + 1))
        if self.reference_preview_job is not None:
            self.root.after_cancel(self.reference_preview_job)
            self.reference_preview_job = None
        preview = self.quality_cluster_previews.get(cluster.signature)
        if preview and any(candidate.review is review for candidate in preview[0]):
            self.show_quality_results(*preview)
            return
        cached = self.cluster_results.get(cluster.signature)
        if cached is not None and cached[0].review is review:
            self.show_quality_results([cached[0].quality_candidate()], 0)
        else:
            edits = {index: shifts.copy() for index, shifts in review.edits.items() if shifts}
            calibration = self.repair_calibration
            self.run(lambda progress: self.build_cluster_average(review, edits, calibration), self.show_cluster_average)

    def build_cluster_average(self, review, edits, calibration):
        cache = LiveAverages(review)
        images = cache.update(edits)
        return cache, images, self.dewarped_images(cache, edits, calibration)

    def show_cluster_average(self, cached):
        cache = cached[0]
        review = cache.review
        key = review.cluster.signature
        self.cluster_reviews[key] = review
        self.cluster_results[key] = cached
        self.quality_cluster_previews.pop(key, None)
        self.show_quality_results([cache.quality_candidate()], 0)
        self.refresh_gallery()
        self.update_buttons()
        self.status.configure(text='Cluster averages ready. Select Review registered frames to make corrections.')

    def remaining_candidate_references(self):
        return [cluster.reference for cluster in self.reference_clusters
                if cluster.reference not in self.rejected_candidates]

    def toggle_candidate_rejection(self, index):
        if self.busy or not self.reviewing_candidates:
            return
        if index in self.rejected_candidates:
            self.rejected_candidates.remove(index)
        else:
            self.rejected_candidates.add(index)
        position = self.cluster_gallery.yview()[0]
        self.refresh_gallery()
        self.update_buttons()
        self.cluster_gallery.update_idletasks()
        self.cluster_gallery.yview_moveto(position)

    def preview_candidate(self, index):
        try:
            image = self.reference_reader.get(self.path, index)
        except ValueError as error:
            messagebox.showerror('Reference candidate', str(error))
            return
        popup = tk.Toplevel(self.root)
        popup.title(f'Reference candidate · frame {index + 1}')
        popup.geometry('650x650')
        controls = ttk.Frame(popup, padding=8)
        controls.pack(fill='x')

        def decide_candidate():
            self.toggle_candidate_rejection(index)
            popup.destroy()

        def reject_frame():
            self.reject_reference(index)
            popup.destroy()

        rejected = index in self.rejected_candidates
        action = 'Restore candidate' if rejected else 'Reject candidate'
        style = 'Setup.TButton' if rejected else 'Reject.Setup.TButton'
        ttk.Button(controls, text=action, style=style, command=decide_candidate).pack(side='left')
        ttk.Button(controls, text='Exclude source frame', style='Reject.Setup.TButton',
                   command=reject_frame).pack(side='left', padx=6)
        figure = Figure(layout='constrained')
        self.show_image(figure.subplots(), image, f'Confocal · frame {index + 1}')
        theme_figure(figure)
        canvas = FigureCanvasTkAgg(figure, popup)
        canvas.get_tk_widget().pack(fill='both', expand=True)
        canvas.draw_idle()
        popup.transient(self.root)
        popup.grab_set()

    def cluster_approved(self):
        try:
            first, count = (int(entry.get()) for entry in self.settings[1:3])
        except ValueError:
            first, count = -1, -1
        if (first, count) != self.cluster_range:
            messagebox.showerror('Approved references', 'The frame range changed. Find reference candidates again.')
            return
        references = self.remaining_candidate_references()
        if not references:
            return
        path, rejected = self.path, set(self.rejected_references)

        def work(progress):
            frames = ((i, image) for i, image in video_frames(path, first - 1, count) if i not in rejected)
            return cluster_around_references(frames, references, progress)

        def complete(result):
            self.detected_clusters, _ = result
            self.reviewing_candidates = False
            self.refresh_reference_clusters(select_first=True)
            self.tabs.select(self.cluster_tab)
            self.status.configure(text='Approved references clustered. Analyse all clusters to build their averages.')

        self.run(work, complete, steps=2 * count)

    def analyse_all_clusters(self, quality=False):
        if self.reviewing_candidates:
            return
        try:
            options, threshold = (None, None) if quality else self.registration_options()
            first, count = [int(e.get()) for e in self.settings[1:3]]
            if (first, count) != self.cluster_range:
                raise ValueError('The frame range changed. Find reference candidates again before analysing.')
        except ValueError as error:
            messagebox.showerror('Analyse clusters', str(error))
            return
        compute = self.compute.get().lower()
        optional_methods = self.quality_method_options()
        passes = 4 + int(optional_methods['include_short'])
        missing = []
        for cluster in self.reference_clusters:
            previous = self.cluster_reviews.get(cluster.signature)
            if previous is None:
                missing.append(cluster)
                continue
            needs_quality = quality and (previous.quality or {}).get('optional_methods') != optional_methods
            different_backend = compute != 'auto' and previous.backend != compute
            if (needs_quality or different_backend) and not (any(previous.edits.values()) or previous.reviewed_frames):
                missing.append(cluster)
        if not missing:
            self.status.configure(text='No unedited clusters need analysis. Open a cluster to review or compare it.')
            return
        path, partner, rejected = self.path, self.fluorescence_path, tuple(self.rejected_references)
        calibration = self.repair_calibration
        reject_saccades = self.reject_saccades.get()

        def work(progress):
            results, errors = [], []
            for cluster in missing:
                try:
                    preview = None
                    if quality:
                        candidates, selected = run_with_backend(compute, progress, lambda backend: analyse_quality(
                            path, partner, first - 1, count, cluster, rejected, progress, reject_saccades,
                            backend=backend, **optional_methods))
                        review = candidates[selected].review
                        preview = ([candidates[selected]], 0)
                    else:
                        review = run_with_backend(compute, progress, lambda backend: Review(
                            path, cluster.reference, first - 1, count, options, progress,
                            fluorescence_path=partner, min_ncc=threshold, cluster=cluster,
                            rejected_frames=rejected, backend=backend))
                    cached = self.build_cluster_average(review, {}, calibration)
                    results.append((review, cached, preview))
                except (ValueError, OSError) as error:
                    errors.append(f'Reference {cluster.reference + 1}: {error}')
            return results, errors

        def complete(outcome):
            results, errors = outcome
            for review, result, preview in results:
                self.cluster_reviews[review.cluster.signature] = review
                self.cluster_results[review.cluster.signature] = result
                if preview is not None:
                    self.quality_cluster_previews[review.cluster.signature] = preview
                else:
                    self.quality_cluster_previews.pop(review.cluster.signature, None)
            self.refresh_gallery()
            self.update_buttons()
            self.status.configure(text=f'{len(results)} cluster averages ready. Click a thumbnail to open Quality.')
            if errors:
                messagebox.showwarning('Cluster analysis', '\n'.join(errors), parent=self.root)

        steps = sum((3 * count + 1 + passes * len(cluster.members)) if quality
                    else len(cluster.members) for cluster in missing)
        self.run(work, complete, steps=steps)

    def export_clusters(self):
        parent = self.path.parent
        reviews = [self.cluster_reviews[c.signature] for c in self.reference_clusters if c.signature in self.cluster_reviews]
        dewarp = self.show_dewarp.get()
        calibration = self.repair_calibration

        def work(progress):
            exported = []
            for review in reviews:
                base = parent / f'{review.path.stem}_ref{review.reference_index + 1:05d}_cluster'
                destination = base
                suffix = 2
                while destination.exists():
                    destination = base.with_name(f'{base.name}_{suffix}')
                    suffix += 1
                exported.append(review.export(destination, progress, dewarp=dewarp and review.strip_mode,
                                              calibration=calibration))
            return exported

        def complete(exported):
            folder = exported[0] if len(exported) == 1 else parent
            show_export_folder(self.status, folder, f'Exported {len(exported)} cluster averages to {parent}')

        self.run(work, complete)

    def find_references(self):
        try:
            first, count = [int(entry.get()) for entry in self.settings[1:3]]
            minimum = int(self.cluster_minimum.get())
            self.cluster_limit = int(self.cluster_maximum.get())
            if self.cluster_limit < 0:
                raise ValueError('Maximum clusters must be zero (all) or a positive integer.')
            if min(first, count, minimum) < 1 or first + count - 1 > self.frame_count:
                raise ValueError(f'Choose a frame range within 1–{self.frame_count} and a positive minimum cluster size.')
        except ValueError as error:
            messagebox.showerror('Reference clusters', str(error))
            return
        path = self.path
        self.run(lambda progress: select_reference_clusters(video_frames(path, first - 1, count),
                                                            progress, minimum_members=minimum),
                 lambda result: self.references_ready(result, (first, count)), steps=2 * count)

    def references_ready(self, result, frame_range):
        self.detected_clusters, _ = result
        self.reviewing_candidates = True
        self.rejected_candidates.clear()
        self.cluster_range = frame_range
        self.refresh_reference_clusters(select_first=True)
        self.tabs.select(self.cluster_tab)
        self.status.configure(text='Reject unwanted candidates, then choose Approve all remaining.')

    def update_cluster_limit(self, event=None):
        try:
            limit = int(self.cluster_maximum.get())
        except ValueError:
            return
        if not self.busy and limit >= 0 and limit != self.cluster_limit:
            self.cluster_limit = limit
            self.refresh_reference_clusters()

    def refresh_reference_clusters(self, select_first=False):
        previous = self.cluster_choice.current()
        prior = self.reference_clusters[previous - 1] if previous > 0 else None
        rejected = set(self.rejected_references)
        clusters = []
        for cluster in self.detected_clusters:
            members = tuple(i for i in cluster.members if i not in rejected)
            ranked = [i for i in (cluster.reference, *cluster.alternatives) if i not in rejected]
            if members:
                clusters.append(replace(cluster, reference=ranked[0] if ranked else members[0], members=members,
                                        weak_members=tuple(i for i in cluster.weak_members if i in members)))
        self.reference_clusters = clusters[:self.cluster_limit or None]
        choices = ['All frames · manual']
        for number, cluster in enumerate(self.reference_clusters, 1):
            choices.append(f'Cluster {number} · {len(cluster.members)} frames · ref {cluster.reference + 1}')
        self.cluster_choice.configure(values=choices)
        choice = 0
        if select_first and self.reference_clusters:
            choice = 1
        elif prior is not None and self.reference_clusters:
            choice = next((i for i, cluster in enumerate(self.reference_clusters, 1)
                           if set(prior.members).intersection(cluster.members)),
                          min(previous, len(self.reference_clusters)))
        self.cluster_choice.current(choice)
        self.cluster_summary.configure(text=f'{len(self.reference_clusters)} of {len(clusters)} clusters shown · '
                                            f'{len(rejected)} frames rejected')
        self.select_reference_cluster()
        self.refresh_gallery()
        self.update_buttons()

    def select_reference_cluster(self, event=None):
        choice = self.cluster_choice.current()
        if choice > 0:
            cluster = self.reference_clusters[choice - 1]
            self.reference_value.set(str(cluster.reference + 1))
            self.status.configure(text='Analyse registers only the frames in this cluster.')

    def reject_reference(self, ref=None):
        if ref is None:
            try:
                ref = int(self.reference_value.get()) - 1
            except ValueError:
                return
        if not 0 <= ref < self.frame_count or ref in self.rejected_references:
            return
        self.rejected_references.append(ref)
        self.rejected_candidates.discard(ref)
        self.refresh_reference_clusters()
        if self.cluster_choice.current() == 0:
            candidates = chain(range(ref + 1, self.frame_count), range(ref))
            replacement = next((i for i in candidates if i not in self.rejected_references), None)
            if replacement is not None:
                self.reference_value.set(str(replacement + 1))
        self.status.configure(text=f'Frame {ref + 1} rejected for the next analysis.')
        self.update_buttons()

    def restore_reference(self):
        if not self.rejected_references:
            return
        restored = self.rejected_references.pop()
        self.refresh_reference_clusters()
        if self.cluster_choice.current() == 0:
            self.reference_value.set(str(restored + 1))
        self.status.configure(text=f'Frame {restored + 1} restored for the next analysis.')
        self.update_buttons()

    def suggest_settings(self):
        try:
            ref, first, count, height, _, search = [int(entry.get()) for entry in self.settings[:6]]
            if min(ref, first, count, search) < 1 or height < 4 or ref > self.frame_count or first + count - 1 > self.frame_count:
                raise ValueError('Choose a valid reference, range, strip height and search distance.')
            if ref - 1 in self.rejected_references:
                raise ValueError('Choose a reference frame that has not been rejected.')
            choice = self.cluster_choice.current()
            cluster = self.reference_clusters[choice - 1] if choice > 0 else None
            if cluster is not None and ((first, count) != self.cluster_range or ref - 1 not in cluster.members):
                raise ValueError('Choose a valid reference and frame range for the selected cluster.')
        except ValueError as error:
            messagebox.showerror('Suggest strip settings', str(error))
            return
        path = self.path
        indices = [i for i in (cluster.members if cluster else range(first - 1, first + count - 1))
                   if i != ref - 1 and i not in self.rejected_references]
        if not indices:
            messagebox.showerror('Suggest strip settings', 'At least one moving frame is needed.')
            return
        chosen = {indices[i] for i in np.linspace(0, len(indices) - 1, min(10, len(indices)), dtype=int)}
        heights = (16, 24, 32, 48, 64, height)

        def estimate(progress):
            reference = read_reference(path, ref - 1)
            aligned = []
            registrar = StackReg(StackReg.TRANSLATION)
            mask = np.ones_like(reference)
            for index, image in video_frames(path, min(chosen), max(chosen) - min(chosen) + 1):
                if index not in chosen or np.std(image) < 1e-8:
                    continue
                try:
                    matrix = registrar.register(reference, image)
                except ValueError:
                    continue
                if np.isfinite(matrix).all():
                    aligned.append((registrar.transform(image, tmat=matrix), registrar.transform(mask, tmat=matrix)))
            if not aligned:
                raise ValueError('No sampled frames could be aligned to this reference.')
            return suggest_strips(reference, aligned, search, heights, progress)

        self.run(estimate, self.suggestion_ready, steps=len(set(heights)))

    def suggestion_ready(self, result):
        options, coverage = result
        for i, value in [(3, options.height), (4, options.overlap), (6, options.min_correlation)]:
            self.settings[i].delete(0, 'end')
            self.settings[i].insert(0, str(value))
        note = ' · low coverage, inspect carefully' if coverage < 2 / 3 else ''
        self.status.configure(text=f'Suggested {options.height} px strips, NCC {options.min_correlation:.2f} · '
                                   f'{coverage:.0%} sampled row coverage{note}')

    def registration_options(self):
        threshold = float(self.settings[6].get())
        if not 0 <= threshold <= 1:
            raise ValueError('NCC threshold must be between 0 and 1.')
        if self.mode.current() != 0:
            return None, threshold
        height, overlap, shift = [int(e.get()) for e in self.settings[3:6]]
        return StripOptions(height, overlap, shift, threshold, self.reject_saccades.get()), threshold

    def analyse(self, *, show_cluster_quality=False):
        if self.reviewing_candidates and self.cluster_choice.current() > 0:
            self.tabs.select(self.cluster_tab)
            self.status.configure(text='Choose Approve all remaining in the Clusters tab before analysing.')
            return
        try:
            ref, first, count = [int(e.get()) for e in self.settings[:3]]
            options, threshold = self.registration_options()
            if min(ref, first, count) < 1 or ref > self.frame_count or first + count - 1 > self.frame_count:
                raise ValueError(f'Reference and frame range must be within 1–{self.frame_count}.')
            if ref - 1 in self.rejected_references:
                raise ValueError('Choose a reference frame that has not been rejected.')
            choice = self.cluster_choice.current()
            cluster = self.reference_clusters[choice - 1] if choice > 0 else None
            if cluster is not None and (first, count) != self.cluster_range:
                raise ValueError('The frame range changed. Run Find reference candidates again or choose All frames.')
            if cluster is not None and ref - 1 not in cluster.members:
                raise ValueError('Choose a reference in this cluster or switch to All frames.')
        except ValueError as error:
            messagebox.showerror('Registration settings', str(error))
            return
        previous = self.cluster_reviews.get(cluster.signature) if cluster else self.review
        if previous and (cluster or previous.cluster is None) and any(previous.edits.values()):
            if not messagebox.askokcancel('Reanalyse', 'A new analysis replaces this review’s edits. Continue?'):
                return
        path, partner = self.path, self.fluorescence_path
        rejected = tuple(self.rejected_references)
        steps = len(cluster.members) if cluster else count - sum(first - 1 <= i < first + count - 1 for i in rejected)
        if steps < 1:
            messagebox.showerror('Registration settings', 'All frames in the range have been rejected.')
            return
        compute = self.compute.get().lower()
        calibration = self.repair_calibration

        def work(progress):
            review = run_with_backend(compute, progress, lambda backend: Review(
                path, ref - 1, first - 1, count, options, progress, fluorescence_path=partner,
                min_ncc=threshold, cluster=cluster, rejected_frames=rejected, backend=backend))
            return self.build_cluster_average(review, {}, calibration) if show_cluster_quality else review

        self.run(work, self.show_cluster_average if show_cluster_quality else self.loaded, steps=steps)

    def run(self, work, done, steps=None):
        self.busy = True
        if steps is not None:
            self.analysis_progress.configure(maximum=steps, value=0)
            self.analysis_progress.pack(fill='x', pady=(6, 0))
        self.update_buttons()

        def worker():
            try:
                result = work(lambda text: self.events.put(('status', text)))
                self.events.put(('done', (done, result)))
            except Exception as error:
                self.events.put(('error', str(error)))

        threading.Thread(target=worker, daemon=True).start()

    def poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == 'averages':
                    self.averages_ready(*value)
                elif kind == 'status':
                    self.status.configure(text=value)
                    if self.analysis_progress.winfo_manager():
                        self.analysis_progress['value'] = min(self.analysis_progress['value'] + 1,
                                                              self.analysis_progress['maximum'])
                else:
                    self.analysis_progress.pack_forget()
                    self.busy = False
                    self.update_buttons()
                    if kind == 'done':
                        callback, result = value
                        callback(result)
                    else:
                        self.status.configure(text='Operation failed.')
                        messagebox.showerror('Strip registration', value)
        except queue.Empty:
            pass
        finally:
            self.root.after(75, self.poll)

    def loaded(self, review):
        self.review = review
        result = None
        if review.cluster is not None:
            key = review.cluster.signature
            result = self.cluster_results.get(key)
            if result is not None and result[0].review is not review:
                result = None
                self.cluster_results.pop(key)
            self.cluster_reviews[key] = review
        self.average_cache, self.average_images, self.dewarped_averages = result or (LiveAverages(review), {}, None)
        if self.average_cache.calibration is not self.repair_calibration:
            self.dewarped_averages = None
        self.average_error = ''
        self.frame_choice.configure(values=[str(i + 1) for i in review.frames])
        self.frame_choice.current(0)
        self.select_frame()
        mode = 'Strips' if review.strip_mode else 'Full frame'
        self.analysis_summary.configure(text=f'{mode} · {review.backend.upper()} · {len(review.frames)} analysed · '
                                             f'{len(review.skipped)} skipped')
        self.status.configure(text='Review flagged matches or export the averages.')
        self.update_average_popup()
        self.queue_averages()

    def bind_review_shortcuts(self, window, navigation_only=False):
        actions = [('q', self.previous_frame), ('e', self.next_frame)]
        if not navigation_only:
            actions.extend([('a', self.edit_buttons[4]), ('d', self.edit_buttons[5])])
        tag = f'ReviewShortcuts:{window}'
        for key, button in actions:
            for character in (key, key.upper()):
                self.root.bind_class(tag, f'<KeyPress-{character}>',
                                     lambda event, action=button: self.review_shortcut(event, action))
        if not hasattr(self, 'shortcut_windows'):
            self.shortcut_windows = {}
            self.root.bind_all('<FocusIn>', self.install_shortcut_tag, add='+')
        self.shortcut_windows[window] = tag
        if window is not self.root:
            window.bind('<Destroy>', lambda event: self.release_shortcuts(event, window, tag), add='+')
        window.bindtags((tag, *window.bindtags()))

    def install_shortcut_tag(self, event):
        widget = event.widget
        if isinstance(widget, tk.Misc):
            tag = self.shortcut_windows.get(widget.winfo_toplevel())
            if tag and tag not in widget.bindtags():
                widget.bindtags((tag, *widget.bindtags()))

    def release_shortcuts(self, event, window, tag):
        if event.widget is window:
            self.shortcut_windows.pop(window, None)
            for key in 'qeadQEAD':
                self.root.unbind_class(tag, f'<KeyPress-{key}>')

    def review_shortcut(self, event, button):
        navigation = button in (self.previous_frame, self.next_frame)
        if event.state & (0x0004 | 0x0008 | 0x20000) or button.instate(['disabled']):
            return None
        if not navigation and event.widget.winfo_class() in ('Entry', 'TEntry', 'Spinbox', 'TSpinbox', 'Text'):
            return None
        if self.tabs.select() != str(self.review_tab):
            if not navigation:
                return None
            self.tabs.select(self.review_tab)
        button.invoke()
        return 'break'

    def step_frame(self, direction):
        target = self.frame_choice.current() + direction
        if not self.busy and 0 <= target < len(self.frame_choice['values']):
            self.frame_choice.current(target)
            self.select_frame()

    def select_frame(self, event=None):
        if self.busy or not self.frame_choice.get():
            return
        self.reference_preview_active = False
        self.index = int(self.frame_choice.get()) - 1
        try:
            self.image = self.review.read_frame(self.review.path, self.index)
        except ValueError as error:
            self.image = None
            messagebox.showerror('Frame preview', str(error))
        self.refresh_table()

    def refresh_table(self, selected=None):
        self.table.delete(*self.table.get_children())
        if self.review is not None:
            edits = self.review.edits.get(self.index, {})
            for i, match in enumerate(self.review.matches(self.index)):
                status = ('Excluded' if edits[i] is None else 'Manual') if i in edits else match.issue or ('Landmark baseline' if ANCHORS in edits else 'Automatic')
                score = '—' if match.score is None else f'{match.score:.2f}'
                tags = ('flag',) if match.issue and i not in edits else ()
                region = f'{match.top + 1}–{match.bottom}' if self.review.strip_mode else 'Full frame'
                self.table.insert('', 'end', iid=str(i), values=(region, score, status), tags=tags)
            if selected is None and self.table.get_children():
                selected = 0
            if selected is not None:
                self.table.selection_set(str(selected))
                self.table.focus(str(selected))
                self.table.see(str(selected))
        self.update_manual_progress()
        self.draw()

    def next_flag(self):
        current = self.table.selection()
        position = (self.index, int(current[0]) if current else -1)
        flags = [(index, i) for index in self.review.frames
                 for i, match in enumerate(self.review.matches(index))
                 if match.issue and i not in self.review.edits.get(index, {})]
        if not flags:
            self.status.configure(text='No unresolved flags.')
            return
        index, strip = next((pair for pair in flags if pair > position), flags[0])
        if self.index != index or self.reference_preview_active:
            self.frame_choice.set(str(index + 1))
            self.select_frame()
        self.refresh_table(strip)
        self.table.focus_set()

    def select_strip_from_image(self, event):
        if (event.button != 1 or event.ydata is None or self.busy or self.reference_preview_active
                or self.review is None or self.image is None or not self.review.strip_mode
                or event.inaxes not in self.figure.axes):
            return
        row = event.ydata
        candidates = ((abs(row - (match.top + match.bottom - 1) / 2), i)
                      for i, match in enumerate(self.review.matches(self.index))
                      if match.top - 0.5 <= row < match.bottom - 0.5)
        nearest = min(candidates, default=None)
        if nearest is not None:
            item = str(nearest[1])
            self.table.selection_set(item)
            self.table.focus(item)
            self.table.see(item)
            self.table.focus_set()

    def selection(self):
        rows = self.table.selection()
        return int(rows[0]) if rows else None

    def shift(self, selected, match):
        return self.review.edits.get(self.index, {}).get(selected) or (match.dx, match.dy)

    def nudge(self, x_pixels, y_pixels=0):
        selected = self.selection()
        if selected is not None and not self.busy and not self.reference_preview_active:
            match = self.review.matches(self.index)[selected]
            x, y = self.shift(selected, match)
            self.edit((x - x_pixels, y - y_pixels))
        return 'break'

    def accept(self):
        selected = self.selection()
        if selected is not None:
            match = self.review.matches(self.index)[selected]
            self.edit(self.shift(selected, match), advance=True)

    def edit(self, shift, advance=False):
        selected = self.selection()
        if selected is not None and not self.busy and not self.reference_preview_active:
            self.review.edits.setdefault(self.index, {})[selected] = shift
            self.queue_averages()
            if not (advance and self.review.strip_mode and self.advance_strip(selected)):
                self.refresh_table(selected)
            if self.strip_drag is None:
                self.table.focus_set()

    def advance_strip(self, selected):
        for index in self.review.frames:
            if index < self.index:
                continue
            first = selected + 1 if index == self.index else 0
            edits = self.review.edits.get(index, {})
            for strip in range(first, len(self.review.frames[index].matches)):
                if strip in edits and edits[strip] is None:
                    continue
                if index != self.index:
                    self.frame_choice.set(str(index + 1))
                    self.select_frame()
                self.refresh_table(strip)
                return True
        return False

    def reset(self):
        selected = self.selection()
        if selected is not None and not self.busy and not self.reference_preview_active:
            self.review.edits.get(self.index, {}).pop(selected, None)
            self.queue_averages()
            self.refresh_table(selected)

    def landmark_allowed(self):
        selected = self.selection()
        return (selected is not None and self.image is not None and not self.reference_preview_active
                and self.review.edits.get(self.index, {}).get(selected, True) is not None)

    def open_landmarks(self):
        if self.busy or not self.landmark_allowed():
            return
        review, index, image = self.review, self.index, self.image
        shifts = review.edits.get(index, {})
        original = shifts.get(ANCHORS, ())
        points = list(original)
        pending = None
        selected = None
        drag = None
        undo, redo = [], []
        frame = review.frames[index]
        moving, valid = review.engine.warp(image, frame.matrix, review.engine.identity())
        if not valid.any():
            messagebox.showerror('Frame landmarks', 'The automatic frame shift leaves no visible overlap.')
            return

        popup = tk.Toplevel(self.root)
        popup.title(f'Landmark editor · frame {index + 1}')
        popup.transient(self.root)
        popup.geometry(f'{min(1450, popup.winfo_screenwidth() - 50)}x{min(820, popup.winfo_screenheight() - 110)}')
        popup.minsize(810, 460)
        dark_title_bar(popup)
        heading = ttk.Frame(popup, padding=(14, 10))
        heading.pack(fill='x')
        ttk.Label(heading, text=f'Frame {index + 1} landmarks', style='Heading.TLabel').pack(side='left')
        placement = tk.BooleanVar(popup, value=True)
        fused = tk.BooleanVar(popup, value=False)
        fused_panes = [False, False, False]
        active_pane = 0
        warped = tk.BooleanVar(popup, value=True)
        ttk.Checkbutton(heading, text='Landmark mode (Space)', variable=placement,
                        command=lambda: redraw()).pack(side='right')
        self.overlay_color_picker(heading, lambda: (redraw(), self.draw())).pack(side='right', padx=12)
        hint = ttk.Label(popup, padding=(14, 4), font=('Segoe UI', 11, 'bold'))
        hint.pack(fill='x')
        ttk.Label(popup, text='Wheel: zoom both views · Right-drag: pan · Ctrl-click: pin · '
                  'Shift-drag from Moving: place and move a point · F: fuse the active pane',
                  padding=(14, 2), style='Muted.TLabel').pack(fill='x')
        figure = Figure(layout='constrained')
        canvas = FigureCanvasTkAgg(figure, popup)
        widget = canvas.get_tk_widget()
        controls = ttk.Frame(popup, padding=8)
        controls.pack(fill='x')
        widget.pack(fill='both', expand=True)
        limits = display_limits(review.reference)
        raw = np.where(valid, moving, np.nan)
        height, width = image.shape
        home = ((-.5, width - .5), (height - .5, -.5))
        view = home

        def marker(axis, x, y, label, color, size):
            axis.plot(x, y, marker='o', linestyle='none', markerfacecolor='none',
                      markeredgecolor='#101010', markeredgewidth=4, markersize=size)
            axis.plot(x, y, marker='o', linestyle='none', markerfacecolor='none',
                      markeredgecolor=color, markeredgewidth=2, markersize=size)
            axis.annotate(label, (x, y), xytext=(8, 8), textcoords='offset points', color='white',
                          weight='bold', bbox=dict(boxstyle='round,pad=.25', facecolor='#202028',
                                                   edgecolor=color), annotation_clip=True)

        def redraw():
            figure.clear()
            fixed_axis, moving_axis, result_axis = figure.subplots(1, 3)
            error = ''
            shown = raw
            reference_overlay = review.reference
            try:
                if points:
                    preview, coverage = review.render(index, image, {index: {ANCHORS: tuple(points)}})
                    shown = np.where(coverage, preview, np.nan)
                    if fused_panes[1]:
                        reference_overlay = reference_in_moving_space(review.reference, points)
            except ValueError as problem:
                error = str(problem)
            if fused_panes[0]:
                self.draw_overlay(fixed_axis, review.reference, shown, 'Reference · fused', limits)
            else:
                self.show_image(fixed_axis, review.reference, 'Reference', limits)
            if fused_panes[1]:
                self.draw_overlay(moving_axis, reference_overlay, raw, 'Moving · fused', limits)
            else:
                self.show_image(moving_axis, raw, 'Moving · before landmarks', limits)
            show_warp = warped.get() and points and not error
            title = 'Warped preview' if show_warp else 'Moving preview'
            result = shown if show_warp else raw
            if fused_panes[2]:
                self.draw_overlay(result_axis, review.reference, result, f'{title} · fused', limits)
            else:
                self.show_image(result_axis, result, title, limits)
            theme_figure(figure)
            figure.axes[active_pane].title.set(color='#55e7ff', fontweight='bold')
            fitted_rows = landmark_fit(points)[2] if points else set()
            ignored = sum(int(fy + 0.5) not in fitted_rows for _, fy, _, _ in points)
            for n, (fx, fy, mx, my) in enumerate(points):
                color = '#ffe068' if n == selected else '#55e7ff'
                if int(fy + 0.5) not in fitted_rows:
                    color = '#ff9955'
                size = 13 if n == selected else 10
                marker(fixed_axis, fx, fy, str(n + 1), color, size)
                marker(moving_axis, mx, my, str(n + 1), color, size)
            if pending is not None:
                pane, x, y = pending
                marker(figure.axes[pane], x, y, 'Next pair', '#ff9de6', 14)
            if not placement.get():
                instruction = 'Navigation mode · Space to place or edit landmarks.'
            elif pending is not None:
                instruction = 'Click the matching feature in ' + ('Moving.' if pending[0] == 0 else 'Reference.')
            else:
                instruction = 'Click matching features in either order, or drag an existing marker.'
            notes = f' · {ignored} crossing points omitted (orange)' if ignored else ''
            hint.configure(text=error or f'{len(points)} complete pairs{notes} · {instruction}')
            apply_button.configure(state='disabled' if error or (pending and not points) else 'normal')
            for axis in figure.axes:
                axis.set_xlim(*view[0])
                axis.set_ylim(*view[1])
            canvas.draw_idle()

        def checkpoint():
            undo.append(tuple(points))
            redo.clear()

        def event_position(event):
            axis = event.inaxes
            if axis not in figure.axes[:2] or event.xdata is None:
                return None
            return (figure.axes.index(axis),
                    float(np.clip(event.xdata, 0, width - 1)),
                    float(np.clip(event.ydata, 0, height - 1)))

        def move_cursor_to_match(point):
            if not popup.winfo_exists() or pending != point:
                return
            pane, x, y = point
            if points:
                try:
                    if pane == 0:
                        dx, dy = landmark_displacement(points, y)
                        x, y = x + dx, y + dy
                    else:
                        fixed_y = moving_to_reference_rows(points, height, y)
                        if np.isfinite(fixed_y):
                            dx, _ = landmark_displacement(points, fixed_y)
                            x, y = x - dx, fixed_y
                except ValueError:
                    pass  # Use the pre-aligned location while correcting an invalid draft.
            axis = figure.axes[1 - pane]
            sx, sy = axis.transData.transform((x, y))
            if 0 <= x < width and 0 <= y < height and axis.bbox.contains(sx, sy):
                widget.event_generate('<Motion>', x=round(sx), y=widget.winfo_height() - round(sy), warp=True)

        def click(event):
            nonlocal pending, selected, drag, active_pane
            widget.focus_set()
            if event.inaxes not in figure.axes:
                return
            active_pane = figure.axes.index(event.inaxes)
            fused.set(fused_panes[active_pane])
            if event.button in (2, 3):
                drag = ('pan', event.x, event.y, view,
                        event.inaxes.bbox.width, event.inaxes.bbox.height)
                redraw()
                return
            pos = event_position(event)
            if event.button != 1 or pos is None or not placement.get():
                redraw()
                return
            pane, x, y = pos
            if pane == 1 and not valid[round(y), round(x)]:
                redraw()
                return
            modifiers = getattr(event.guiEvent, 'state', 0)
            if (modifiers & 0x0001 or 'shift' in (event.key or '')) and pane == 1:
                drag = ('pair', x, y)
                pending = (1, x, y)
            elif (modifiers & 0x0004 or 'control' in (event.key or '')) and valid[round(y), round(x)]:
                checkpoint()
                points.append((x, y, x, y))
                pending, selected = None, len(points) - 1
            else:
                # Complete an in-progress pair before interpreting a nearby marker as a drag.
                if pending is not None and pending[0] != pane:
                    checkpoint()
                    points.append((*pending[1:], x, y) if pane == 1 else (x, y, *pending[1:]))
                    pending, selected = None, len(points) - 1
                else:
                    coords = [p[2*pane:2*pane+2] for p in points]
                    if coords:
                        distances = np.linalg.norm(event.inaxes.transData.transform(coords) - [event.x, event.y], axis=1)
                        nearest = int(np.argmin(distances))
                        if distances[nearest] <= 12:
                            pending, selected = None, nearest
                            drag = ('point', nearest, pane, tuple(points))
                            redraw()
                            return
                    pending, selected = pos, None
                    redraw()
                    popup.after_idle(lambda point=pos: move_cursor_to_match(point))
                    return
            redraw()

        def pan(event):
            nonlocal view
            if drag is None or drag[0] != 'pan':
                return
            _, x, y, start, w, h = drag
            x0, x1 = start[0]
            y0, y1 = start[1]
            dx, dy = (event.x - x) * (x1 - x0) / w, (event.y - y) * (y1 - y0) / h
            set_view(((x0 - dx, x1 - dx), (y0 - dy, y1 - dy)))

        def move(event):
            if drag is None:
                return
            if drag[0] == 'pan':
                pan(event)
            elif drag[0] == 'point':
                pos = event_position(event)
                _, number, pane, _ = drag
                if pos is None or pos[0] != pane or (pane == 1 and not valid[round(pos[2]), round(pos[1])]):
                    return
                p = points[number]
                points[number] = (*pos[1:], *p[2:]) if pane == 0 else (*p[:2], *pos[1:])
                redraw()

        def release(event):
            nonlocal pending, selected, drag
            if drag is None:
                return
            if drag[0] == 'point' and tuple(points) != drag[3]:
                undo.append(drag[3])
                redo.clear()
            elif drag[0] == 'pair':
                pos = event_position(event)
                _, mx, my = drag
                if pos is not None:
                    checkpoint()
                    points.append((*pos[1:], mx, my))
                    selected = len(points) - 1
                pending = None
            drag = None
            redraw()

        def set_view(limits):
            nonlocal view
            view = limits
            for axis in figure.axes:
                axis.set_xlim(*view[0])
                axis.set_ylim(*view[1])
            canvas.draw_idle()

        def zoom(event):
            if event.inaxes not in figure.axes or event.xdata is None:
                return
            scale = 0.8 if event.step > 0 else 1.25
            if scale < 1 and abs(view[0][1] - view[0][0]) < 12:
                return
            set_view(tuple(tuple(center + (edge - center) * scale for edge in bounds)
                           for center, bounds in zip((event.xdata, event.ydata), view)))

        def history(back=True):
            nonlocal pending, selected
            source, target = (undo, redo) if back else (redo, undo)
            if pending is not None:
                pending = None
            elif source:
                target.append(tuple(points))
                points[:] = source.pop()
                selected = None
            redraw()

        def delete(clear=False):
            nonlocal pending, selected
            if points and (clear or selected is not None):
                checkpoint()
                if clear:
                    points.clear()
                else:
                    points.pop(selected)
            pending, selected = None, None
            redraw()

        def apply():
            if tuple(points) != original:
                if any(key != ANCHORS for key in shifts) and not messagebox.askokcancel(
                        'Replace frame baseline', 'Applying this landmark change clears the strip nudges and '
                        'exclusions for this frame. Continue?', parent=popup):
                    return
                if points:
                    review.edits[index] = {ANCHORS: tuple(points)}
                else:
                    review.edits.pop(index, None)
                self.queue_averages()
                self.refresh_table()
            popup.destroy()

        ttk.Button(controls, text='Undo', command=history).pack(side='left')
        ttk.Button(controls, text='Delete selected', command=delete).pack(side='left', padx=4)
        ttk.Button(controls, text='Clear all', command=lambda: delete(True)).pack(side='left')
        ttk.Button(controls, text='Fit (R)', command=lambda: set_view(home)).pack(side='left', padx=4)
        apply_button = ttk.Button(controls, text='Apply to frame', style='Primary.TButton', command=apply)
        apply_button.pack(side='right')
        ttk.Checkbutton(controls, text='Warped (T)', variable=warped, command=redraw).pack(side='right', padx=6)
        def apply_fusion():
            fused_panes[active_pane] = fused.get()
            redraw()

        fusion_button = ttk.Checkbutton(controls, text='Fuse active pane (F)', variable=fused, command=apply_fusion)
        fusion_button.pack(side='right')
        for event, callback in [('button_press_event', click), ('motion_notify_event', move),
                                ('button_release_event', release), ('scroll_event', zoom)]:
            canvas.mpl_connect(event, callback)

        def toggle(variable):
            variable.set(not variable.get())
            redraw()
            return 'break'

        for key, action in [('space', lambda: toggle(placement)), ('f', fusion_button.invoke),
                            ('t', lambda: toggle(warped)), ('r', lambda: set_view(home)),
                            ('Delete', delete), ('Escape', popup.destroy), ('Control-z', history),
                            ('Control-y', lambda: history(False))]:
            popup.bind(f'<{key}>', lambda event, callback=action: callback())
        widget.focus_set()
        redraw()
        popup.grab_set()

    def toggle_overlay(self, button):
        if button.instate(['!disabled']):
            button.invoke()
            return 'break'
        return None

    def toggle_dewarp(self):
        if self.show_dewarp.get():
            self.show_averages.set(True)
            self.average_before = False
        self.toggle_averages()

    def toggle_averages(self):
        self.average_error = ''
        if self.show_averages.get():
            self.update_average_popup()
            if self.average_popup is not None:
                self.average_popup.lift()
            self.queue_averages()
        else:
            self.close_average_popup()

    def close_average_popup(self):
        self.show_averages.set(False)
        if self.average_popup is not None:
            self.average_popup.destroy()
            self.average_popup = None

    def set_average_view(self, before):
        self.average_before = before
        self.update_average_popup()

    def choose_repair_calibration(self):
        if self.busy or self.review is None or not self.review.strip_mode:
            return
        chosen = filedialog.askopenfilename(parent=self.average_popup, title='Choose vertical scanner calibration',
                                            filetypes=[('Scanner calibration', '*.mat *.csv'),
                                                       ('Dubra fringe calibration', '*.mat'),
                                                       ('Vertical offset CSV', '*.csv')])
        if not chosen:
            return
        try:
            calibration = load_scanner_calibration(Path(chosen), self.review.reference.shape[0])
        except (OSError, ValueError, ImportError) as error:
            messagebox.showerror('Scanner calibration', str(error), parent=self.average_popup)
            return
        self.change_repair_calibration(calibration)

    def change_repair_calibration(self, calibration):
        if self.busy:
            return
        self.repair_calibration = calibration
        self.dewarped_averages = None
        self.show_dewarp.set(True)
        self.toggle_dewarp()

    def update_average_popup(self):
        if self.review is None or not self.show_averages.get():
            return
        if self.average_popup is None:
            window = self.average_popup = tk.Toplevel(self.root)
            window.title('Final Averages')
            width = min(1050, window.winfo_screenwidth() - 60)
            height = min(840, window.winfo_screenheight() - 130)
            window.geometry(f'{width}x{height}')
            window.minsize(680, 300)
            window.protocol('WM_DELETE_WINDOW', self.close_average_popup)
            window.bind('<Escape>', lambda event: self.close_average_popup())
            controls = ttk.Frame(window, padding=(10, 6))
            controls.pack(fill='x')
            self.before_average_button = ttk.Button(controls, text='Before', command=lambda: self.set_average_view(True))
            self.before_average_button.pack(side='left', padx=(0, 4))
            self.after_average_button = ttk.Button(controls, text='After', command=lambda: self.set_average_view(False))
            self.after_average_button.pack(side='left')
            self.average_view_label = ttk.Label(controls, style='Muted.TLabel')
            self.average_view_label.pack(side='left', padx=10)
            repair = ttk.Frame(window, padding=(10, 0, 10, 6))
            repair.pack(fill='x')
            self.load_calibration_button = ttk.Button(repair, text='Scanner calibration…',
                                                       command=self.choose_repair_calibration)
            self.load_calibration_button.pack(side='left')
            self.clear_calibration_button = ttk.Button(repair, text='Clear calibration',
                                                        command=lambda: self.change_repair_calibration(None))
            self.clear_calibration_button.pack(side='left', padx=4)
            self.average_export_button = ttk.Button(repair, text='Export averages + AVIs', command=self.export)
            self.average_export_button.pack(side='right')
            self.repair_status = ttk.Label(window, style='Muted.TLabel', padding=(10, 0, 10, 4))
            self.repair_status.pack(fill='x')
            self.average_figure = Figure(layout='constrained')
            self.average_canvas = FigureCanvasTkAgg(self.average_figure, window)
            self.average_canvas.get_tk_widget().pack(fill='both', expand=True)
            self.bind_review_shortcuts(window)
            window.update_idletasks()
            dark_title_bar(window)

        self.update_repair_buttons()
        calibration = self.repair_calibration
        self.repair_status.configure(text=f'Scanner calibration: {calibration.path.name}'
                                     if calibration is not None else 'Scanner calibration: none')
        before = self.average_before
        self.before_average_button.configure(style='Primary.TButton' if before else 'TButton')
        self.after_average_button.configure(style='TButton' if before else 'Primary.TButton')
        self.average_view_label.configure(text='Automatic registration' if before else 'Current registration')
        figure = self.average_figure
        figure.clear()
        if self.average_images:
            cache = self.average_cache
            baseline = cache.baseline
            do_dewarp = self.show_dewarp.get() and self.review.strip_mode and not before
            repaired = do_dewarp and self.dewarped_averages and cache.dewarped_counts is not None
            images, coverage = (self.dewarped_averages, cache.dewarped_counts) if repaired else (self.average_images, cache.counts)
            if before:
                images, coverage = baseline, cache.baseline_counts
            cluster = self.review.cluster
            pool = len(cluster.members) if cluster is not None else self.review.count
            axes = figure.subplots(2, len(images), sharex='col', sharey='col', squeeze=False)
            for col, (name, image) in enumerate(images.items()):
                comparison = baseline[name]
                limits = display_limits(comparison if np.isfinite(comparison).any() else self.average_images[name])
                self.show_image(axes[0, col], image, f'{name.title()} average', limits)
                self.show_coverage(axes[1, col], coverage[name], pool)
            if do_dewarp:
                if self.dewarped_averages:
                    title = 'Eye motion repair' + (' · calibrated' if calibration is not None else '')
                elif self.average_cache.calibration is not calibration:
                    title = 'Updating eye motion repair…'
                else:
                    title = 'Insufficient scanline support for eye motion repair'
                figure.suptitle(title)
        else:
            axis = figure.subplots()
            message = self.average_error or 'Calculating final averages…'
            axis.text(0.5, 0.5, message, ha='center', va='center', transform=axis.transAxes, wrap=True)
            axis.axis('off')
        theme_figure(figure)
        self.average_canvas.draw_idle()

    def keep_averages(self):
        return self.show_averages.get() or (self.review is not None and self.review.cluster is not None)

    @staticmethod
    def dewarped_images(cache, edits, calibration=None):
        corrected = cache.review.dewarp(cache.totals, cache.counts, edits, calibration)
        cache.calibration = calibration
        if corrected is None:
            cache.dewarped_counts = None
            return None
        totals, counts = corrected
        cache.dewarped_counts = counts
        return {name: finish_average(total, counts[name]) for name, total in totals.items()}

    def queue_averages(self):
        if self.keep_averages() and self.average_cache and self.average_job is None:
            self.average_job = self.root.after(80, self.start_averages)

    def start_averages(self):
        self.average_job = None
        cache = self.average_cache
        if self.average_pending or not self.keep_averages() or cache is None:
            return
        edits = {index: shifts.copy() for index, shifts in self.review.edits.items() if shifts}
        calibration = self.repair_calibration
        if self.average_images and edits == cache.edits and cache.calibration is calibration:
            return
        self.average_pending = True

        def worker():
            try:
                images = cache.update(edits)
                dewarped = self.dewarped_images(cache, edits, calibration)
                self.events.put(('averages', (cache, images, dewarped, '', calibration)))
            except Exception as error:
                self.events.put(('averages', (cache, {}, None, str(error), calibration)))

        threading.Thread(target=worker, daemon=True).start()

    def averages_ready(self, cache, images, dewarped, error, calibration):
        self.average_pending = False
        cluster = cache.review.cluster
        if (not error and cluster is not None and self.cluster_reviews.get(cluster.signature) is cache.review):
            self.cluster_results[cluster.signature] = (cache, images, dewarped)
            self.refresh_gallery()
            self.update_buttons()
        if cache is self.average_cache:
            self.average_images = images
            self.dewarped_averages = dewarped if calibration is self.repair_calibration else None
            self.average_error = error
            if error:
                self.average_cache = LiveAverages(self.review)
        if not error or cache.review is not self.review:
            self.queue_averages()
        self.update_average_popup()

    def update_repair_buttons(self):
        if self.average_popup is None:
            return
        enabled = self.review is not None and self.review.strip_mode and not self.busy
        self.load_calibration_button.configure(state='normal' if enabled else 'disabled')
        self.clear_calibration_button.configure(state='normal' if enabled and self.repair_calibration else 'disabled')
        self.average_export_button.configure(state='normal' if self.review is not None and not self.busy else 'disabled')

    def update_buttons(self):
        self.update_repair_buttons()
        for widget in [self.open_button, self.open_cluster_exports, self.channel_buttons[0], self.cluster_minimum,
                       self.cluster_maximum, *self.settings[:3], self.settings[6]]:
            widget.configure(state='disabled' if self.busy else 'normal')
        for widget in self.settings[3:6]:
            widget.configure(state='disabled' if self.busy or self.mode.current() != 0 else 'normal')
        for widget in (self.frame_choice, self.mode, self.cluster_choice):
            widget.configure(state='disabled' if self.busy else 'readonly')
        self.compute_box.configure(state='disabled' if self.busy else 'readonly')
        self.quality_options.configure(state='disabled' if self.busy else 'normal')
        position = self.frame_choice.current()
        selected = self.selection() is not None and self.image is not None and not self.reference_preview_active
        for widget, enabled in [(self.channel_buttons[1], self.path is not None),
                                (self.clear_button, self.fluorescence_path is not None),
                                (self.analyse_button, self.path is not None),
                                (self.quality_button, self.fluorescence_path is not None),
                                (self.auto_reference_button, self.path is not None),
                                (self.reject_reference_button, self.path is not None),
                                (self.restore_reference_button, bool(self.rejected_references)),
                                (self.suggest_button, self.path is not None and self.mode.current() == 0),
                                (self.saccade_toggle, self.mode.current() == 0),
                                (self.interleave_button, self.can_correct_interleave()),
                                (self.montage_warp_toggle, self.path is not None),
                                (self.montage_button, self.path is not None),
                                (self.analyse_clusters_button, bool(self.reference_clusters) and not self.reviewing_candidates),
                                (self.quality_clusters_button, self.fluorescence_path is not None and
                                 bool(self.reference_clusters) and not self.reviewing_candidates),
                                (self.approve_clusters_button, self.reviewing_candidates and bool(self.remaining_candidate_references())),
                                (self.export_clusters_button, not self.reviewing_candidates and any(
                                    c.signature in self.cluster_reviews for c in self.reference_clusters)),
                                (self.cluster_montage_button, not self.reviewing_candidates and sum(
                                    c.signature in self.cluster_reviews for c in self.reference_clusters) >= 2),
                                *((button, True) for button in self.gallery_buttons),
                                (self.dewarp_toggle, self.review is not None and self.review.strip_mode),
                                (self.export_button, self.review is not None),
                                (self.average_toggle, self.review is not None),
                                (self.overlay_toggle, self.image is not None and not self.reference_preview_active),
                                (self.strip_overlay_toggle, selected and self.review.strip_mode),
                                (self.landmark_button, self.landmark_allowed()),
                                (self.next_button, self.review is not None),
                                (self.mark_reviewed_button, self.review is not None and self.image is not None
                                 and not self.reference_preview_active),
                                (self.previous_frame, position > 0),
                                (self.next_frame, 0 <= position < len(self.frame_choice['values']) - 1),
                                *((button, selected) for button in self.edit_buttons)]:
            widget.configure(state='normal' if enabled and not self.busy else 'disabled')
        self.update_quality_buttons()

    @staticmethod
    def show_image(axis, image, title, limits=None):
        axis.imshow(image, cmap='gray', interpolation='nearest', clim=limits or display_limits(image))
        axis.set_title(title)
        axis.axis('off')

    @staticmethod
    def show_coverage(axis, coverage, pool):
        colors = axis.imshow(coverage, cmap='viridis', interpolation='nearest', vmin=0, vmax=max(1, pool))
        axis.set_title('Coverage map')
        axis.axis('off')
        axis.figure.colorbar(colors, ax=axis, shrink=.8, ticks=MaxNLocator(6, integer=True), label='Frames per pixel')

    def overlay_color_picker(self, parent, on_change):
        picker = ttk.Combobox(parent, textvariable=self.overlay_color, values=tuple(OVERLAY_COLORS),
                              state='readonly', width=16)
        picker.bind('<<ComboboxSelected>>', lambda event: on_change())
        return picker

    def overlay_pixels(self, reference, adjusted, limits):
        low, high = limits
        candidate = np.where(np.isfinite(adjusted), adjusted, low)
        reference = np.where(np.isfinite(reference), reference, low)
        ref_channels = np.asarray(OVERLAY_COLORS[self.overlay_color.get()], dtype=bool)
        overlay = np.where(ref_channels, reference[..., None], candidate[..., None])
        return np.clip((overlay - low) / (high - low), 0, 1)

    def draw_overlay(self, axis, reference, adjusted, title, limits):
        axis.imshow(self.overlay_pixels(reference, adjusted, limits), interpolation='nearest')
        axis.set_title(title)
        axis.axis('off')

    def close_strip_popup(self):
        self.show_strip_overlay.set(False)
        self.hide_strip_popup()

    def hide_strip_popup(self):
        self.strip_drag = None
        if self.strip_popup is not None:
            self.strip_popup.destroy()
            self.strip_popup = None

    def update_strip_popup(self, match, adjusted, limits, selected):
        if self.strip_popup is None:
            popup = self.strip_popup = tk.Toplevel(self.root)
            popup.title('Selected Strip Overlay')
            self.bind_review_shortcuts(popup)
            popup.transient(self.root)
            popup.geometry('800x245')
            popup.minsize(380, 175)
            popup.protocol('WM_DELETE_WINDOW', self.close_strip_popup)
            for key in ('s', 'S', 'Escape'):
                popup.bind(f'<KeyPress-{key}>', lambda event: self.close_strip_popup())
            ttk.Label(popup, text='Drag left or right   ·   Shift + drag up or down',
                      padding=(12, 8)).pack(fill='x')
            figure = Figure(layout='constrained')
            self.strip_axis = figure.subplots()
            self.strip_axis.axis('off')
            self.strip_artist = None
            self.strip_canvas = FigureCanvasTkAgg(figure, popup)
            widget = self.strip_canvas.get_tk_widget()
            widget.configure(cursor='fleur')
            widget.pack(fill='both', expand=True)
            widget.unbind('<Double-Button-1>')
            widget.bind('<ButtonPress-1>', self.start_strip_drag)
            widget.bind('<B1-Motion>', self.move_strip_drag)
            widget.bind('<ButtonRelease-1>', self.end_strip_drag)

        rows = slice(match.top, match.bottom)
        overlay = self.overlay_pixels(self.review.reference[rows], adjusted[rows], limits)
        if self.strip_artist is None or self.strip_artist.get_array().shape != overlay.shape:
            if self.strip_artist is not None:
                self.strip_artist.remove()
            self.strip_artist = self.strip_axis.imshow(overlay, interpolation='nearest')
        else:
            self.strip_artist.set_data(overlay)
        dx, dy = self.shift(selected, match)
        self.strip_axis.set_title(f'Frame {self.index + 1} · rows {match.top + 1}–{match.bottom} · '
                                  f'X {-dx:+.2f} px · Y {-dy:+.2f} px')
        theme_figure(self.strip_axis.figure)
        self.strip_canvas.draw_idle()

    def start_strip_drag(self, event):
        selected = self.selection()
        bounds = self.strip_axis.bbox
        widget = self.strip_canvas.get_tk_widget()
        if not self.busy and selected is not None and bounds.contains(event.x, widget.winfo_height() - event.y):
            height, width = self.strip_artist.get_array().shape[:2]
            self.strip_drag = (self.review, self.index, selected, event.x, event.y,
                               width / bounds.width, height / bounds.height)
            widget.focus_set()
        return 'break'

    def move_strip_drag(self, event):
        if self.strip_drag is not None:
            review, index, selected, x, y, sx, sy = self.strip_drag
            if review is self.review and index == self.index and selected == self.selection() and not self.busy:
                self.strip_drag = (review, index, selected, event.x, event.y, sx, sy)
                if event.state & 0x0001:  # Tk Shift modifier
                    if event.y != y:
                        self.nudge(0, (event.y - y) * sy)
                elif event.x != x:
                    self.nudge((event.x - x) * sx)
            else:
                self.strip_drag = None
        return 'break'

    def end_strip_drag(self, event):
        self.move_strip_drag(event)
        self.strip_drag = None
        return 'break'

    def draw(self):
        self.update_buttons()
        if self.reference_preview_active:
            self.hide_strip_popup()
            return
        self.figure.clear()
        if self.review is None or self.image is None:
            self.hide_strip_popup()
            axis = self.figure.subplots()
            axis.text(0.5, 0.5, 'Open paired recordings to preview the channels.',
                      ha='center', va='center', transform=axis.transAxes)
            axis.axis('off')
        else:
            review = self.review
            selected = self.selection()
            strip_overlay = self.show_strip_overlay.get() and review.strip_mode and selected is not None
            axes = self.figure.subplots(1, 2)
            limits = display_limits(review.reference)
            self.show_image(axes[0], review.reference, f'Confocal reference · {review.reference_index + 1}', limits)
            adjusted, provisional = review.render_preview(self.index, self.image, selected)
            flagged = sum(match.issue == 'Suspected saccade' for match in review.frames[self.index].matches)
            if flagged:
                note = f'\n{flagged} suspected saccade strips · review only'
            else:
                note = '\nUnaccepted areas shown for review only' if provisional else ''
            if self.show_overlay.get():
                self.draw_overlay(axes[1], review.reference, adjusted,
                                  f'Frame {self.index + 1} · {self.overlay_color.get()}{note}', limits)
            else:
                self.show_image(axes[1], adjusted, f'Confocal adjusted · {self.index + 1}{note}', limits)
            if strip_overlay:
                match = review.matches(self.index)[selected]
                self.update_strip_popup(match, adjusted, limits, selected)
            else:
                self.hide_strip_popup()
            if selected is not None:
                match = review.matches(self.index)[selected]
                dx, dy = self.shift(selected, match)
                if review.strip_mode:
                    for axis in axes:
                        axis.add_patch(Rectangle((-0.5, match.top - 0.5), review.reference.shape[1],
                                                 match.bottom - match.top, fill=False,
                                                 edgecolor='#ffbc70', linewidth=1))
                    region = f'Rows {match.top + 1}–{match.bottom}'
                else:
                    region = 'Full frame'
                self.figure.suptitle(f'{region} · X {-dx:+.2f} px · Y {-dy:+.2f} px')
        theme_figure(self.figure)
        self.canvas.draw_idle()

    def build_montage(self):
        selected = [(i, self.cluster_reviews[c.signature]) for i, c in enumerate(self.reference_clusters, 1)
                    if c.signature in self.cluster_reviews]
        if len(selected) < 2:
            self.build_exported_montage()
            return
        dewarp = self.warp_montage_references.get()
        calibration = self.repair_calibration
        source = self.path
        snapshots = []
        for i, review in selected:
            edits = {index: shifts.copy() for index, shifts in review.edits.items()}
            result = self.cluster_results.get(review.cluster.signature)
            images = counts = None
            if (result and result[0].review is review and edits == result[0].edits and not self.average_pending
                    and not dewarp):
                images = result[1]
                counts = {name: values.copy() for name, values in result[0].counts.items()}
            snapshots.append((i, review, edits, images, counts))

        def work(progress):
            labels, stacks, partners = [], [], []
            coverage = {'confocal': [], 'fluorescence': []}
            for i, review, edits, images, counts in snapshots:
                if images is None:
                    cache = LiveAverages(review)
                    images = cache.update(edits)
                    counts = cache.counts
                    if dewarp:
                        corrected = review.dewarp(cache.totals, counts, edits, calibration)
                        if corrected is not None:
                            totals, counts = corrected
                            images = {name: finish_average(total, counts[name]) for name, total in totals.items()}
                labels.append(f'Cluster {i} · ref {review.reference_index + 1}')
                stacks.append(images['confocal'])
                partners.append(images.get('fluorescence'))
                for name in coverage:
                    coverage[name].append(counts.get(name))
                progress(f'Loaded cluster {i} average')
            progress(f'Matching {len(stacks)} cluster averages')
            links = find_ao_links(stacks, partners, progress)
            accepted, pending = partition_montage_links(stacks, [None] * len(stacks), links)
            return labels, stacks, partners, accepted, pending, coverage

        self.run(work, lambda result: self.open_montage_editor(source, result), steps=2 * len(selected) + 1)

    def open_montage_editor(self, source, result):
        labels, stacks, partners, links, pending, coverage = result
        self.montage_editor = MontageEditor(self.root, source, labels, stacks, partners, links,
                                            colors=OVERLAY_COLORS, initial_color=self.overlay_color.get(),
                                            pending_links=pending, coverage=coverage, verify_overlap=True)
        if pending[self.montage_editor.model.get()]:
            self.status.configure(text='Review the two confocal tiles before approving the suggested join.')
        else:
            self.montage_editor.show_final()
            self.status.configure(text='Montage editor and Final Montage ready.')

    def build_exported_montage(self, *, any_recording=False):
        folder = filedialog.askdirectory(initialdir=self.path.parent if self.path else None,
                                         title='Choose parent folder containing the exported clusters', parent=self.root)
        if folder:
            self.open_saved_montage(Path(folder), any_recording=any_recording)

    def open_saved_montage(self, folder, *, any_recording=False):
        source = None if any_recording else self.path

        def work(progress):
            stacks, partners, folders, coverage, recording = load_exported_clusters(
                folder, source, include_coverage=True, include_source=True)
            progress(f'Matching {len(stacks)} cluster averages')
            labels = [path.name for path in folders]
            links = find_ao_links(stacks, partners, progress)
            accepted, pending = partition_montage_links(stacks, [None] * len(stacks), links)
            return recording, (labels, stacks, partners, accepted, pending, coverage)

        self.run(work, lambda result: self.open_montage_editor(*result))

    def export(self):
        self.export_review(self.review)

    def export_quality_candidate(self):
        candidate = self.selected_quality()
        if self.quality_candidate_available(candidate):
            self.export_review(candidate.review, patch_selection=candidate.patch_selection)

    def export_review(self, review, *, patch_selection=None):
        calibration = self.repair_calibration
        mode = 'quality' if review.quality else ('strips' if review.strip_mode else 'full_frame')
        base = review.path.with_name(f'{review.path.stem}_{mode}_ref{review.reference_index + 1:05d}_review')
        destination = base
        suffix = 2
        while destination.exists():
            destination = base.with_name(f'{base.name}_{suffix}')
            suffix += 1
        dewarp = self.show_dewarp.get() and review.strip_mode
        self.run(lambda progress: review.export(destination, progress, dewarp=dewarp, calibration=calibration,
                                               patch_selection=patch_selection),
                 lambda result: show_export_folder(self.status, result))


if __name__ == '__main__':
    root = tk.Tk()
    app = StripReviewApp(root)
    if len(sys.argv) in (2, 3):
        def start():
            app.load_folder(Path(sys.argv[1]))
            root.lift()
            root.focus_force()
            if len(sys.argv) == 3 and app.path is not None:
                app.open_saved_montage(Path(sys.argv[2]))

        root.after_idle(start)
    root.after_idle(lambda: app.watch_corrected_avi_exports(load_existing=len(sys.argv) == 1))
    root.mainloop()
