"""Reusable recording preview decoder with a bounded cache of display-sized frames."""
from collections import OrderedDict
from pathlib import Path
import threading
import cv2
import tifffile


class PreviewReader:
    def __init__(self, max_bytes=64 * 1024 * 1024, max_side=768):
        self.max_bytes, self.max_side = max_bytes, max_side
        self.cache = OrderedDict()
        self.cache_bytes = 0
        self.capture = None
        self.tiff = None
        self.path = None
        self.lock = threading.Lock()

    def get(self, path, index, cancelled=None):
        with self.lock:
            path = str(Path(path).resolve())
            if index < 0:
                raise ValueError('Frame must be at least 1.')
            if path != self.path:
                self._close()
                if Path(path).suffix.lower() in ('.tif', '.tiff'):
                    self.tiff = tifffile.TiffFile(path)
                else:
                    self.capture = cv2.VideoCapture(path)
                    if not self.capture.isOpened():
                        self._close()
                        raise ValueError(f'Cannot open AVI: {path}')
                self.path = path
            if index in self.cache:
                self.cache.move_to_end(index)
                return self.cache[index]
            if cancelled and cancelled():
                return None
            if self.tiff is not None:
                if index >= len(self.tiff.pages):
                    raise ValueError(f'Reference frame {index + 1} is unavailable.')
                frame = self.tiff.pages[index].asarray()
            else:
                frame = self._read_avi(index, cancelled)
                if frame is None:
                    return None
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            scale = min(1, self.max_side / max(image.shape))
            if scale < 1:
                image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if image.nbytes <= self.max_bytes:
                while self.cache and self.cache_bytes + image.nbytes > self.max_bytes:
                    _, old = self.cache.popitem(last=False)
                    self.cache_bytes -= old.nbytes
                self.cache[index] = image
                self.cache_bytes += image.nbytes
            return image

    def _read_avi(self, index, cancelled):
        position = int(self.capture.get(cv2.CAP_PROP_POS_FRAMES))
        if position != index:
            if 0 <= index - position <= 4:
                for _ in range(index - position):
                    if not self.capture.grab():
                        raise ValueError(f'Reference frame {index + 1} is unavailable.')
            elif not self.capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                self.capture.release()
                self.capture = cv2.VideoCapture(self.path)
                for _ in range(index):
                    if cancelled and cancelled():
                        return None
                    if not self.capture.grab():
                        raise ValueError(f'Reference frame {index + 1} is unavailable.')
        ok, frame = self.capture.read()
        if not ok:
            raise ValueError(f'Reference frame {index + 1} is unavailable.')
        return frame

    def _close(self):
        if self.capture is not None:
            self.capture.release()
        if self.tiff is not None:
            self.tiff.close()
            self.tiff = None
        self.capture = self.path = None
        self.cache.clear()
        self.cache_bytes = 0

    def close(self):
        with self.lock:
            self._close()
