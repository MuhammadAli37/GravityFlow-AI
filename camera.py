"""Threaded webcam capture with adaptive resolution fallback."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from config import CameraConfig


@dataclass(slots=True)
class CameraFrame:
    """A captured camera frame."""

    image: np.ndarray
    timestamp: float


class Camera:
    """Threaded camera capture wrapper."""

    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self._capture: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._running = False
        self._frame: CameraFrame | None = None
        self._frame_count = 0
        self._total_frame_count = 0
        self._fps_window_start = 0.0
        self._measured_fps = 0.0
        self._resolution_index = 0
        self._backend_name = "unknown"
        self._last_frame_timestamp = 0.0
        self._logger = logging.getLogger("gravity.camera")

    @property
    def fps(self) -> float:
        return self._measured_fps

    @property
    def is_open(self) -> bool:
        return self._capture is not None and self._capture.isOpened()

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def total_frame_count(self) -> int:
        return self._total_frame_count

    @property
    def last_frame_timestamp(self) -> float:
        return self._last_frame_timestamp

    @property
    def last_frame_age(self) -> float:
        if self._last_frame_timestamp <= 0.0:
            return float("inf")
        return max(time.perf_counter() - self._last_frame_timestamp, 0.0)

    def _candidate_backends(self) -> list[tuple[str, int]]:
        candidates: list[tuple[str, int]] = []
        for name in ("CAP_DSHOW", "CAP_MSMF", "CAP_V4L2", "CAP_ANY"):
            backend = getattr(cv2, name, None)
            if backend is None:
                continue
            candidates.append((name, int(backend)))
        seen: set[int] = set()
        ordered: list[tuple[str, int]] = []
        for name, backend in candidates:
            if backend in seen:
                continue
            seen.add(backend)
            ordered.append((name, backend))
        return ordered

    def _prime_capture(self, timeout_seconds: float = 1.25) -> CameraFrame | None:
        if self._capture is None:
            return None

        deadline = time.perf_counter() + timeout_seconds
        while time.perf_counter() < deadline:
            ok, frame = self._capture.read()
            if ok and frame is not None:
                if self.config.mirror_mode:
                    frame = cv2.flip(frame, 1)
                return CameraFrame(image=frame, timestamp=time.perf_counter())
            time.sleep(0.01)
        return None

    def validate_runtime(self) -> None:
        """Validate that the capture device is live before rendering starts."""

        if self._capture is None or not self._capture.isOpened():
            raise RuntimeError("Camera capture is not open.")
        if self._thread is None or not self._thread.is_alive():
            raise RuntimeError("Camera reader thread is not running.")
        if self._frame is None:
            raise RuntimeError("Camera has not produced a frame yet.")
        if not self.config.fallback_resolutions:
            raise RuntimeError("Camera fallback resolution list is empty.")

    def start(self) -> None:
        """Open the camera and start the worker thread."""

        if self._running:
            return
        if not self.config.fallback_resolutions:
            raise RuntimeError("Camera fallback resolution list is empty.")
        if self.config.target_fps <= 0:
            raise RuntimeError("Camera target FPS must be greater than zero.")

        last_error: str | None = None
        for backend_name, backend in self._candidate_backends():
            capture = cv2.VideoCapture(self.config.device_index, backend)
            if not capture.isOpened():
                capture.release()
                last_error = f"{backend_name}: open failed"
                continue

            self._capture = capture
            self._backend_name = backend_name
            self._apply_resolution(*self._current_resolution())
            self._capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._capture.set(cv2.CAP_PROP_FPS, float(self.config.target_fps))
            primed = self._prime_capture()
            if primed is None:
                self._capture.release()
                self._capture = None
                last_error = f"{backend_name}: no frames delivered during warmup"
                continue

            with self._lock:
                self._frame = primed
            self._last_frame_timestamp = primed.timestamp
            self._running = True
            self._fps_window_start = time.perf_counter()
            self._frame_count = 0
            self._total_frame_count = 1
            self._thread = threading.Thread(target=self._reader_loop, name="camera-reader", daemon=True)
            self._thread.start()
            frame_height, frame_width = primed.image.shape[:2]
            self._logger.info(
                "Camera connected: device=%s backend=%s frame=%sx%s dtype=%s range=%d..%d",
                self.config.device_index,
                self._backend_name,
                frame_width,
                frame_height,
                primed.image.dtype,
                int(primed.image.min()),
                int(primed.image.max()),
            )
            return

        raise RuntimeError(f"Unable to open webcam or capture frames. Last error: {last_error or 'unknown'}")

    def _current_resolution(self) -> tuple[int, int]:
        return self.config.fallback_resolutions[min(self._resolution_index, len(self.config.fallback_resolutions) - 1)]

    def _apply_resolution(self, width: int, height: int) -> None:
        if self._capture is None:
            return
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))

    def _maybe_adapt_resolution(self) -> None:
        if not self.config.adaptive_fps or self._capture is None:
            return

        if self._measured_fps >= self.config.target_fps * 0.82:
            return

        if self._resolution_index >= len(self.config.fallback_resolutions) - 1:
            return

        self._resolution_index += 1
        self._apply_resolution(*self._current_resolution())
        self._fps_window_start = time.perf_counter()
        self._frame_count = 0

    def _reader_loop(self) -> None:
        if self._capture is None:
            raise RuntimeError("Camera capture thread started without an open capture device.")

        while self._running:
            ok, frame = self._capture.read()
            if not ok or frame is None:
                time.sleep(0.002)
                continue

            if self.config.mirror_mode:
                frame = cv2.flip(frame, 1)

            timestamp = time.perf_counter()
            with self._lock:
                self._frame = CameraFrame(image=frame, timestamp=timestamp)
            self._last_frame_timestamp = timestamp

            self._frame_count += 1
            self._total_frame_count += 1
            elapsed = timestamp - self._fps_window_start
            if elapsed >= 1.0:
                self._measured_fps = self._frame_count / elapsed
                self._fps_window_start = timestamp
                self._frame_count = 0
                self._maybe_adapt_resolution()

    def read(self) -> CameraFrame | None:
        """Return the most recent frame."""

        with self._lock:
            return self._frame

    def stop(self) -> None:
        """Stop capture and release the camera."""

        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._capture is not None:
            self._capture.release()
            self._capture = None
