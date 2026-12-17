"""MediaPipe hand tracking and hand-state feature extraction."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.framework.formats import landmark_pb2

from config import AppConfig
from utils import exp_smooth, normalize_vector

try:
    from mediapipe import solutions as mp_solutions
except Exception:  # pragma: no cover - fallback for packaging edge cases
    from mediapipe.python import solutions as mp_solutions


HandLabel = Literal["Left", "Right"]
LOGGER = logging.getLogger("gravity.hand_tracker")


@dataclass(slots=True)
class HandState:
    """Processed and smoothed hand state."""

    label: HandLabel
    tracking_score: float
    landmarks: np.ndarray
    smoothed_landmarks: np.ndarray
    palm_center: np.ndarray
    palm_normal: np.ndarray
    finger_directions: dict[str, np.ndarray]
    rotation_matrix: np.ndarray
    openness: float
    pinch_distance: float
    hand_scale: float
    proximity: float
    palm_velocity: np.ndarray
    handedness_confidence: float


@dataclass(slots=True)
class TrackingResult:
    """All hand states detected for a frame."""

    hands: dict[HandLabel, HandState] = field(default_factory=dict)
    timestamp: float = 0.0
    frame_shape: tuple[int, int] = (0, 0)
    tracking_frame_shape: tuple[int, int] = (0, 0)


class HandTracker:
    """Extracts robust hand features from MediaPipe Hands."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._closed = False
        try:
            self._hands = mp_solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                model_complexity=1,
                min_detection_confidence=self.config.camera.min_detection_confidence,
                min_tracking_confidence=self.config.camera.min_tracking_confidence,
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to initialize MediaPipe Hands: {exc}") from exc
        self._smooth_landmarks: dict[HandLabel, np.ndarray] = {}
        self._smooth_palm: dict[HandLabel, np.ndarray] = {}
        self._smooth_velocity: dict[HandLabel, np.ndarray] = {}
        self._smooth_scale: dict[HandLabel, float] = {}
        self._smooth_proximity: dict[HandLabel, float] = {}
        self._last_timestamp: dict[HandLabel, float] = {}
        self._last_log_time = 0.0
        self._last_logged_hand_count = -1

    @staticmethod
    def _lm_array(hand_landmarks: mp.framework.formats.landmark_pb2.NormalizedLandmarkList) -> np.ndarray:
        coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark], dtype=np.float32)
        return coords

    @staticmethod
    def _validate_mediapipe_support() -> None:
        if not hasattr(mp_solutions, "hands") or not hasattr(mp_solutions.hands, "Hands"):
            raise RuntimeError("MediaPipe Hands API is unavailable.")
        if not hasattr(mp_solutions, "drawing_utils"):
            raise RuntimeError("MediaPipe drawing_utils API is unavailable.")
        if not hasattr(mp_solutions.drawing_utils, "draw_landmarks"):
            raise RuntimeError("MediaPipe drawing_utils.draw_landmarks is unavailable.")

    def validate_runtime(self) -> None:
        """Validate the MediaPipe runtime surface before the main loop starts."""

        self._validate_mediapipe_support()
        if self._hands is None:
            raise RuntimeError("MediaPipe Hands was not created successfully.")
        if self._closed:
            raise RuntimeError("MediaPipe Hands has already been closed.")

    def _compute_basis(self, landmarks: np.ndarray) -> np.ndarray:
        wrist = landmarks[0]
        index_mcp = landmarks[5]
        middle_mcp = landmarks[9]
        pinky_mcp = landmarks[17]
        x_axis = normalize_vector(index_mcp - pinky_mcp, fallback=np.array([1.0, 0.0, 0.0], dtype=np.float32))
        y_axis = normalize_vector(middle_mcp - wrist, fallback=np.array([0.0, 1.0, 0.0], dtype=np.float32))
        z_axis = normalize_vector(np.cross(x_axis, y_axis), fallback=np.array([0.0, 0.0, 1.0], dtype=np.float32))
        y_axis = normalize_vector(np.cross(z_axis, x_axis), fallback=y_axis)
        return np.stack((x_axis, y_axis, z_axis), axis=0)

    def _handedness_to_label(self, classification: str) -> HandLabel:
        return "Left" if classification == "Left" else "Right"

    def _compute_finger_directions(self, landmarks: np.ndarray) -> dict[str, np.ndarray]:
        finger_pairs = {
            "thumb": (2, 4),
            "index": (5, 8),
            "middle": (9, 12),
            "ring": (13, 16),
            "pinky": (17, 20),
        }
        directions: dict[str, np.ndarray] = {}
        for name, (base_idx, tip_idx) in finger_pairs.items():
            directions[name] = normalize_vector(landmarks[tip_idx] - landmarks[base_idx])
        return directions

    @staticmethod
    def _extension_geometry(landmarks: np.ndarray, indices: tuple[int, int, int, int], palm_center: np.ndarray, palm_span: float) -> float:
        """Measure extension using straightness and radial reach, independent of image rotation."""

        mcp, pip, dip, tip = (landmarks[index] for index in indices)
        segments = (pip - mcp, dip - pip, tip - dip)
        path_length = sum(float(np.linalg.norm(segment)) for segment in segments) + 1e-6
        straightness = float(np.linalg.norm(tip - mcp)) / path_length
        joint_alignment = 0.5 * (
            float(np.dot(normalize_vector(segments[0]), normalize_vector(segments[1])))
            + float(np.dot(normalize_vector(segments[1]), normalize_vector(segments[2])))
        )
        tip_reach = float(np.linalg.norm(tip - palm_center)) / palm_span
        pip_reach = float(np.linalg.norm(pip - palm_center)) / palm_span
        radial_progress = (tip_reach - pip_reach + 0.10) / 0.48
        score = (
            0.42 * np.clip((straightness - 0.66) / 0.30, 0.0, 1.0)
            + 0.30 * np.clip((joint_alignment - 0.25) / 0.70, 0.0, 1.0)
            + 0.28 * np.clip(radial_progress, 0.0, 1.0)
        )
        return float(np.clip(score, 0.0, 1.0))

    def _compute_openness(self, landmarks: np.ndarray) -> float:
        palm_center = landmarks[[0, 5, 9, 13, 17]].mean(axis=0)
        palm_span = float(np.linalg.norm(landmarks[5] - landmarks[17]) + 1e-6)
        fingers = [
            self._extension_geometry(landmarks, indices, palm_center, palm_span)
            for indices in ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
        ]
        thumb_path = sum(float(np.linalg.norm(landmarks[b] - landmarks[a])) for a, b in ((1, 2), (2, 3), (3, 4))) + 1e-6
        thumb_straight = float(np.linalg.norm(landmarks[4] - landmarks[1])) / thumb_path
        thumb_reach = float(np.linalg.norm(landmarks[4] - palm_center)) / palm_span
        thumb = 0.55 * np.clip((thumb_straight - 0.62) / 0.34, 0.0, 1.0) + 0.45 * np.clip((thumb_reach - 0.62) / 0.72, 0.0, 1.0)
        return float(np.clip(0.12 * thumb + 0.22 * sum(fingers), 0.0, 1.0))

    def _compute_pinch(self, landmarks: np.ndarray) -> float:
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        palm_span = float(np.linalg.norm(landmarks[5] - landmarks[17]) + 1e-6)
        distance = np.linalg.norm(thumb_tip - index_tip) / palm_span
        return float(np.clip(distance, 0.0, 1.5))

    @staticmethod
    def _compute_hand_scale(landmarks: np.ndarray) -> float:
        """Return a pose-resistant hand size in normalized image coordinates."""

        xy = landmarks[:, :2]
        palm_width = float(np.linalg.norm(xy[5] - xy[17]))
        palm_length = float(np.linalg.norm(xy[0] - xy[9]))
        palm_box = xy[[0, 5, 9, 13, 17]]
        box_size = float(np.linalg.norm(palm_box.max(axis=0) - palm_box.min(axis=0)))
        return 0.42 * palm_width + 0.38 * palm_length + 0.20 * box_size

    def _maybe_log(self, result: TrackingResult) -> None:
        hand_count = len(result.hands)
        count_changed = hand_count != self._last_logged_hand_count
        if not count_changed and result.timestamp - self._last_log_time < 1.0:
            return
        self._last_log_time = result.timestamp
        self._last_logged_hand_count = hand_count
        if not result.hands:
            LOGGER.info("Hands detected: 0")
            return
        LOGGER.info("Hands detected: %d", hand_count)
        for hand in result.hands.values():
            LOGGER.info(
                "Hand label=%s landmarks=%d tracking_score=%.3f palm_center=(%.3f, %.3f, %.3f) openness=%.3f pinch_distance=%.3f hand_scale=%.3f proximity=%.3f",
                hand.label,
                hand.landmarks.shape[0],
                hand.tracking_score,
                *hand.palm_center,
                hand.openness,
                hand.pinch_distance,
                hand.hand_scale,
                hand.proximity,
            )

    def process(self, frame_bgr: np.ndarray, timestamp: float) -> TrackingResult:
        """Process a BGR frame and return up to two hand states."""

        if self._closed:
            raise RuntimeError("MediaPipe Hands has already been closed.")
        if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise RuntimeError(f"Invalid camera frame passed to hand tracking: shape={getattr(frame_bgr, 'shape', None)}")

        original_shape = frame_bgr.shape[:2]
        tracking_frame = frame_bgr
        max_width = max(320, int(self.config.camera.tracking_width))
        if frame_bgr.shape[1] > max_width:
            scale = max_width / float(frame_bgr.shape[1])
            tracking_frame = cv2.resize(frame_bgr, (max_width, max(1, int(round(frame_bgr.shape[0] * scale)))), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(tracking_frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)
        output = TrackingResult(
            timestamp=timestamp,
            frame_shape=original_shape,
            tracking_frame_shape=tracking_frame.shape[:2],
        )
        if results.multi_hand_landmarks is None or results.multi_handedness is None:
            self._maybe_log(output)
            return output

        if len(results.multi_hand_landmarks) != len(results.multi_handedness):
            LOGGER.warning(
                "MediaPipe returned %d landmark sets but %d handedness records",
                len(results.multi_hand_landmarks),
                len(results.multi_handedness),
            )

        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            if not handedness.classification:
                LOGGER.warning("Ignoring a hand because MediaPipe provided no handedness classification")
                continue
            label = self._handedness_to_label(handedness.classification[0].label)
            score = float(handedness.classification[0].score)
            landmarks = self._lm_array(hand_landmarks)
            if landmarks.shape != (21, 3):
                LOGGER.warning("Ignoring %s hand with invalid landmark shape %s", label, landmarks.shape)
                continue

            smooth = self._smooth_landmarks.get(label)
            if smooth is None:
                smooth = landmarks.copy()
            else:
                smooth = exp_smooth(smooth, landmarks, self.config.smoothing.landmark_alpha)
            self._smooth_landmarks[label] = smooth

            palm_center = smooth[[0, 5, 9, 13, 17]].mean(axis=0)
            prev_palm = self._smooth_palm.get(label)
            smooth_palm = prev_palm
            if smooth_palm is None:
                smooth_palm = palm_center.copy()
            else:
                smooth_palm = exp_smooth(smooth_palm, palm_center, self.config.smoothing.palm_alpha)
            self._smooth_palm[label] = smooth_palm

            last_ts = self._last_timestamp.get(label, timestamp)
            dt = max(timestamp - last_ts, 1e-4)
            if prev_palm is None:
                raw_velocity = np.zeros(3, dtype=np.float32)
            else:
                raw_velocity = (smooth_palm - prev_palm) / dt
            smooth_vel = self._smooth_velocity.get(label)
            if smooth_vel is None:
                smooth_vel = raw_velocity.copy()
            else:
                smooth_vel = exp_smooth(smooth_vel, raw_velocity, self.config.smoothing.velocity_alpha)
            self._smooth_velocity[label] = smooth_vel
            self._last_timestamp[label] = timestamp

            palm_normal = normalize_vector(np.cross(smooth[5] - smooth[0], smooth[17] - smooth[0]), fallback=np.array([0.0, 0.0, 1.0], dtype=np.float32))
            finger_dirs = self._compute_finger_directions(smooth)
            rotation_matrix = self._compute_basis(smooth)
            openness = self._compute_openness(smooth)
            pinch_distance = self._compute_pinch(smooth)
            raw_scale = self._compute_hand_scale(smooth)
            hand_scale = self._smooth_scale.get(label, raw_scale)
            hand_scale += (raw_scale - hand_scale) * 0.24
            self._smooth_scale[label] = hand_scale
            raw_proximity = float(np.clip((hand_scale - 0.105) / (0.34 - 0.105), 0.0, 1.0))
            proximity = self._smooth_proximity.get(label, raw_proximity)
            proximity += (raw_proximity - proximity) * 0.20
            self._smooth_proximity[label] = proximity

            output.hands[label] = HandState(
                label=label,
                tracking_score=score,
                landmarks=landmarks,
                smoothed_landmarks=smooth,
                palm_center=smooth_palm.astype(np.float32),
                palm_normal=palm_normal.astype(np.float32),
                finger_directions=finger_dirs,
                rotation_matrix=rotation_matrix.astype(np.float32),
                openness=openness,
                pinch_distance=pinch_distance,
                hand_scale=float(hand_scale),
                proximity=float(proximity),
                palm_velocity=smooth_vel.astype(np.float32),
                handedness_confidence=score,
            )

        self._maybe_log(output)
        return output

    @staticmethod
    def _draw_text_box(
        frame_bgr: np.ndarray,
        lines: list[str],
        origin: tuple[int, int],
        color: tuple[int, int, int],
        font_scale: float,
    ) -> None:
        """Draw readable status text with a dark background."""

        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = max(1, int(round(font_scale * 2.0)))
        line_height = max(22, int(round(30 * font_scale)))
        padding = max(6, int(round(8 * font_scale)))
        text_sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in lines]
        box_width = max(size[0] for size in text_sizes) + padding * 2
        box_height = line_height * len(lines) + padding
        frame_height, frame_width = frame_bgr.shape[:2]
        x = int(np.clip(origin[0], 0, max(0, frame_width - box_width - 1)))
        y = int(np.clip(origin[1], box_height, max(box_height, frame_height - 1)))
        roi = frame_bgr[y - box_height : y, x : x + box_width]
        dark_panel = np.empty_like(roi)
        dark_panel[:] = (5, 8, 12)
        cv2.addWeighted(dark_panel, 0.72, roi, 0.28, 0.0, dst=roi)
        cv2.rectangle(frame_bgr, (x, y - box_height), (x + box_width, y), color, max(1, thickness))
        baseline_y = y - box_height + line_height
        for index, line in enumerate(lines):
            cv2.putText(
                frame_bgr,
                line,
                (x + padding, baseline_y + index * line_height),
                font,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA,
            )

    def draw_overlay(
        self,
        display_frame: np.ndarray,
        tracking: TrackingResult,
        gesture_info: dict[str, tuple[str, float]],
    ) -> np.ndarray:
        """Draw MediaPipe landmarks and recognition state onto a display-only frame.

        The caller owns ``display_frame``. The camera frame passed to ``process`` is
        never modified, so MediaPipe continues to receive an unannotated BGR image.
        """

        if display_frame is None or display_frame.ndim != 3 or display_frame.shape[2] != 3:
            raise RuntimeError("Hand overlay requires a three-channel BGR display frame.")

        frame_height, frame_width = display_frame.shape[:2]
        font_scale = float(np.clip(frame_width / 1280.0, 0.62, 1.15))
        if not tracking.hands:
            self._draw_text_box(
                display_frame,
                ["NO HAND DETECTED", "Hands: 0"],
                (max(12, int(frame_width * 0.025)), max(70, int(frame_height * 0.10))),
                (40, 80, 255),
                font_scale,
            )
            return display_frame

        self._draw_text_box(
            display_frame,
            ["HAND DETECTED", f"Hands: {len(tracking.hands)}"],
            (max(12, int(frame_width * 0.025)), max(70, int(frame_height * 0.10))),
            (70, 255, 120),
            font_scale,
        )

        landmark_spec = mp_solutions.drawing_utils.DrawingSpec(
            color=(40, 255, 255),
            thickness=max(2, int(round(frame_width / 640.0))),
            circle_radius=max(3, int(round(frame_width / 480.0))),
        )
        connection_spec = mp_solutions.drawing_utils.DrawingSpec(
            color=(255, 150, 40),
            thickness=max(2, int(round(frame_width / 640.0))),
            circle_radius=2,
        )

        for hand in tracking.hands.values():
            landmark_list = landmark_pb2.NormalizedLandmarkList()
            for x, y, z in hand.smoothed_landmarks:
                landmark = landmark_list.landmark.add()
                landmark.x = float(x)
                landmark.y = float(y)
                landmark.z = float(z)

            mp_solutions.drawing_utils.draw_landmarks(
                display_frame,
                landmark_list,
                mp_solutions.hands.HAND_CONNECTIONS,
                landmark_drawing_spec=landmark_spec,
                connection_drawing_spec=connection_spec,
            )

            xy = np.clip(hand.smoothed_landmarks[:, :2], 0.0, 1.0)
            min_x = int(np.min(xy[:, 0]) * frame_width)
            min_y = int(np.min(xy[:, 1]) * frame_height)
            gesture, confidence = gesture_info.get(hand.label, ("unknown", 0.0))
            label_y = max(58, min_y - max(12, int(12 * font_scale)))
            self._draw_text_box(
                display_frame,
                [hand.label, f"Gesture: {gesture}", f"Confidence: {confidence:.2f}"],
                (min_x, label_y),
                (70, 255, 120),
                font_scale * 0.82,
            )

        return display_frame

    def close(self) -> None:
        """Release MediaPipe resources."""

        if self._closed:
            return
        hands = getattr(self, "_hands", None)
        if hands is not None and hasattr(hands, "close"):
            hands.close()
        self._closed = True
