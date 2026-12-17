"""Gesture classification with confidence scoring and temporal stability."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from config import AppConfig
from hand_tracker import HandState
from utils import clamp, normalize_vector, smoothstep


GestureName = Literal["open_palm", "closed_fist", "pinch", "peace", "thumbs_up", "grab", "pointing", "unknown"]


@dataclass(slots=True)
class GestureScores:
    """Confidence scores for supported gestures."""

    open_palm: float = 0.0
    closed_fist: float = 0.0
    pinch: float = 0.0
    peace: float = 0.0
    thumbs_up: float = 0.0
    grab: float = 0.0
    pointing: float = 0.0
    unknown: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "open_palm": self.open_palm,
            "closed_fist": self.closed_fist,
            "pinch": self.pinch,
            "peace": self.peace,
            "thumbs_up": self.thumbs_up,
            "grab": self.grab,
            "pointing": self.pointing,
            "unknown": self.unknown,
        }


@dataclass(slots=True)
class GestureResult:
    """Temporal gesture state for one hand."""

    label: str
    gesture: GestureName
    confidence: float
    scores: GestureScores
    stable_scores: GestureScores


@dataclass(slots=True)
class _GestureHistory:
    scores: deque[GestureScores]
    last_gesture: GestureName = "unknown"


class GestureDetector:
    """Scores gestures and stabilizes them over time."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        if self.config.gestures.stable_history <= 0:
            raise RuntimeError("Gesture history length must be greater than zero.")
        self._history: dict[str, _GestureHistory] = {}

    def _history_for(self, label: str) -> _GestureHistory:
        history = self._history.get(label)
        if history is None:
            history = _GestureHistory(scores=deque(maxlen=self.config.gestures.stable_history))
            self._history[label] = history
        return history

    def _finger_extended(self, hand: HandState, finger: str) -> float:
        """Score a finger from joint straightness and palm-relative reach."""

        indices = {
            "thumb": (1, 2, 3, 4),
            "index": (5, 6, 7, 8),
            "middle": (9, 10, 11, 12),
            "ring": (13, 14, 15, 16),
            "pinky": (17, 18, 19, 20),
        }[finger]
        lm = hand.smoothed_landmarks
        mcp, pip, dip, tip = (lm[index] for index in indices)
        palm_center = lm[[0, 5, 9, 13, 17]].mean(axis=0)
        palm_size = float(np.linalg.norm(lm[5] - lm[17]) + 1e-6)
        segments = (pip - mcp, dip - pip, tip - dip)
        path_length = sum(float(np.linalg.norm(segment)) for segment in segments) + 1e-6
        straightness = float(np.linalg.norm(tip - mcp)) / path_length
        alignment = 0.5 * (
            float(np.dot(normalize_vector(segments[0]), normalize_vector(segments[1])))
            + float(np.dot(normalize_vector(segments[1]), normalize_vector(segments[2])))
        )
        tip_reach = float(np.linalg.norm(tip - palm_center)) / palm_size
        pip_reach = float(np.linalg.norm(pip - palm_center)) / palm_size

        if finger == "thumb":
            straight_score = smoothstep(0.62, 0.94, straightness)
            reach_score = smoothstep(0.62, 1.32, tip_reach)
            return float(np.clip(0.58 * straight_score + 0.42 * reach_score, 0.0, 1.0))

        straight_score = smoothstep(0.66, 0.96, straightness)
        alignment_score = smoothstep(0.25, 0.92, alignment)
        radial_score = smoothstep(-0.10, 0.38, tip_reach - pip_reach)
        return float(np.clip(0.42 * straight_score + 0.30 * alignment_score + 0.28 * radial_score, 0.0, 1.0))

    def _thumb_vertical(self, hand: HandState) -> float:
        tip = hand.smoothed_landmarks[4]
        mcp = hand.smoothed_landmarks[2]
        direction = normalize_vector((tip - mcp)[:2], fallback=np.array([0.0, -1.0], dtype=np.float32))
        screen_up_alignment = float(np.dot(direction, np.array([0.0, -1.0], dtype=np.float32)))
        return float(smoothstep(0.20, 0.88, screen_up_alignment) * self._finger_extended(hand, "thumb"))

    def score(self, hand: HandState) -> GestureScores:
        """Compute raw gesture scores for a hand."""

        thumb = self._finger_extended(hand, "thumb")
        index = self._finger_extended(hand, "index")
        middle = self._finger_extended(hand, "middle")
        ring = self._finger_extended(hand, "ring")
        pinky = self._finger_extended(hand, "pinky")
        openness = clamp(hand.openness, 0.0, 1.5)
        pinch = 1.0 - smoothstep(self.config.gestures.pinch_distance, self.config.gestures.pinch_distance * 2.1, hand.pinch_distance)

        finger_mean = float(np.mean([index, middle, ring, pinky]))
        folded_mean = float(np.mean([1.0 - index, 1.0 - middle, 1.0 - ring, 1.0 - pinky]))
        open_shape = smoothstep(self.config.gestures.open_palm_openness - 0.20, self.config.gestures.open_palm_openness + 0.14, openness)
        open_palm = open_shape * (0.18 + 0.82 * (0.12 * thumb + 0.88 * finger_mean)) * (1.0 - 0.35 * pinch)

        fist_shape = 1.0 - smoothstep(self.config.gestures.closed_fist_openness - 0.06, self.config.gestures.closed_fist_openness + 0.14, openness)
        closed_fist = fist_shape * (0.28 + 0.72 * folded_mean)

        pinch_score = pinch * (0.72 + 0.28 * max(index, thumb))
        extended_pair = min(index, middle)
        folded_pair = min(1.0 - ring, 1.0 - pinky)
        peace = smoothstep(self.config.gestures.peace_index_middle - 0.20, self.config.gestures.peace_index_middle + 0.14, extended_pair) * smoothstep(
            self.config.gestures.peace_ring_pinky - 0.12,
            self.config.gestures.peace_ring_pinky + 0.18,
            folded_pair,
        ) * (1.0 - 0.45 * pinch)

        other_folded = float(np.mean([1.0 - index, 1.0 - middle, 1.0 - ring, 1.0 - pinky]))
        thumb_vertical = self._thumb_vertical(hand)
        thumb_up = smoothstep(self.config.gestures.thumb_up_vertical - 0.18, self.config.gestures.thumb_up_vertical + 0.18, thumb_vertical) * smoothstep(
            0.48, 0.84, other_folded
        )
        closed_fist *= 1.0 - 0.72 * thumb_up

        partial_close = smoothstep(0.16, 0.34, openness) * (1.0 - smoothstep(self.config.gestures.grab_openness, self.config.gestures.grab_openness + 0.22, openness))
        grab = partial_close * (0.32 + 0.68 * folded_mean)

        pointing = smoothstep(self.config.gestures.pointing_index - 0.20, self.config.gestures.pointing_index + 0.14, index) * smoothstep(
            0.48, 0.82, float(np.mean([1.0 - middle, 1.0 - ring, 1.0 - pinky]))
        ) * (1.0 - 0.40 * pinch)

        scores = GestureScores(
            open_palm=float(np.clip(open_palm, 0.0, 1.0)),
            closed_fist=float(np.clip(closed_fist, 0.0, 1.0)),
            pinch=float(np.clip(pinch_score, 0.0, 1.0)),
            peace=float(np.clip(peace, 0.0, 1.0)),
            thumbs_up=float(np.clip(thumb_up, 0.0, 1.0)),
            grab=float(np.clip(grab, 0.0, 1.0)),
            pointing=float(np.clip(pointing, 0.0, 1.0)),
            unknown=0.18,
        )
        return scores

    def _stabilize(self, label: str, scores: GestureScores) -> GestureResult:
        history = self._history_for(label)
        history.scores.append(scores)

        aggregate = {key: 0.0 for key in scores.as_dict().keys()}
        weight_sum = 0.0
        # Oldest-to-newest iteration with increasing weights makes new poses
        # take control quickly; the previous reverse order favored stale frames.
        for idx, sample in enumerate(history.scores, start=1):
            weight = float(idx)
            weight_sum += weight
            sample_dict = sample.as_dict()
            for key, value in sample_dict.items():
                aggregate[key] += weight * value

        for key in aggregate:
            aggregate[key] /= max(weight_sum, 1e-6)

        stable_scores = GestureScores(**aggregate)
        gesture_name, confidence = max(stable_scores.as_dict().items(), key=lambda item: item[1])
        gesture = gesture_name if gesture_name != "unknown" and confidence >= 0.34 else "unknown"

        if history.last_gesture != "unknown" and gesture != history.last_gesture:
            last_score = stable_scores.as_dict().get(history.last_gesture, 0.0)
            if confidence < last_score + self.config.gestures.confidence_hysteresis:
                gesture = history.last_gesture
                confidence = last_score

        history.last_gesture = gesture
        return GestureResult(label=label, gesture=gesture, confidence=float(confidence), scores=scores, stable_scores=stable_scores)

    def update(self, hands: dict[str, HandState]) -> dict[str, GestureResult]:
        """Update all gestures for visible hands."""

        results: dict[str, GestureResult] = {}
        for label, hand in hands.items():
            raw_scores = self.score(hand)
            results[label] = self._stabilize(label, raw_scores)
        visible = set(hands)
        for label in tuple(self._history):
            if label not in visible:
                del self._history[label]
        return results
