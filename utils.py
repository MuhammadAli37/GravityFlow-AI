"""Shared numerical and visual helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


def clamp(value: float, minimum: float, maximum: float) -> float:
    """Clamp a scalar to a range."""

    return max(minimum, min(maximum, value))


def lerp(a: float, b: float, t: float) -> float:
    """Linear interpolation."""

    return a + (b - a) * t


def lerp_vec(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Vector interpolation."""

    return a + (b - a) * t


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    """Smooth Hermite interpolation."""

    t = clamp((x - edge0) / (edge1 - edge0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def normalize_vector(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    """Normalize a vector with a safe fallback."""

    norm = float(np.linalg.norm(v))
    if norm <= 1e-8:
        if fallback is None:
            return np.zeros_like(v)
        return fallback.copy()
    return v / norm


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    """Normalize an array of vectors row-wise."""

    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(lengths, 1e-8)


def exp_smooth(current: np.ndarray, target: np.ndarray, alpha: float) -> np.ndarray:
    """Exponential smoothing for numpy arrays."""

    return current + (target - current) * alpha


def hsv_to_rgb(h: float, s: float, v: float) -> tuple[float, float, float]:
    """Convert HSV to RGB."""

    h = h % 1.0
    i = int(h * 6.0)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    i %= 6
    if i == 0:
        return v, t, p
    if i == 1:
        return q, v, p
    if i == 2:
        return p, v, t
    if i == 3:
        return p, q, v
    if i == 4:
        return t, p, v
    return v, p, q


def golden_spiral_sphere(count: int, radius: float, seed: int = 1234) -> np.ndarray:
    """Generate an even distribution of points on a sphere."""

    rng = np.random.default_rng(seed)
    indices = np.arange(count, dtype=np.float32)
    phi = np.arccos(1.0 - 2.0 * (indices + 0.5) / count)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * (indices + rng.random(count, dtype=np.float32) * 0.02)
    x = np.cos(theta) * np.sin(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(phi)
    return np.stack((x, y, z), axis=1) * radius


def spherical_to_cartesian(theta: np.ndarray, phi: np.ndarray, radius: float) -> np.ndarray:
    """Convert spherical coordinates to Cartesian coordinates."""

    x = radius * np.cos(theta) * np.sin(phi)
    y = radius * np.sin(theta) * np.sin(phi)
    z = radius * np.cos(phi)
    return np.stack((x, y, z), axis=-1)


@dataclass(slots=True)
class RollingStats:
    """Lightweight running statistics container."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def add(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    @property
    def variance(self) -> float:
        if self.count < 2:
            return 0.0
        return self.m2 / (self.count - 1)

