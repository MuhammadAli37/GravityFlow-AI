"""Particle data model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class Particle:
    """A single particle state."""

    position: np.ndarray
    velocity: np.ndarray
    lifetime: float
    size: float
    brightness: float
    color: np.ndarray
    noise_offset: np.ndarray
    opacity: float

