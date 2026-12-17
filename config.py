"""Application configuration for the hand-controlled particle sphere."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class CameraConfig:
    """Camera capture settings."""

    width: int = 1920
    height: int = 1080
    target_fps: int = 60
    mirror_mode: bool = True
    device_index: int = 0
    adaptive_fps: bool = True
    tracking_width: int = 640
    min_detection_confidence: float = 0.45
    min_tracking_confidence: float = 0.45
    fallback_resolutions: tuple[tuple[int, int], ...] = (
        (1920, 1080),
        (1600, 900),
        (1280, 720),
        (960, 540),
    )


@dataclass(slots=True)
class GestureThresholds:
    """Thresholds used by gesture recognition."""

    open_palm_openness: float = 0.62
    closed_fist_openness: float = 0.32
    pinch_distance: float = 0.24
    peace_index_middle: float = 0.62
    peace_ring_pinky: float = 0.42
    thumb_up_vertical: float = 0.52
    pointing_index: float = 0.62
    grab_openness: float = 0.52
    stable_history: int = 5
    confidence_hysteresis: float = 0.08


@dataclass(slots=True)
class ColorPalette:
    """Base palette used to tint the sphere."""

    deep_space: tuple[float, float, float] = (0.015, 0.02, 0.03)
    star_white: tuple[float, float, float] = (0.92, 0.96, 1.0)
    cyan: tuple[float, float, float] = (0.30, 0.95, 0.95)
    azure: tuple[float, float, float] = (0.20, 0.55, 1.0)
    amber: tuple[float, float, float] = (1.0, 0.76, 0.35)
    gold: tuple[float, float, float] = (1.0, 0.85, 0.42)
    mint: tuple[float, float, float] = (0.45, 1.0, 0.72)
    violet: tuple[float, float, float] = (0.60, 0.48, 1.0)
    black_hole: tuple[float, float, float] = (0.02, 0.02, 0.03)


@dataclass(slots=True)
class ParticleConfig:
    """Particle system parameters."""

    count: int = 10000
    radius: float = 1.0
    shell_thickness: float = 0.18
    point_scale: float = 18.0
    min_size: float = 1.5
    max_size: float = 9.0
    base_brightness: float = 1.0
    glow_strength: float = 2.2
    bloom_strength: float = 1.4
    motion_blur_decay: float = 0.90
    damping: float = 0.965
    spring_strength: float = 8.0
    noise_strength: float = 0.48
    curl_strength: float = 0.62
    gravity_strength: float = 0.04
    attraction_strength: float = 7.0
    repulsion_strength: float = 6.5
    sphere_follow_strength: float = 10.0
    sphere_follow_damping: float = 0.86
    opacity_floor: float = 0.08
    lifetime_min: float = 2.0
    lifetime_max: float = 7.0
    spawn_velocity: float = 0.9
    background_star_count: int = 220
    background_fog_strength: float = 0.38
    noise_grid_size: int = 24
    noise_scale: float = 1.2


@dataclass(slots=True)
class RenderConfig:
    """Renderer and window settings."""

    window_width: int = 1920
    window_height: int = 1080
    fps_limit: int = 60
    debug_key: str = "D"
    particle_debug_key: str = "P"
    title: str = "Gravity Sphere"
    vsync: bool = True
    background_color: tuple[float, float, float] = (0.012, 0.015, 0.022)


@dataclass(slots=True)
class SmoothingConfig:
    """Interpolation factors for tracking and rendering."""

    landmark_alpha: float = 0.32
    palm_alpha: float = 0.28
    velocity_alpha: float = 0.24
    gesture_alpha: float = 0.22
    sphere_alpha: float = 0.18
    color_alpha: float = 0.16


@dataclass(slots=True)
class AppConfig:
    """Top-level application configuration."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    gestures: GestureThresholds = field(default_factory=GestureThresholds)
    particles: ParticleConfig = field(default_factory=ParticleConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    smoothing: SmoothingConfig = field(default_factory=SmoothingConfig)
    colors: ColorPalette = field(default_factory=ColorPalette)


DEFAULT_CONFIG = AppConfig()
