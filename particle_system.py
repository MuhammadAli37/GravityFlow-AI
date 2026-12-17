"""GPU-friendly particle simulation and hand interaction logic."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import AppConfig
from effects import NoiseField, generate_sphere_positions, generate_sphere_velocities
from gesture_detector import GestureResult
from hand_tracker import HandState, TrackingResult
from utils import clamp, exp_smooth, normalize_rows, normalize_vector


@dataclass(slots=True)
class ParticleStats:
    """Runtime statistics exposed to the debug overlay."""

    count: int
    alive: int
    sphere_radius: float
    sphere_speed: float
    black_hole: float
    ring_intensity: float
    beam_intensity: float
    hue: float
    radius_target: float
    radius_scale: float
    mean_particle_radius: float
    gesture: str
    gesture_confidence: float
    gesture_scores: dict[str, float]


class ParticleSystem:
    """High-performance particle simulator with hand-controlled behavior."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.count = config.particles.count
        if self.count <= 0:
            raise RuntimeError("Particle count must be greater than zero.")
        self.rng = np.random.default_rng(7)
        self.noise = NoiseField(size=config.particles.noise_grid_size, scale=config.particles.noise_scale, seed=19)

        self.positions = generate_sphere_positions(self.count, config.particles.radius, seed=11).astype(np.float32)
        self.velocities = generate_sphere_velocities(self.positions, config.particles.spawn_velocity, seed=23)
        self.lifetimes = self.rng.uniform(config.particles.lifetime_min, config.particles.lifetime_max, size=self.count).astype(np.float32)
        self.max_lifetimes = self.lifetimes.copy()
        self.sizes = self.rng.uniform(config.particles.min_size, config.particles.max_size, size=self.count).astype(np.float32)
        self.brightness = self.rng.uniform(0.55, 1.15, size=self.count).astype(np.float32)
        self.opacity = self.rng.uniform(0.38, 0.92, size=self.count).astype(np.float32)
        self.noise_offsets = self.rng.uniform(-4.0, 4.0, size=(self.count, 3)).astype(np.float32)

        base_color = np.array(config.colors.cyan, dtype=np.float32)
        self.colors = np.repeat(base_color[None, :], self.count, axis=0).astype(np.float32)

        self.render_data = np.zeros((self.count, 16), dtype=np.float32)
        self.sphere_center = np.zeros(3, dtype=np.float32)
        self.sphere_velocity = np.zeros(3, dtype=np.float32)
        self.sphere_radius_scale = 1.0
        self.sphere_radius_target = 1.0
        self.current_hue = 0.52
        self.target_hue = 0.52
        self.current_color = np.array(config.colors.cyan, dtype=np.float32)
        self.target_color = np.array(config.colors.cyan, dtype=np.float32)
        self.black_hole_strength = 0.0
        self.ring_intensity = 0.0
        self.beam_intensity = 0.0
        self.beam_direction = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        self._pinch_active = False
        self._pinch_peak = 0.0
        self._grab_active = False
        self._peace_active = False
        self._ring_phase = 0.0
        self._time = 0.0
        self._debug_last_primary: str = "unknown"
        self._active_confidence = 0.0
        self._active_scores = {
            "open_palm": 0.0,
            "closed_fist": 0.0,
            "pinch": 0.0,
            "peace": 0.0,
            "pointing": 0.0,
            "thumbs_up": 0.0,
            "grab": 0.0,
        }
        self._effect_amounts = self._active_scores.copy()
        self.debug_mode = False
        self._debug_count = min(1000, self.count)
        self._pack_render_data()
        self._print_startup_diagnostics()

    @property
    def render_count(self) -> int:
        """Number of point vertices the renderer should draw this frame."""

        return self._debug_count if self.debug_mode else self.count

    def _print_startup_diagnostics(self) -> None:
        """Print the requested particle existence proof exactly once."""

        print("Particle count:", self.count)
        print("positions.shape:", self.positions.shape)
        print("positions dtype:", self.positions.dtype)
        print("positions min/max:", float(self.positions.min()), float(self.positions.max()))
        print("first 5 positions:")
        print(self.positions[:5])
        print("positions finite:", bool(np.isfinite(self.positions).all()))

    def set_debug_mode(self, enabled: bool) -> None:
        """Toggle a fixed, opaque particle sphere used to isolate rendering."""

        enabled = bool(enabled)
        if enabled == self.debug_mode:
            return
        self.debug_mode = enabled
        if not enabled:
            self.reset()
            return

        rng = np.random.default_rng(101)
        theta = rng.uniform(0.0, np.pi * 2.0, self._debug_count).astype(np.float32)
        cos_phi = rng.uniform(-1.0, 1.0, self._debug_count).astype(np.float32)
        sin_phi = np.sqrt(np.maximum(0.0, 1.0 - cos_phi * cos_phi)).astype(np.float32)
        radius = np.float32(1.35)
        debug_positions = np.column_stack(
            (
                radius * sin_phi * np.cos(theta),
                radius * sin_phi * np.sin(theta),
                radius * cos_phi,
            )
        ).astype(np.float32)
        indices = slice(0, self._debug_count)
        self.positions[indices] = debug_positions
        self.velocities[indices] = 0.0
        self.lifetimes[indices] = 1.0
        self.max_lifetimes[indices] = 1.0
        self.sizes[indices] = 1.0
        self.brightness[indices] = 1.0
        self.opacity[indices] = 1.0
        self.noise_offsets[indices] = 0.0
        self.colors[indices] = 1.0
        self.sphere_center[:] = 0.0
        self.sphere_velocity[:] = 0.0
        self.sphere_radius_scale = 1.35
        self.sphere_radius_target = 1.35
        self.black_hole_strength = 0.0
        self.ring_intensity = 0.0
        self.beam_intensity = 0.0
        self._debug_last_primary = "particle_debug"
        self._active_confidence = 1.0
        self._active_scores = {name: 0.0 for name in self._active_scores}
        self._effect_amounts = self._active_scores.copy()
        self._pack_render_data()
        print(f"Particle debug mode ON: rendering {self._debug_count} fixed opaque white particles")

    def validate_runtime(self) -> None:
        """Validate particle buffers and CPU-side state before rendering starts."""

        if self.count != self.render_data.shape[0]:
            raise RuntimeError("Particle render buffer row count does not match particle count.")
        if self.render_data.shape[1] != 16:
            raise RuntimeError("Particle render buffer must contain exactly 16 float components per particle.")
        if self.render_data.dtype != np.float32:
            raise RuntimeError("Particle render buffer must use float32 dtype.")
        if not self.render_data.flags.c_contiguous:
            raise RuntimeError("Particle render buffer must be contiguous in memory.")
        required_vectors = (
            ("positions", self.positions, (self.count, 3)),
            ("velocities", self.velocities, (self.count, 3)),
            ("sizes", self.sizes, (self.count,)),
            ("brightness", self.brightness, (self.count,)),
            ("opacity", self.opacity, (self.count,)),
            ("noise_offsets", self.noise_offsets, (self.count, 3)),
            ("colors", self.colors, (self.count, 3)),
        )
        for name, array, shape in required_vectors:
            if array.shape != shape:
                raise RuntimeError(f"Particle system validation failed: {name} has shape {array.shape}, expected {shape}.")
            if array.dtype != np.float32:
                raise RuntimeError(f"Particle system validation failed: {name} must use float32 dtype.")
            if not np.isfinite(array).all():
                raise RuntimeError(f"Particle system validation failed: {name} contains non-finite values.")
        if self.noise._curl.shape != (self.config.particles.noise_grid_size, self.config.particles.noise_grid_size, self.config.particles.noise_grid_size, 3):
            raise RuntimeError("Particle noise field has an unexpected curl-field shape.")
        if not np.isfinite(self.sphere_center).all():
            raise RuntimeError("Particle system validation failed: sphere center contains non-finite values.")
        if not np.isfinite(self.sphere_velocity).all():
            raise RuntimeError("Particle system validation failed: sphere velocity contains non-finite values.")
        if int(np.count_nonzero(self.lifetimes > 0.0)) <= 0:
            raise RuntimeError("Particle system validation failed: no live particles are present.")

    def reset(self) -> None:
        """Reset particle state to the startup sphere."""

        self.positions = generate_sphere_positions(self.count, self.config.particles.radius, seed=11).astype(np.float32)
        self.velocities = generate_sphere_velocities(self.positions, self.config.particles.spawn_velocity, seed=23)
        self.lifetimes = self.rng.uniform(self.config.particles.lifetime_min, self.config.particles.lifetime_max, size=self.count).astype(np.float32)
        self.max_lifetimes = self.lifetimes.copy()
        self.sizes = self.rng.uniform(self.config.particles.min_size, self.config.particles.max_size, size=self.count).astype(np.float32)
        self.brightness = self.rng.uniform(0.55, 1.15, size=self.count).astype(np.float32)
        self.opacity = self.rng.uniform(0.38, 0.92, size=self.count).astype(np.float32)
        self.noise_offsets = self.rng.uniform(-4.0, 4.0, size=(self.count, 3)).astype(np.float32)
        self.current_color[:] = self.config.colors.cyan
        self.target_color[:] = self.config.colors.cyan
        self.current_hue = 0.52
        self.target_hue = 0.52
        self.sphere_center[:] = 0.0
        self.sphere_velocity[:] = 0.0
        self.sphere_radius_scale = 1.0
        self.sphere_radius_target = 1.0
        self.black_hole_strength = 0.0
        self.ring_intensity = 0.0
        self.beam_intensity = 0.0
        self._pinch_active = False
        self._pinch_peak = 0.0
        self._grab_active = False
        self._peace_active = False
        self._ring_phase = 0.0
        self._debug_last_primary = "unknown"
        self._active_confidence = 0.0
        self._active_scores = {name: 0.0 for name in self._active_scores}
        self._effect_amounts = self._active_scores.copy()
        self._pack_render_data()

    @staticmethod
    def _hand_to_world(hand: HandState) -> np.ndarray:
        """Map MediaPipe normalized coordinates into a centered world space."""

        center = hand.palm_center.astype(np.float32)
        # Camera frames are mirrored before tracking and rendering, so keeping
        # normalized X preserves intuitive screen-left/screen-right movement.
        x = (center[0] - 0.5) * 3.0
        y = (0.5 - center[1]) * 2.5
        # Image-scale proximity is more stable than MediaPipe's relative Z.
        z = -0.10 + 0.55 * hand.proximity
        return np.array([x, y, z], dtype=np.float32)

    @staticmethod
    def _landmark_to_world(hand: HandState, index: int) -> np.ndarray:
        point = hand.smoothed_landmarks[index]
        return np.array(
            [
                (point[0] - 0.5) * 3.0,
                (0.5 - point[1]) * 2.5,
                -0.10 + 0.55 * hand.proximity,
            ],
            dtype=np.float32,
        )

    def _choose_primary_hand(self, hands: dict[str, HandState]) -> HandState | None:
        if not hands:
            return None
        preferred = None
        if "Right" in hands and "Left" in hands:
            preferred = hands["Right"] if hands["Right"].tracking_score >= hands["Left"].tracking_score else hands["Left"]
        else:
            preferred = next(iter(hands.values()))
        return preferred

    def _apply_gesture_effects(self, gestures: dict[str, GestureResult], hand: HandState | None, dt: float) -> None:
        self.target_color = np.array(self.config.colors.cyan, dtype=np.float32)
        self.target_hue = 0.52
        gesture = gestures.get(hand.label) if hand is not None else None
        if hand is None or gesture is None:
            self._debug_last_primary = "unknown"
            self._active_confidence = 0.0
            self._active_scores = {name: 0.0 for name in self._active_scores}
            self._effect_amounts = self._active_scores.copy()
            self.black_hole_strength = max(0.0, self.black_hole_strength - dt * 6.0)
            self.ring_intensity = max(0.0, self.ring_intensity - dt * 8.0)
            self.beam_intensity = max(0.0, self.beam_intensity - dt * 10.0)
            self.sphere_radius_target = 1.0
            self._grab_active = False
            self._peace_active = False
            if self._pinch_active:
                radial = normalize_rows(self.positions - self.sphere_center[None, :])
                self.velocities += radial * (4.0 + 6.0 * self._pinch_peak)
                self._pinch_active = False
                self._pinch_peak = 0.0
                self.black_hole_strength = 0.0
            radius_alpha = 1.0 - np.exp(-7.0 * dt)
            self.sphere_radius_scale += (self.sphere_radius_target - self.sphere_radius_scale) * radius_alpha
            color_alpha = 1.0 - np.exp(-5.0 * dt)
            self.current_color += (self.target_color - self.current_color) * color_alpha
            return

        active_gesture = gesture.gesture
        active_confidence = float(gesture.confidence)
        stable_scores = gesture.stable_scores.as_dict()
        self._debug_last_primary = active_gesture
        self._active_confidence = active_confidence
        self._active_scores = {
            name: float(stable_scores.get(name, 0.0))
            for name in self._active_scores
        }
        # Physical effects are exclusive to the stabilized winning gesture.
        # The exact stable score that reached ParticleSystem drives its strength.
        active_level = clamp(
            max(active_confidence, self._active_scores.get(active_gesture, 0.0)),
            0.0,
            1.0,
        )
        open_amt = active_level if active_gesture == "open_palm" else 0.0
        fist_amt = active_level if active_gesture == "closed_fist" else 0.0
        pinch_amt = active_level if active_gesture == "pinch" else 0.0
        peace_amt = active_level if active_gesture == "peace" else 0.0
        thumb_amt = active_level if active_gesture == "thumbs_up" else 0.0
        grab_amt = active_level if active_gesture == "grab" else 0.0
        point_amt = active_level if active_gesture == "pointing" else 0.0
        self._effect_amounts = {
            "open_palm": open_amt,
            "closed_fist": fist_amt,
            "pinch": pinch_amt,
            "peace": peace_amt,
            "pointing": point_amt,
            "thumbs_up": thumb_amt,
            "grab": grab_amt,
        }

        self.sphere_radius_target = 1.0 + 0.55 * open_amt - 0.38 * fist_amt
        if pinch_amt > 0.0:
            self.black_hole_strength = max(self.black_hole_strength, pinch_amt * 2.35)
        else:
            self.black_hole_strength = max(0.0, self.black_hole_strength - dt * 6.0)
        if peace_amt > 0.0:
            self.ring_intensity = max(self.ring_intensity, peace_amt * 2.25)
        else:
            self.ring_intensity = max(0.0, self.ring_intensity - dt * 8.0)
        if point_amt > 0.0:
            self.beam_intensity = max(self.beam_intensity, point_amt * 2.10)
        else:
            self.beam_intensity = max(0.0, self.beam_intensity - dt * 10.0)
        radius_alpha = 1.0 - np.exp(-8.5 * dt)
        self.sphere_radius_scale = clamp(
            self.sphere_radius_scale + (self.sphere_radius_target - self.sphere_radius_scale) * radius_alpha,
            0.58,
            1.92,
        )

        if thumb_amt > 0.2:
            self.target_hue = 0.12
            self.target_color = np.array(self.config.colors.gold, dtype=np.float32)

        if grab_amt > 0.45:
            self._grab_active = True
        elif self._grab_active and grab_amt < 0.22:
            self._grab_active = False

        if peace_amt > 0.35:
            if not self._peace_active:
                self._ring_phase = 0.0
            self._peace_active = True
            self._ring_phase = (self._ring_phase + dt * 0.72) % 1.0
        else:
            self._peace_active = False

        self._pinch_peak = max(self._pinch_peak, pinch_amt)
        if self._pinch_active and pinch_amt < 0.24:
            radial = normalize_rows(self.positions - self.sphere_center[None, :])
            impulse_strength = 4.0 + 6.0 * self._pinch_peak
            self.velocities += (radial * impulse_strength).astype(np.float32)
            self.black_hole_strength = 0.0
            self._pinch_peak = 0.0
        if pinch_amt > 0.50:
            self._pinch_active = True
        elif pinch_amt < 0.24:
            self._pinch_active = False

        if hand and point_amt > 0.35:
            self.beam_direction = normalize_vector(self._landmark_to_world(hand, 8) - self.sphere_center, fallback=np.array([0.0, 1.0, 0.0], dtype=np.float32))
        elif point_amt < 0.15:
            self.beam_direction = exp_smooth(self.beam_direction, np.array([0.0, 1.0, 0.0], dtype=np.float32), 0.08)

        color_speed = 12.0 if thumb_amt > 0.2 else 5.0
        color_alpha = 1.0 - np.exp(-color_speed * dt)
        self.current_hue += (self.target_hue - self.current_hue) * color_alpha
        self.current_color += (self.target_color - self.current_color) * color_alpha

    def _respawn(self, indices: np.ndarray) -> None:
        if indices.size == 0:
            return
        spawn_radius = self.config.particles.radius * self.sphere_radius_scale
        shell = generate_sphere_positions(indices.size, spawn_radius, seed=int(self.rng.integers(1, 1_000_000)))
        self.positions[indices] = self.sphere_center[None, :] + shell.astype(np.float32)
        self.velocities[indices] = generate_sphere_velocities(shell, self.config.particles.spawn_velocity, seed=int(self.rng.integers(1, 1_000_000)))
        self.lifetimes[indices] = self.rng.uniform(self.config.particles.lifetime_min, self.config.particles.lifetime_max, size=indices.size).astype(np.float32)
        self.max_lifetimes[indices] = self.lifetimes[indices]
        self.sizes[indices] = self.rng.uniform(self.config.particles.min_size, self.config.particles.max_size, size=indices.size).astype(np.float32)
        self.brightness[indices] = self.rng.uniform(0.62, 1.25, size=indices.size).astype(np.float32)
        self.opacity[indices] = self.rng.uniform(0.42, 0.94, size=indices.size).astype(np.float32)
        self.noise_offsets[indices] = self.rng.uniform(-4.0, 4.0, size=(indices.size, 3)).astype(np.float32)
        self.colors[indices] = self.current_color[None, :]

    def _beam_particles(self, hand: HandState | None) -> None:
        if hand is None or self.beam_intensity <= 0.05:
            return

        beam_count = int(self.count * 0.13 * clamp(self.beam_intensity, 0.0, 1.0))
        if beam_count <= 0:
            return

        indices = np.arange(beam_count)
        start = self.sphere_center
        fingertip = self._landmark_to_world(hand, 8)
        direction = normalize_vector(fingertip - start, fallback=np.array([0.0, 1.0, 0.0], dtype=np.float32))
        end = fingertip + direction * 0.65
        t = np.linspace(0.0, 1.0, beam_count, dtype=np.float32)[:, None]
        line = start[None, :] * (1.0 - t) + end[None, :] * t
        jitter = self.rng.normal(0.0, 0.022, size=line.shape).astype(np.float32)
        self.positions[indices] = line + jitter
        self.velocities[indices] = direction[None, :] * (2.5 + 2.0 * self.beam_intensity)
        self.brightness[indices] = 2.2
        self.opacity[indices] = 1.0
        self.sizes[indices] = np.linspace(self.config.particles.max_size, self.config.particles.max_size * 1.45, beam_count, dtype=np.float32)
        self.colors[indices] = np.array(self.config.colors.cyan, dtype=np.float32)

    def _ring_particles(self, hand: HandState | None) -> None:
        """Write an expanding screen-facing ring after common sphere physics."""

        if hand is None or self.ring_intensity <= 0.05:
            return
        ring_count = int(self.count * 0.14 * clamp(self.ring_intensity, 0.0, 1.0))
        if ring_count <= 0:
            return

        indices = np.arange(self.count - ring_count, self.count)
        angles = np.linspace(0.0, np.pi * 2.0, ring_count, endpoint=False, dtype=np.float32)
        shell_radius = self.config.particles.radius * self.sphere_radius_scale
        ring_radius = shell_radius * (0.30 + 1.25 * self._ring_phase)
        ring = np.column_stack(
            (
                np.cos(angles) * ring_radius,
                np.sin(angles) * ring_radius,
                self.rng.normal(0.0, 0.018, ring_count),
            )
        ).astype(np.float32)
        self.positions[indices] = self.sphere_center[None, :] + ring
        self.velocities[indices] = normalize_rows(ring) * 2.2
        self.brightness[indices] = 2.2
        self.opacity[indices] = 1.0
        self.sizes[indices] = self.config.particles.max_size * 1.35
        self.colors[indices] = np.array(self.config.colors.violet, dtype=np.float32)

    def update(self, dt: float, tracking: TrackingResult, gestures: dict[str, GestureResult]) -> ParticleStats:
        """Advance the simulation by one frame."""

        self._time += dt
        if self.debug_mode:
            self._pack_render_data()
            return ParticleStats(
                count=self._debug_count,
                alive=self._debug_count,
                sphere_radius=1.35,
                sphere_speed=0.0,
                black_hole=0.0,
                ring_intensity=0.0,
                beam_intensity=0.0,
                hue=float(self.current_hue),
                radius_target=1.35,
                radius_scale=1.35,
                mean_particle_radius=1.35,
                gesture="particle_debug",
                gesture_confidence=1.0,
                gesture_scores=self._active_scores.copy(),
            )
        primary_hand = self._choose_primary_hand(tracking.hands)
        previous_radius_scale = float(self.sphere_radius_scale)
        previous_center = self.sphere_center.copy()
        self._apply_gesture_effects(gestures, primary_hand, dt)

        if primary_hand is not None:
            center_target = self._hand_to_world(primary_hand)
        else:
            center_target = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        grab_amt = self._effect_amounts["grab"]
        if primary_hand is not None and self._grab_active:
            follow_alpha = 1.0 - np.exp(-(12.0 + 8.0 * grab_amt) * dt)
            self.sphere_center += (center_target - self.sphere_center) * follow_alpha
            self.sphere_velocity *= float(np.exp(-16.0 * dt))
        else:
            follow_strength = 5.0 if primary_hand is None else 15.0
            follow_damping = 5.5 if primary_hand is None else 8.0
            spring = (center_target - self.sphere_center) * follow_strength
            self.sphere_velocity += spring * dt
            self.sphere_velocity *= float(np.exp(-follow_damping * dt))
            self.sphere_center += self.sphere_velocity * dt

        center_delta = self.sphere_center - previous_center
        if self._grab_active:
            # Grab moves the whole coherent sphere with the palm immediately.
            self.positions += center_delta[None, :]

        # Radius scale is applied directly to CPU particle positions. Previously
        # it only changed a spring target, allowing noise and gesture forces to
        # hide or overshoot the requested visual radius.
        if previous_radius_scale > 1e-5:
            scale_ratio = float(self.sphere_radius_scale / previous_radius_scale)
            rel_to_center = self.positions - self.sphere_center[None, :]
            self.positions = self.sphere_center[None, :] + rel_to_center * scale_ratio
            radius_delta_speed = (
                (self.sphere_radius_scale - previous_radius_scale)
                * self.config.particles.radius
                / max(dt, 1e-4)
            )
            self.velocities += normalize_rows(rel_to_center) * (radius_delta_speed * 0.42)

        shell_radius = self.config.particles.radius * self.sphere_radius_scale
        rel = self.positions - self.sphere_center[None, :]
        dist = np.linalg.norm(rel, axis=1, keepdims=True)
        dist_safe = np.maximum(dist, 1e-5)
        radial = rel / dist_safe
        desired = radial * shell_radius
        pinch_amt = self._effect_amounts["pinch"]
        shell_coherence = 1.0 - 0.82 * pinch_amt
        spring_force = (desired - rel) * (self.config.particles.spring_strength * shell_coherence)

        curl_sample = self.noise.sample_vector(self.positions * 0.45 + self.noise_offsets * 0.12 + self._time * 0.22)
        scalar_sample = self.noise.sample_scalar(self.positions * 0.35 + self.noise_offsets * 0.08 - self._time * 0.15)
        curl_force = curl_sample * self.config.particles.curl_strength
        noise_force = curl_sample * (scalar_sample[:, None] * self.config.particles.noise_strength)
        gravity = np.array([0.0, -self.config.particles.gravity_strength, 0.0], dtype=np.float32)

        velocity_norm = np.linalg.norm(self.velocities, axis=1, keepdims=True)
        damping = self.config.particles.damping - np.clip(velocity_norm * 0.01, 0.0, 0.03)
        self.velocities *= damping

        self.velocities += (spring_force + curl_force + noise_force + gravity[None, :]) * dt

        if primary_hand is not None:
            pinch_world = 0.5 * (
                self._landmark_to_world(primary_hand, 4)
                + self._landmark_to_world(primary_hand, 8)
            )
            delta = self.positions - pinch_world[None, :]
            hand_dist = np.linalg.norm(delta, axis=1, keepdims=True)
            hand_dir = delta / np.maximum(hand_dist, 1e-6)

            if pinch_amt > 0.06:
                swirl_axis = normalize_vector(primary_hand.palm_normal, fallback=np.array([0.0, 0.0, 1.0], dtype=np.float32))
                swirl = np.cross(swirl_axis[None, :], hand_dir)
                attraction_falloff = 1.0 / (0.28 + hand_dist * hand_dist)
                attract = -hand_dir * attraction_falloff * (self.config.particles.attraction_strength * 2.25)
                self.velocities += swirl * (10.0 * pinch_amt * dt)
                self.velocities += attract * pinch_amt * dt
                position_alpha = 1.0 - np.exp(-7.5 * pinch_amt * dt)
                attraction_weight = np.clip(attraction_falloff / 2.2, 0.0, 1.0)
                self.positions += (-delta) * (position_alpha * attraction_weight)

        self.positions += self.velocities * dt
        self.lifetimes -= dt

        if pinch_amt <= 0.06:
            # Keep ordinary sphere particles visibly on the requested shell.
            # Signature ring/beam particles are written later and are exempt.
            coherent_rel = self.positions - self.sphere_center[None, :]
            coherent_dist = np.linalg.norm(coherent_rel, axis=1, keepdims=True)
            coherent_radial = coherent_rel / np.maximum(coherent_dist, 1e-5)
            shell_alpha = 1.0 - np.exp(-13.0 * dt)
            self.positions += coherent_radial * (shell_radius - coherent_dist) * shell_alpha
            radial_velocity = np.sum(self.velocities * coherent_radial, axis=1, keepdims=True)
            self.velocities -= coherent_radial * radial_velocity * (shell_alpha * 0.72)

        # Mild orbital pull back to the shell keeps the sphere coherent.
        current_dist = np.linalg.norm(self.positions - self.sphere_center[None, :], axis=1)
        shell_error = np.abs(current_dist - shell_radius)
        self.brightness = np.clip(self.brightness + (0.5 - shell_error) * dt * 0.8, 0.35, 2.0)
        self.opacity = np.clip(self.opacity + (0.7 - shell_error) * dt * 0.22, self.config.particles.opacity_floor, 1.0)

        # Respawn dead or escaped particles.
        out_of_bounds = current_dist > shell_radius * 2.8
        if pinch_amt > 0.06:
            # Pinch deliberately pulls particles away from the sphere shell.
            out_of_bounds[:] = False
        dead = self.lifetimes <= 0.0
        respawn = np.where(out_of_bounds | dead)[0]
        self._respawn(respawn)

        # Time-varying color waves and sphere breathing.
        wave = 0.35 + 0.65 * (0.5 + 0.5 * np.sin(self._time * 1.6 + np.linalg.norm(self.positions - self.sphere_center[None, :], axis=1) * 2.8))
        self.brightness = np.clip(self.brightness * wave.astype(np.float32), 0.28, 2.2)
        self.opacity = np.clip(self.opacity * (0.88 + 0.12 * wave.astype(np.float32)), self.config.particles.opacity_floor, 1.0)
        particle_color_alpha = 1.0 - np.exp(-7.5 * dt)
        self.colors += (self.current_color[None, :] - self.colors) * particle_color_alpha

        # These signature shapes are written last so shell correction, noise,
        # and damping cannot erase them before the renderer upload.
        self._ring_particles(primary_hand)
        self._beam_particles(primary_hand)

        self._pack_render_data()
        if not np.isfinite(self.positions).all():
            raise RuntimeError("Particle update produced non-finite positions.")
        if not np.isfinite(self.velocities).all():
            raise RuntimeError("Particle update produced non-finite velocities.")
        if not np.isfinite(self.render_data).all():
            raise RuntimeError("Particle update produced non-finite render data.")
        alive = int(np.count_nonzero(self.lifetimes > 0.0))
        sphere_speed = float(np.linalg.norm(self.sphere_velocity))
        mean_particle_radius = float(
            np.mean(np.linalg.norm(self.positions - self.sphere_center[None, :], axis=1))
        )
        return ParticleStats(
            count=self.count,
            alive=alive,
            sphere_radius=float(shell_radius),
            sphere_speed=sphere_speed,
            black_hole=float(self.black_hole_strength),
            ring_intensity=float(self.ring_intensity),
            beam_intensity=float(self.beam_intensity),
            hue=float(self.current_hue),
            radius_target=float(self.sphere_radius_target),
            radius_scale=float(self.sphere_radius_scale),
            mean_particle_radius=mean_particle_radius,
            gesture=self._debug_last_primary,
            gesture_confidence=float(self._active_confidence),
            gesture_scores=self._active_scores.copy(),
        )

    def _pack_render_data(self) -> None:
        """Pack particle state into a contiguous float buffer for OpenGL."""

        self.render_data[:, 0:3] = self.positions
        self.render_data[:, 3] = self.lifetimes
        self.render_data[:, 4:7] = self.velocities
        self.render_data[:, 7] = self.sizes
        self.render_data[:, 8:11] = self.colors
        self.render_data[:, 11] = self.brightness
        self.render_data[:, 12:15] = self.noise_offsets
        self.render_data[:, 15] = self.opacity

    def debug_snapshot(self) -> dict[str, np.ndarray | int]:
        """Capture a small, stable snapshot for runtime diagnostics."""

        first_positions = self.positions[:5].copy()
        average_position = self.positions.mean(axis=0).astype(np.float32)
        alive = int(np.count_nonzero(self.lifetimes > 0.0))
        return {
            "count": int(self.render_count),
            "alive": alive,
            "sphere_center": self.sphere_center.copy(),
            "average_position": average_position,
            "first_positions": first_positions,
        }
