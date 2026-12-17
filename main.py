"""Application entry point."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import cv2
import glfw
import numpy as np

from camera import Camera
from config import DEFAULT_CONFIG
from gesture_detector import GestureDetector, GestureResult
from camera import CameraFrame
from hand_tracker import HandState, HandTracker, TrackingResult
from particle_system import ParticleSystem
from renderer import Renderer


LOGGER = logging.getLogger("gravity")


@dataclass(slots=True)
class RuntimeState:
    debug: bool = False
    particle_debug: bool = False
    last_debug_toggle: bool = False
    last_tracking: TrackingResult | None = None
    last_gestures: dict[str, GestureResult] = field(default_factory=dict)
    last_processed_frame_timestamp: float = -1.0
    last_cpu_sample_time: float = 0.0
    last_cpu_process_time: float = 0.0
    last_audit_time: float = 0.0
    last_logged_hand_count: int = -1
    last_logged_frame_count: int = -1
    last_display_frame: np.ndarray | None = None


def build_debug_lines(
    fps: float,
    camera_fps: float,
    renderer_name: str,
    tracking: TrackingResult,
    particle_stats,
    particle_snapshot: dict[str, np.ndarray | int],
    draw_count: int,
    cpu_percent: float,
    frame_ms: float,
    camera_position: np.ndarray | None,
    camera_target: np.ndarray | None,
    hand_position: np.ndarray | None,
    primary_hand: HandState | None,
    primary_gesture: GestureResult | None,
) -> list[str]:
    """Create overlay text lines."""

    primary_label = primary_hand.label if primary_hand is not None else "None"
    primary_gesture_name = primary_gesture.gesture if primary_gesture is not None else "unknown"
    gesture_confidence = primary_gesture.confidence if primary_gesture is not None else 0.0
    openness = primary_hand.openness if primary_hand is not None else 0.0
    pinch_distance = primary_hand.pinch_distance if primary_hand is not None else 0.0
    hand_scale = primary_hand.hand_scale if primary_hand is not None else 0.0
    proximity = primary_hand.proximity if primary_hand is not None else 0.0
    palm_center = primary_hand.palm_center if primary_hand is not None else None
    scores = particle_stats.gesture_scores
    lines = [
        f"FPS: {fps:5.1f}   Camera: {camera_fps:5.1f}",
        f"Hands: {len(tracking.hands)}   Landmarks: {sum(hand.landmarks.shape[0] for hand in tracking.hands.values())}",
        f"Tracking frame: {tracking.tracking_frame_shape[1]}x{tracking.tracking_frame_shape[0]} (RGB)",
        f"Primary hand: {primary_label}",
        f"Gesture: {primary_gesture_name}   Confidence: {gesture_confidence:0.3f}",
        f"Scores Open: {scores['open_palm']:0.2f}  Fist: {scores['closed_fist']:0.2f}  Pinch: {scores['pinch']:0.2f}",
        f"Scores Peace: {scores['peace']:0.2f}  Point: {scores['pointing']:0.2f}  Thumb: {scores['thumbs_up']:0.2f}  Grab: {scores['grab']:0.2f}",
        f"Openness: {openness:0.3f}   Pinch distance: {pinch_distance:0.3f}",
        f"Hand proximity: {proximity:0.3f}   Scale: {hand_scale:0.3f}",
        f"Palm X/Y/Z: {_format_vec3(palm_center)}",
        f"Sphere center: {_format_vec3(particle_snapshot['sphere_center'])}",
        f"Particle Count: {particle_snapshot['count']}   Alive: {particle_snapshot['alive']}   Draw Count: {draw_count}",
        f"Average particle position: {_format_vec3(particle_snapshot['average_position'])}",
        f"Camera Position: {_format_vec3(camera_position)}",
        f"Camera Target: {_format_vec3(camera_target)}",
        f"Hand Position: {_format_vec3(hand_position)}",
        f"Particles: {particle_stats.alive}/{particle_stats.count}",
        f"Sphere target/current: {particle_stats.radius_target:0.2f} / {particle_stats.radius_scale:0.2f}   Mean rendered: {particle_stats.mean_particle_radius:0.2f}",
        f"Effects Pinch: {particle_stats.black_hole:0.2f}  Ring: {particle_stats.ring_intensity:0.2f}  Beam: {particle_stats.beam_intensity:0.2f}",
        f"Sphere radius: {particle_stats.sphere_radius:0.2f}   Speed: {particle_stats.sphere_speed:0.2f}",
        f"CPU: {cpu_percent:0.1f}%   GPU frame: {frame_ms:0.2f} ms",
        f"Renderer: {renderer_name}",
    ]
    return lines


def _sample_cpu_percent(state: RuntimeState) -> float:
    """Estimate process CPU usage without external dependencies."""

    now_wall = time.perf_counter()
    now_cpu = time.process_time()
    if state.last_cpu_sample_time <= 0.0:
        state.last_cpu_sample_time = now_wall
        state.last_cpu_process_time = now_cpu
        return 0.0

    wall_delta = max(now_wall - state.last_cpu_sample_time, 1e-6)
    cpu_delta = max(now_cpu - state.last_cpu_process_time, 0.0)
    state.last_cpu_sample_time = now_wall
    state.last_cpu_process_time = now_cpu
    return float((cpu_delta / wall_delta) * 100.0)


def _format_vec3(vec: np.ndarray | None) -> str:
    if vec is None:
        return "None"
    return "(" + ", ".join(f"{float(value):0.3f}" for value in vec.tolist()) + ")"


def _format_positions(points: np.ndarray | None, limit: int = 5) -> str:
    if points is None or points.size == 0:
        return "None"
    clipped = points[:limit]
    formatted = ["(" + ", ".join(f"{float(value):0.3f}" for value in row.tolist()) + ")" for row in clipped]
    return "[" + ", ".join(formatted) + "]"


def _format_matrix(matrix: np.ndarray | None) -> str:
    if matrix is None:
        return "None"
    return np.array2string(matrix, precision=3, suppress_small=True, max_line_width=140)


def _log_runtime_audit(
    *,
    camera: Camera,
    tracking: TrackingResult,
    particles: ParticleSystem,
    particle_stats,
    snapshot: dict[str, np.ndarray | int],
    renderer: Renderer,
    fps: float,
    frame: CameraFrame | None,
    last_render_ms: float,
) -> None:
    camera_connected = camera.is_open and camera.total_frame_count > 0
    hand_count = len(tracking.hands)
    hand_labels = ",".join(tracking.hands.keys()) if tracking.hands else "none"
    sphere_center = _format_vec3(particles.sphere_center)
    camera_position = _format_vec3(renderer.last_camera_position)
    camera_target = _format_vec3(renderer.last_camera_target)
    projection = _format_matrix(renderer.last_proj_matrix)
    view = _format_matrix(renderer.last_view_matrix)
    frame_age = camera.last_frame_age
    fresh_frame = frame is not None
    alive = int(np.count_nonzero(particles.lifetimes > 0.0))
    average_position = _format_vec3(snapshot["average_position"] if isinstance(snapshot, dict) else None)
    first_positions = _format_positions(snapshot["first_positions"] if isinstance(snapshot, dict) else None)
    LOGGER.info(
        "audit camera_connected=%s backend=%s frames=%d camera_fps=%.1f frame_age=%.3fs fresh_frame=%s hand_detected=%s hand_count=%d hand_labels=%s gesture=%s confidence=%.3f scores=%s radius_target=%.3f radius_current=%.3f mean_rendered_radius=%.3f effects=(pinch=%.3f ring=%.3f beam=%.3f) particle_count=%d alive=%d sphere_center=%s average_position=%s first5=%s draw_vertices=%d camera_position=%s camera_target=%s projection=%s view=%s blend=%s fps=%.1f render_ms=%.2f",
        camera_connected,
        camera.backend_name,
        camera.total_frame_count,
        camera.fps,
        frame_age,
        fresh_frame,
        hand_count > 0,
        hand_count,
        hand_labels,
        particle_stats.gesture,
        particle_stats.gesture_confidence,
        {name: round(score, 3) for name, score in particle_stats.gesture_scores.items()},
        particle_stats.radius_target,
        particle_stats.radius_scale,
        particle_stats.mean_particle_radius,
        particle_stats.black_hole,
        particle_stats.ring_intensity,
        particle_stats.beam_intensity,
        particles.count,
        alive,
        sphere_center,
        average_position,
        first_positions,
        renderer.last_draw_count,
        camera_position,
        camera_target,
        projection,
        view,
        renderer.last_blend_mode,
        fps,
        last_render_ms,
    )


def main() -> None:
    """Run the desktop application."""

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cv2.setNumThreads(1)
    config = DEFAULT_CONFIG

    camera = Camera(config.camera)
    hand_tracker = HandTracker(config)
    gesture_detector = GestureDetector(config)
    particles = ParticleSystem(config)
    renderer = Renderer(config)

    runtime = RuntimeState()
    runtime.last_cpu_sample_time = time.perf_counter()
    runtime.last_cpu_process_time = time.process_time()

    LOGGER.info("Starting application")
    try:
        camera.start()
        renderer.initialize(particles)
        hand_tracker.validate_runtime()
        camera.validate_runtime()
        particles.validate_runtime()
        renderer.validate_runtime(particles)
        LOGGER.info("Camera connected: %s backend=%s", camera.is_open, camera.backend_name)
        LOGGER.info("Renderer ready: %s", renderer.renderer_name)

        last_time = time.perf_counter()
        last_frame_time = last_time
        fps_smooth = 60.0
        debug_edge = False
        particle_debug_edge = False
        last_render_ms = 0.0

        while not renderer.should_close():
            renderer.poll_events()
            now = time.perf_counter()
            dt = max(now - last_time, 1e-5)
            last_time = now
            fps = 1.0 / dt
            fps_smooth = fps_smooth * 0.92 + fps * 0.08

            if glfw.get_key(renderer.window, glfw.KEY_ESCAPE) == glfw.PRESS:
                glfw.set_window_should_close(renderer.window, True)

            debug_key_pressed = glfw.get_key(renderer.window, glfw.KEY_D) == glfw.PRESS
            if debug_key_pressed and not debug_edge:
                runtime.debug = not runtime.debug
            debug_edge = debug_key_pressed

            particle_debug_pressed = glfw.get_key(renderer.window, glfw.KEY_P) == glfw.PRESS
            if particle_debug_pressed and not particle_debug_edge:
                runtime.particle_debug = not runtime.particle_debug
                particles.set_debug_mode(runtime.particle_debug)
                LOGGER.info(
                    "Particle debug mode: %s (key %s)",
                    "ON" if runtime.particle_debug else "OFF",
                    config.render.particle_debug_key,
                )
            particle_debug_edge = particle_debug_pressed

            frame = camera.read()
            tracking = runtime.last_tracking or TrackingResult()
            if frame is not None and frame.timestamp > runtime.last_processed_frame_timestamp:
                tracking = hand_tracker.process(frame.image, frame.timestamp)
                runtime.last_tracking = tracking
                runtime.last_processed_frame_timestamp = frame.timestamp
                runtime.last_gestures = gesture_detector.update(tracking.hands)
                display_frame = frame.image.copy()
                gesture_info = {
                    label: (result.gesture, result.confidence)
                    for label, result in runtime.last_gestures.items()
                }
                hand_tracker.draw_overlay(display_frame, tracking, gesture_info)
                runtime.last_display_frame = display_frame

            gestures = runtime.last_gestures
            stats = particles.update(dt, tracking, gestures)
            particle_snapshot = particles.debug_snapshot()
            primary_hand = particles._choose_primary_hand(tracking.hands)
            hand_position = particles._hand_to_world(primary_hand) if primary_hand is not None else None

            primary_gesture = gestures.get(primary_hand.label) if primary_hand is not None else None

            # Tracking always consumes the clean camera image.  All landmark and
            # gesture drawing happens on this display-only copy.
            display_frame = runtime.last_display_frame

            debug_lines = None
            if runtime.debug:
                cpu_percent = _sample_cpu_percent(runtime)
                debug_lines = build_debug_lines(
                    fps=fps_smooth,
                    camera_fps=camera.fps,
                    renderer_name=renderer.renderer_name,
                    tracking=tracking,
                    particle_stats=stats,
                    particle_snapshot=particle_snapshot,
                    draw_count=int(particle_snapshot["count"]),
                    cpu_percent=cpu_percent,
                    frame_ms=last_render_ms,
                    camera_position=renderer.last_camera_position,
                    camera_target=renderer.last_camera_target,
                    hand_position=hand_position,
                    primary_hand=primary_hand,
                    primary_gesture=primary_gesture,
                )
                if frame is not None:
                    debug_lines.insert(1, f"Camera connected: {camera.is_open}  Backend: {camera.backend_name}  Frame age: {camera.last_frame_age:0.3f}s")

            render_start = time.perf_counter()
            renderer.render(
                now,
                particles,
                stats,
                camera_frame=display_frame,
                debug_enabled=runtime.debug,
                debug_lines=debug_lines,
                debug_camera_frame=display_frame if runtime.debug else None,
            )
            last_render_ms = (time.perf_counter() - render_start) * 1000.0
            renderer.present()

            if now - runtime.last_audit_time >= 1.0:
                runtime.last_audit_time = now
                _log_runtime_audit(
                    camera=camera,
                    tracking=tracking,
                    particles=particles,
                    particle_stats=stats,
                    snapshot=particle_snapshot,
                    renderer=renderer,
                    fps=fps_smooth,
                    frame=frame,
                    last_render_ms=last_render_ms,
                )

            frame_time = time.perf_counter() - last_frame_time
            last_frame_time = time.perf_counter()
            target = 1.0 / config.render.fps_limit
            if frame_time < target:
                time.sleep(target - frame_time)
    except Exception as exc:
        LOGGER.exception("Runtime failure: %s", exc)
        raise
    finally:
        hand_tracker.close()
        renderer.destroy()
        camera.stop()


if __name__ == "__main__":
    main()
