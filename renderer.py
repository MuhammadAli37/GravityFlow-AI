"""Stable ModernGL renderer for the hand-controlled particle sphere.

The renderer deliberately keeps the frame graph small.  The simulation owns all
particle state; this module owns only the GLFW window, one particle program, one
GPU buffer, and the optional debug overlay.  Rendering directly to the default
framebuffer avoids unnecessary intermediate targets and makes resize handling
and resource lifetime explicit.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import glfw
import glm
import moderngl
import numpy as np

from config import AppConfig
from particle_system import ParticleStats, ParticleSystem
from ui import DebugOverlay


LOGGER = logging.getLogger("gravity.renderer")


class Renderer:
    """Own the OpenGL window and render the simulation's packed particle data."""

    _PARTICLE_ATTRIBUTES = (
        "in_pos_life",
        "in_vel_size",
        "in_color_brightness",
        "in_aux",
    )
    _PARTICLE_UNIFORMS = (
        "u_model",
        "u_view",
        "u_proj",
        "u_time",
        "u_point_scale",
        "u_glow_strength",
        "u_color",
        "u_black_hole",
        "u_ring_intensity",
        "u_beam_intensity",
        "u_debug_mode",
    )

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._window: glfw._GLFWwindow | None = None
        self.ctx: moderngl.Context | None = None
        self.width = max(1, int(config.render.window_width))
        self.height = max(1, int(config.render.window_height))
        self._initialized = False
        self._particle_program: moderngl.Program | None = None
        self._particle_vbo: moderngl.Buffer | None = None
        self._particle_vao: moderngl.VertexArray | None = None
        self._camera_program: moderngl.Program | None = None
        self._camera_vbo: moderngl.Buffer | None = None
        self._camera_vao: moderngl.VertexArray | None = None
        self._camera_texture: moderngl.Texture | None = None
        self._debug_overlay: DebugOverlay | None = None
        self._renderer_name = ""
        self._last_view_matrix: np.ndarray | None = None
        self._last_proj_matrix: np.ndarray | None = None
        self._last_camera_position: np.ndarray | None = None
        self._last_camera_target: np.ndarray | None = None
        self._last_draw_count = 0
        self._last_blend_mode = "disabled"
        self._particle_upload_logged = False
        self._particle_draw_logged = False

    @property
    def window(self) -> glfw._GLFWwindow:
        if self._window is None:
            raise RuntimeError("Renderer window is not available.")
        return self._window

    @property
    def renderer_name(self) -> str:
        return self._renderer_name

    @property
    def last_view_matrix(self) -> np.ndarray | None:
        return None if self._last_view_matrix is None else self._last_view_matrix.copy()

    @property
    def last_proj_matrix(self) -> np.ndarray | None:
        return None if self._last_proj_matrix is None else self._last_proj_matrix.copy()

    @property
    def last_camera_position(self) -> np.ndarray | None:
        return None if self._last_camera_position is None else self._last_camera_position.copy()

    @property
    def last_camera_target(self) -> np.ndarray | None:
        return None if self._last_camera_target is None else self._last_camera_target.copy()

    @property
    def last_draw_count(self) -> int:
        return self._last_draw_count

    @property
    def last_blend_mode(self) -> str:
        return self._last_blend_mode

    @staticmethod
    def _mat4_bytes(matrix: glm.mat4) -> bytes:
        # This PyGLM build serializes mat4 values row-major, while OpenGL
        # uniform matrices consume column-major values by default.
        return np.asarray(matrix, dtype=np.float32).T.tobytes()

    @staticmethod
    def _mat4_to_array(matrix: glm.mat4) -> np.ndarray:
        return np.asarray(matrix, dtype=np.float32).copy()

    @staticmethod
    def _set_uniform(program: moderngl.Program, name: str, value: object) -> None:
        """Set a known active uniform without ever writing an invalid array size."""

        if name not in program:
            raise RuntimeError(f"Shader program is missing required uniform '{name}'.")
        program[name].value = value

    @classmethod
    def _set_mat4(cls, program: moderngl.Program, name: str, matrix: glm.mat4) -> None:
        if name not in program:
            raise RuntimeError(f"Shader program is missing required matrix uniform '{name}'.")
        program[name].write(cls._mat4_bytes(matrix))

    @staticmethod
    def _shader_path(name: str) -> Path:
        return Path(__file__).resolve().parent / "shaders" / name

    @classmethod
    def _read_shader(cls, name: str) -> str:
        path = cls._shader_path(name)
        try:
            return path.read_text(encoding="utf-8")
        except OSError as exc:
            raise RuntimeError(f"Unable to read shader '{path}': {exc}") from exc

    @staticmethod
    def _require_interface(
        program: moderngl.Program,
        attributes: tuple[str, ...],
        uniforms: tuple[str, ...],
    ) -> None:
        missing = [name for name in (*attributes, *uniforms) if name not in program]
        if missing:
            raise RuntimeError("Linked particle shader is missing: " + ", ".join(missing))

    def initialize(self, particle_system: ParticleSystem) -> None:
        """Create the window, context, shader, and particle resources in order."""

        try:
            self._initialize_window()
            self._initialize_context()
            self._load_particle_program()
            self._initialize_particle_resources(particle_system)
            self._initialize_camera_resources()
            if self.ctx is None:
                raise RuntimeError("ModernGL context was lost during initialization.")
            self._debug_overlay = DebugOverlay(self.ctx, self.width, self.height)
            self.validate_runtime(particle_system)
            self._initialized = True
        except Exception as exc:
            self.destroy()
            if isinstance(exc, RuntimeError):
                raise
            raise RuntimeError(f"Renderer initialization failed: {exc}") from exc

    def _initialize_window(self) -> None:
        if not glfw.init():
            raise RuntimeError("GLFW initialization failed.")

        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.RESIZABLE, glfw.TRUE)
        if hasattr(glfw, "OPENGL_FORWARD_COMPAT"):
            glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, glfw.TRUE)

        self._window = glfw.create_window(
            self.width,
            self.height,
            self.config.render.title,
            None,
            None,
        )
        if self._window is None:
            glfw.terminate()
            raise RuntimeError("GLFW could not create an OpenGL 3.3 window.")

        glfw.make_context_current(self._window)
        glfw.swap_interval(1 if self.config.render.vsync else 0)
        glfw.set_framebuffer_size_callback(self._window, self._on_resize)
        framebuffer_width, framebuffer_height = glfw.get_framebuffer_size(self._window)
        self._set_viewport(framebuffer_width, framebuffer_height)

    def _initialize_context(self) -> None:
        if self._window is None:
            raise RuntimeError("GLFW window must exist before the ModernGL context.")
        try:
            self.ctx = moderngl.create_context(require=330)
        except Exception as exc:
            raise RuntimeError(f"ModernGL context creation failed: {exc}") from exc
        if self.ctx is None:
            raise RuntimeError("ModernGL returned no context.")

        self.ctx.enable(moderngl.BLEND)
        self.ctx.disable(moderngl.DEPTH_TEST)
        if hasattr(moderngl, "PROGRAM_POINT_SIZE"):
            self.ctx.enable(moderngl.PROGRAM_POINT_SIZE)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)
        self._renderer_name = str(self.ctx.info.get("GL_RENDERER", "Unknown GPU"))

    def _load_particle_program(self) -> None:
        if self.ctx is None:
            raise RuntimeError("Cannot compile shaders without a ModernGL context.")
        try:
            program = self.ctx.program(
                vertex_shader=self._read_shader("particle.vert"),
                fragment_shader=self._read_shader("particle.frag"),
            )
            self._require_interface(program, self._PARTICLE_ATTRIBUTES, self._PARTICLE_UNIFORMS)
        except Exception as exc:
            raise RuntimeError(f"Particle shader compilation/linking failed: {exc}") from exc
        self._particle_program = program

    def _initialize_particle_resources(self, particle_system: ParticleSystem) -> None:
        if self.ctx is None or self._particle_program is None:
            raise RuntimeError("Particle resources require a linked shader and context.")
        data = particle_system.render_data
        if data.dtype != np.float32 or not data.flags.c_contiguous or data.ndim != 2 or data.shape[1] != 16:
            raise RuntimeError("Particle render data must be a contiguous float32 array with 16 columns.")

        try:
            self._particle_vbo = self.ctx.buffer(data.tobytes())
            self._particle_vao = self.ctx.vertex_array(
                self._particle_program,
                [(
                    self._particle_vbo,
                    "4f 4f 4f 4f",
                    *self._PARTICLE_ATTRIBUTES,
                )],
            )
        except Exception as exc:
            raise RuntimeError(f"Particle VBO/VAO creation failed: {exc}") from exc

    def _initialize_camera_resources(self) -> None:
        """Create the full-screen camera pass; its texture follows frame size."""

        if self.ctx is None:
            raise RuntimeError("Camera render resources require a ModernGL context.")

        try:
            self._camera_program = self.ctx.program(
                vertex_shader="""
                    #version 330
                    in vec2 in_pos;
                    in vec2 in_uv;
                    out vec2 v_uv;
                    void main() {
                        v_uv = in_uv;
                        gl_Position = vec4(in_pos, 0.0, 1.0);
                    }
                """,
                fragment_shader="""
                    #version 330
                    in vec2 v_uv;
                    out vec4 f_color;
                    uniform sampler2D u_camera;
                    void main() {
                        f_color = vec4(texture(u_camera, v_uv).rgb, 1.0);
                    }
                """,
            )
            # OpenCV's first image row is the top row. Mapping v=0 to the top
            # vertices displays the uploaded bytes upright without another copy.
            quad = np.array(
                [
                    -1.0, -1.0, 0.0, 1.0,
                     1.0, -1.0, 1.0, 1.0,
                    -1.0,  1.0, 0.0, 0.0,
                     1.0,  1.0, 1.0, 0.0,
                ],
                dtype="f4",
            )
            self._camera_vbo = self.ctx.buffer(quad.tobytes())
            self._camera_vao = self.ctx.vertex_array(
                self._camera_program,
                [(self._camera_vbo, "2f 2f", "in_pos", "in_uv")],
            )
            self._camera_program["u_camera"].value = 0
        except Exception as exc:
            raise RuntimeError(f"Camera render resource creation failed: {exc}") from exc

    def validate_runtime(self, particle_system: ParticleSystem) -> None:
        """Validate the complete render path before entering the main loop."""

        if self._window is None or self.ctx is None:
            raise RuntimeError("Renderer validation failed: window or context is missing.")
        if self._particle_program is None:
            raise RuntimeError("Renderer validation failed: particle program is missing.")
        if self._particle_vbo is None or self._particle_vao is None:
            raise RuntimeError("Renderer validation failed: particle VBO or VAO is missing.")
        if self._camera_program is None or self._camera_vbo is None or self._camera_vao is None:
            raise RuntimeError("Renderer validation failed: camera program, VBO, or VAO is missing.")
        if self._debug_overlay is None:
            raise RuntimeError("Renderer validation failed: debug overlay is missing.")
        if self._particle_vbo.size != particle_system.render_data.nbytes:
            raise RuntimeError("Renderer validation failed: particle VBO size does not match CPU data.")
        self._require_interface(self._particle_program, self._PARTICLE_ATTRIBUTES, self._PARTICLE_UNIFORMS)

    def _on_resize(self, _window: glfw._GLFWwindow, width: int, height: int) -> None:
        self._set_viewport(width, height)
        if self._debug_overlay is not None:
            self._debug_overlay.resize(self.width, self.height)

    def _set_viewport(self, width: int, height: int) -> None:
        self.width = max(1, int(width))
        self.height = max(1, int(height))
        if self.ctx is not None:
            self.ctx.viewport = (0, 0, self.width, self.height)

    def update_particle_buffer(self, particle_system: ParticleSystem) -> None:
        if self._particle_vbo is None:
            raise RuntimeError("Particle buffer is not initialized.")
        data = np.ascontiguousarray(particle_system.render_data, dtype=np.float32)
        if data.nbytes != self._particle_vbo.size:
            raise RuntimeError("Particle CPU/GPU buffer sizes no longer match.")
        self._particle_vbo.write(data.tobytes())
        if not self._particle_upload_logged:
            print(
                "Particle buffer upload:",
                f"shape={data.shape}",
                f"dtype={data.dtype}",
                f"min={float(data.min()):.6f}",
                f"max={float(data.max()):.6f}",
                f"bytes={data.nbytes}",
            )
            self._particle_upload_logged = True

    def _update_camera_texture(self, frame_bgr: np.ndarray) -> tuple[int, int]:
        """Upload one valid OpenCV BGR frame to a matching RGB texture."""

        if self.ctx is None:
            raise RuntimeError("Cannot upload a camera frame without a ModernGL context.")
        if (
            frame_bgr is None
            or frame_bgr.ndim != 3
            or frame_bgr.shape[2] != 3
            or frame_bgr.dtype != np.uint8
        ):
            raise RuntimeError(
                "Camera render frame must be a three-channel uint8 BGR image; "
                f"shape={getattr(frame_bgr, 'shape', None)} "
                f"dtype={getattr(frame_bgr, 'dtype', None)}"
            )

        height, width = frame_bgr.shape[:2]
        if width <= 0 or height <= 0:
            raise RuntimeError(f"Camera render frame has invalid dimensions: {width}x{height}")

        frame_rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        texture_size = (int(width), int(height))
        if self._camera_texture is None or self._camera_texture.size != texture_size:
            if self._camera_texture is not None:
                self._camera_texture.release()
            self._camera_texture = self.ctx.texture(
                texture_size,
                3,
                frame_rgb.tobytes(),
                alignment=1,
                dtype="f1",
            )
            self._camera_texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._camera_texture.repeat_x = False
            self._camera_texture.repeat_y = False
        else:
            self._camera_texture.write(frame_rgb.tobytes(), alignment=1)
        return texture_size

    def _draw_camera_background(self, frame_bgr: np.ndarray) -> None:
        """Draw the current camera frame before the additive particle pass."""

        if self.ctx is None or self._camera_program is None or self._camera_vao is None:
            raise RuntimeError("Camera render resources are incomplete.")

        frame_width, frame_height = self._update_camera_texture(frame_bgr)
        if self._camera_texture is None:
            raise RuntimeError("Camera texture was not created after a valid frame upload.")

        window_aspect = float(self.width) / float(max(1, self.height))
        frame_aspect = float(frame_width) / float(max(1, frame_height))
        if frame_aspect >= window_aspect:
            draw_width = self.width
            draw_height = max(1, int(round(self.width / frame_aspect)))
        else:
            draw_height = self.height
            draw_width = max(1, int(round(self.height * frame_aspect)))
        offset_x = (self.width - draw_width) // 2
        offset_y = (self.height - draw_height) // 2

        self.ctx.disable(moderngl.BLEND)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.viewport = (offset_x, offset_y, draw_width, draw_height)
        self._camera_texture.use(location=0)
        self._camera_program["u_camera"].value = 0
        self._camera_vao.render(mode=moderngl.TRIANGLE_STRIP)

    def render(
        self,
        time_seconds: float,
        particle_system: ParticleSystem,
        stats: ParticleStats,
        camera_frame: np.ndarray | None = None,
        debug_enabled: bool = False,
        debug_lines: list[str] | None = None,
        debug_camera_frame: np.ndarray | None = None,
    ) -> None:
        """Upload current particles and draw one stable additive frame."""

        if not self._initialized:
            raise RuntimeError("Renderer.render() was called before initialization.")
        if self.ctx is None or self._particle_program is None or self._particle_vao is None:
            raise RuntimeError("Renderer render resources are incomplete.")

        self.update_particle_buffer(particle_system)
        framebuffer_width, framebuffer_height = glfw.get_framebuffer_size(self.window)
        self._set_viewport(framebuffer_width, framebuffer_height)

        projection = glm.perspective(
            glm.radians(45.0),
            float(self.width) / float(max(1, self.height)),
            0.1,
            50.0,
        )
        camera_position = glm.vec3(0.0, 0.0, 4.6)
        camera_target = glm.vec3(0.0, 0.0, 0.0)
        view = glm.lookAt(camera_position, camera_target, glm.vec3(0.0, 1.0, 0.0))
        model = glm.mat4(1.0)
        self._last_camera_position = np.array(tuple(camera_position), dtype=np.float32)
        self._last_camera_target = np.array(tuple(camera_target), dtype=np.float32)
        self._last_view_matrix = self._mat4_to_array(view)
        self._last_proj_matrix = self._mat4_to_array(projection)

        self.ctx.screen.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)
        self.ctx.clear(*self.config.render.background_color, 1.0)

        if camera_frame is not None:
            self._draw_camera_background(camera_frame)

        self.ctx.viewport = (0, 0, self.width, self.height)
        if particle_system.debug_mode:
            self.ctx.disable(moderngl.BLEND)
        else:
            self.ctx.enable(moderngl.BLEND)
            self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)

        program = self._particle_program
        self._set_mat4(program, "u_model", model)
        self._set_mat4(program, "u_view", view)
        self._set_mat4(program, "u_proj", projection)
        self._set_uniform(program, "u_time", float(time_seconds))
        self._set_uniform(program, "u_point_scale", float(self.config.particles.point_scale))
        self._set_uniform(program, "u_glow_strength", float(self.config.particles.glow_strength))
        self._set_uniform(program, "u_color", tuple(float(x) for x in particle_system.current_color))
        self._set_uniform(program, "u_black_hole", float(stats.black_hole))
        self._set_uniform(program, "u_ring_intensity", float(stats.ring_intensity))
        self._set_uniform(program, "u_beam_intensity", float(stats.beam_intensity))
        self._set_uniform(program, "u_debug_mode", 1.0 if particle_system.debug_mode else 0.0)
        draw_count = particle_system.render_count
        self._particle_vao.render(mode=moderngl.POINTS, vertices=draw_count)

        self._last_draw_count = int(draw_count)
        self._last_blend_mode = (
            "disabled (particle debug)"
            if particle_system.debug_mode
            else "additive (SRC_ALPHA, ONE)"
        )
        if not self._particle_draw_logged:
            print("Rendering particles:", draw_count)
            self._particle_draw_logged = True
        if debug_enabled and debug_lines and self._debug_overlay is not None:
            self._debug_overlay.draw(debug_lines, camera_frame=debug_camera_frame)

    def present(self) -> None:
        if self._window is None:
            raise RuntimeError("Cannot present before the GLFW window is created.")
        glfw.swap_buffers(self._window)

    def should_close(self) -> bool:
        if self._window is None:
            raise RuntimeError("Cannot query close state before the GLFW window is created.")
        return bool(glfw.window_should_close(self._window))

    @staticmethod
    def poll_events() -> None:
        glfw.poll_events()

    def destroy(self) -> None:
        """Release resources in dependency order and make repeated cleanup safe."""

        self._initialized = False
        if self._debug_overlay is not None:
            self._debug_overlay.release()
            self._debug_overlay = None
        if self._camera_texture is not None:
            self._camera_texture.release()
            self._camera_texture = None
        if self._camera_vao is not None:
            self._camera_vao.release()
            self._camera_vao = None
        if self._camera_vbo is not None:
            self._camera_vbo.release()
            self._camera_vbo = None
        if self._camera_program is not None:
            self._camera_program.release()
            self._camera_program = None
        if self._particle_vao is not None:
            self._particle_vao.release()
            self._particle_vao = None
        if self._particle_vbo is not None:
            self._particle_vbo.release()
            self._particle_vbo = None
        if self._particle_program is not None:
            self._particle_program.release()
            self._particle_program = None
        if self.ctx is not None:
            self.ctx.release()
            self.ctx = None
        if self._window is not None:
            glfw.destroy_window(self._window)
            self._window = None
        glfw.terminate()
        LOGGER.debug("Renderer resources released")
