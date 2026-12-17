"""Debug overlay rendering."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
from PIL import Image, ImageDraw, ImageFont
import moderngl
import numpy as np


@dataclass(slots=True)
class OverlayState:
    """UI state."""

    width: int
    height: int


class DebugOverlay:
    """Minimal text overlay rendered via a PIL texture."""

    def __init__(self, ctx: moderngl.Context, width: int, height: int) -> None:
        self.ctx = ctx
        self.state = OverlayState(width=width, height=height)
        self.font = ImageFont.load_default()
        self.texture = self.ctx.texture((2, 2), 4, dtype="f1")
        self.texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.texture.repeat_x = False
        self.texture.repeat_y = False
        self.program = self.ctx.program(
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
                uniform sampler2D u_tex;
                void main() {
                    vec4 c = texture(u_tex, v_uv);
                    f_color = c;
                }
            """,
        )
        quad = np.array(
            [
                -0.98,
                0.96,
                0.0,
                0.0,
                -0.34,
                0.96,
                1.0,
                0.0,
                -0.98,
                0.42,
                0.0,
                1.0,
                -0.34,
                0.42,
                1.0,
                1.0,
            ],
            dtype="f4",
        )
        self.vbo = self.ctx.buffer(quad.tobytes())
        self.vao = self.ctx.vertex_array(self.program, [(self.vbo, "2f 2f", "in_pos", "in_uv")])

    def resize(self, width: int, height: int) -> None:
        self.state.width = width
        self.state.height = height

    def _make_image(self, lines: list[str], camera_frame: np.ndarray | None = None) -> Image.Image:
        padding = 14
        line_height = 14
        text_width = 520
        preview_width = 240 if camera_frame is not None else 0
        preview_height = 0
        preview_image: Image.Image | None = None
        if camera_frame is not None:
            preview_rgb = cv2.cvtColor(camera_frame, cv2.COLOR_BGR2RGB)
            preview_image = Image.fromarray(preview_rgb).convert("RGBA")
            if preview_image.width > 0 and preview_image.height > 0:
                target_width = preview_width
                target_height = max(1, int(preview_image.height * (target_width / preview_image.width)))
                preview_image = preview_image.resize((target_width, target_height), Image.Resampling.LANCZOS)
                preview_height = target_height + 30

        text_height = padding * 2 + line_height * len(lines)
        width = text_width + (preview_width + padding if preview_image is not None else 0)
        height = max(text_height, preview_height) + padding * 2
        image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        panel = (8, 8, width - 8, height - 8)
        draw.rounded_rectangle(panel, radius=10, fill=(8, 12, 16, 170), outline=(85, 145, 180, 100), width=1)
        y = padding
        for line in lines:
            draw.text((padding, y), line, fill=(236, 246, 255, 245), font=self.font)
            y += line_height
        if preview_image is not None:
            preview_x = text_width + padding
            preview_y = padding
            image.alpha_composite(preview_image, (preview_x, preview_y))
            draw.rounded_rectangle(
                (preview_x - 2, preview_y - 2, preview_x + preview_image.width + 2, preview_y + preview_image.height + 2),
                radius=8,
                outline=(132, 190, 220, 140),
                width=1,
            )
            draw.text((preview_x, preview_y + preview_image.height + 4), "Camera preview", fill=(220, 235, 245, 210), font=self.font)
        return image

    def draw(self, lines: list[str], camera_frame: np.ndarray | None = None) -> None:
        if not lines:
            return
        image = self._make_image(lines, camera_frame=camera_frame)
        if self.texture.size != image.size:
            self.texture.release()
            self.texture = self.ctx.texture(image.size, 4, image.tobytes())
            self.texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.texture.repeat_x = False
            self.texture.repeat_y = False
        else:
            self.texture.write(image.tobytes())
        self.texture.use(location=0)
        self.program["u_tex"].value = 0
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        self.vao.render(moderngl.TRIANGLE_STRIP)

    def release(self) -> None:
        self.vbo.release()
        self.vao.release()
        self.texture.release()
        self.program.release()
