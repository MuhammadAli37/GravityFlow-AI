import cv2
import glm
import moderngl
import numpy as np

from config import DEFAULT_CONFIG
from particle_system import ParticleSystem
from renderer import Renderer


p = ParticleSystem(DEFAULT_CONFIG)
r = Renderer(DEFAULT_CONFIG)
r.initialize(p)
c = r.ctx
pos = np.ascontiguousarray(p.positions, dtype=np.float32)
buf = c.buffer(pos.tobytes())
frag = """#version 330
out vec4 f_color;
void main() { f_color = vec4(1.0); }
"""


def capture(name: str, vert: str, set_matrices: bool = False) -> None:
    prog = c.program(vertex_shader=vert, fragment_shader=frag)
    vao = c.vertex_array(prog, [(buf, "3f", "in_position")])
    c.screen.use()
    c.viewport = (0, 0, r.width, r.height)
    c.disable(moderngl.DEPTH_TEST)
    c.disable(moderngl.BLEND)
    c.enable(moderngl.PROGRAM_POINT_SIZE)
    c.clear(0.01, 0.02, 0.03, 1.0)
    if set_matrices:
        projection = glm.perspective(glm.radians(45.0), r.width / r.height, 0.1, 50.0)
        view = glm.lookAt(glm.vec3(0, 0, 4.6), glm.vec3(0, 0, 0), glm.vec3(0, 1, 0))
        prog["u_view"].write(np.asarray(view, dtype=np.float32).T.tobytes())
        prog["u_proj"].write(np.asarray(projection, dtype=np.float32).T.tobytes())
    vao.render(mode=moderngl.POINTS, vertices=p.count)
    raw = c.screen.read(components=3, alignment=1)
    img = np.frombuffer(raw, dtype=np.uint8).reshape(r.height, r.width, 3)[::-1]
    cv2.imwrite(name, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print(
        name,
        "range",
        int(img.min()),
        int(img.max()),
        "non-bg",
        int(np.count_nonzero(np.any(img != img[0, 0], axis=2))),
    )
    vao.release()
    prog.release()


capture(
    "direct_positions.png",
    """#version 330
in vec3 in_position;
void main() {
    gl_Position = vec4(in_position.xy * 0.3, 0.0, 1.0);
    gl_PointSize = 8.0;
}
""",
)
capture(
    "matrix_positions.png",
    """#version 330
in vec3 in_position;
uniform mat4 u_view;
uniform mat4 u_proj;
void main() {
    gl_Position = u_proj * u_view * vec4(in_position, 1.0);
    gl_PointSize = 8.0;
}
""",
    True,
)
buf.release()
r.destroy()
