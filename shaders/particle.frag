#version 330

in vec3 v_color;
in float v_brightness;
in float v_opacity;
in float v_life;

out vec4 f_color;

uniform float u_glow_strength;
uniform float u_black_hole;
uniform float u_ring_intensity;
uniform float u_beam_intensity;

void main() {
    vec2 uv = gl_PointCoord - vec2(0.5);
    float dist = length(uv);
    // Reversed smoothstep edges are undefined by GLSL and fail on some Intel
    // drivers. Use standards-defined rising ramps and invert them.
    float core = 1.0 - smoothstep(0.0, 0.48, dist);
    float halo = 1.0 - smoothstep(0.15, 0.50, dist);
    float glow = pow(max(halo, 0.0), 2.0);

    float alpha = core * 0.95 + glow * 0.55;
    alpha *= v_opacity;
    alpha *= clamp(0.55 + v_life * 0.7, 0.0, 1.0);
    alpha *= 1.0 + u_black_hole * 0.15;

    vec3 color = v_color;
    color += vec3(0.12, 0.22, 0.28) * glow * u_glow_strength;
    color += vec3(0.08, 0.14, 0.24) * u_ring_intensity * glow;
    color += vec3(0.16, 0.20, 0.26) * u_beam_intensity * core;
    color *= v_brightness;

    if (dist > 0.5) {
        discard;
    }

    f_color = vec4(color * alpha, alpha);
}
