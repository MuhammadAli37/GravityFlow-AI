#version 330

in vec4 in_pos_life;
in vec4 in_vel_size;
in vec4 in_color_brightness;
in vec4 in_aux;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform float u_time;
uniform float u_point_scale;
uniform float u_glow_strength;
uniform vec3 u_color;
uniform float u_black_hole;
uniform float u_ring_intensity;
uniform float u_beam_intensity;
uniform float u_debug_mode;

out vec3 v_color;
out float v_brightness;
out float v_opacity;
out float v_life;

void main() {
    vec3 pos = in_pos_life.xyz;
    vec4 world = u_model * vec4(pos, 1.0);
    vec4 view_pos = u_view * world;
    gl_Position = u_proj * view_pos;

    float size = in_vel_size.w;
    float breathing = 0.88 + 0.12 * sin(u_time * 1.5 + in_aux.x * 3.0 + in_aux.y * 1.7);
    float distance_fade = clamp(1.8 / max(-view_pos.z, 0.15), 0.25, 2.0);
    float normal_point_size = clamp(size * u_point_scale * breathing * distance_fade, 1.0, 24.0);
    gl_PointSize = mix(normal_point_size, 15.0, u_debug_mode);

    // Preserve per-particle signature colors for the peace ring and pointing
    // beam. The CPU also drives all particle colors for thumbs-up.
    vec3 base_color = mix(in_color_brightness.rgb, u_color, 0.34);
    float energy = in_color_brightness.a;
    energy += u_glow_strength * 0.12;
    energy += u_ring_intensity * 0.16;
    energy += u_black_hole * 0.10;
    energy += u_beam_intensity * 0.14;

    v_color = mix(base_color, vec3(1.0), u_debug_mode);
    v_brightness = mix(energy, 1.0, u_debug_mode);
    v_opacity = mix(clamp(in_aux.w, 0.0, 1.0), 1.0, u_debug_mode);
    v_life = mix(clamp(in_pos_life.w, 0.0, 1.0), 1.0, u_debug_mode);
}
