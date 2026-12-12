#version 300 es
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec2 UV;
layout(location = 3) in float confidence;
layout(location = 4) in vec3 tri;
layout(location = 5) in vec3 flags;
uniform vec3 off;
uniform vec4 q;
uniform float scale, aspect, fov;
uniform vec2 orbit;
out vec3 N, L, P, bary, edges;
out float visibility;
out vec2 uv;
vec3 rotate(vec3 a) { return a + 2. * cross(q.xyz, cross(q.xyz, a) + q.w * a); }
vec3 spin(vec3 a) {
    vec2 c = cos(orbit), s = sin(orbit);
    a.xz = mat2(c.x, -s.x, s.x, c.x) * a.xz;
    a.yz = mat2(c.y, s.y, -s.y, c.y) * a.yz;
    return a;
}
void main() {
    P = position;
    vec3 xyz = spin(rotate(P) * scale + off);
    gl_Position = vec4(xyz.x / (fov * aspect), xyz.y / fov, -xyz.z, 1.);
    N = spin(rotate(normal));
    L = normal;
    uv = UV;
    bary = tri;
    edges = flags;
    visibility = confidence;
}
