#version 300 es
precision highp float;
in vec3 N, L, P, bary, edges;
in float visibility;
in vec2 uv;
out vec4 color;
uniform sampler2D atlas;
uniform int tag, mode, subject;
uniform float showGrid;
void main() {
    vec3 n = normalize(N);
    if (!gl_FrontFacing)
        n = -n;
    float z = max(0., n.z);
    float k = clamp(dot(n, normalize(LIGHT_DIR)), 0., 1.);
    float bounce = max(0., dot(n, normalize(vec3(.23, -.93, .23))));
    float rim = pow(1. - z, 3.);
    float spec = pow(max(0., dot(n, normalize(vec3(.5, .2, 1.)))), 35.);
    vec3 film = texture(atlas, uv).rgb;
    float mask = film.g * smoothstep(.0, .087, uv.y) * smoothstep(.0, .095, 1. - uv.y);
    if (subject == 1) {
        mask *= 1. - smoothstep(.486, .64, uv.x) * (1. - smoothstep(.06, .22, abs(uv.y - .41)));
    }
    float observed = visibility * mask;
    float key = .18 + .41 * k + .093 * bounce + .11 * z + .12 * rim + .064 * spec;
    vec3 clay = vec3(.9, .96, 1.) * key + vec3(.02, .04, .06);
    if (tag == 19)
        clay *= .26;
    if (tag == 5) {
        vec2 o = subject == 0 ? vec2(-.0275, -.00082) : vec2(-.0281, .00034);
        if (P.x > 0.)
            o = subject == 0 ? vec2(.02993, -.00026) : vec2(.03119, .00271);
        vec2 q = (P.xy - o) * 1000.;
        float d = length(q);
        float az = atan(q.y, q.x);
        float fibers = .062 * sin(54. * az + .43 * d) + .044 * sin(19. * az - .68 * d);
        float iris = .18 + (.38 + fibers) * smoothstep(1.88, 2.34, d) -
                     .23 * smoothstep(4.5, 5.34, d) + .58 * smoothstep(5.33, 5.87, d);
        clay *= iris;
        clay += .28 * (1. - smoothstep(.0, .72, distance(q, vec2(1.3, 1.64)))) + .065 * pow(z, 23.);
    }
    vec3 projected = vec3(.83, .928, 1.02) * (film.r * .94 + .022) * (.78 + .28 * k + .13 * z) +
                     vec3(.015, .02, .032) + .075 * spec;
    vec3 shade = mix(clay * .71, projected, observed * .88);
    if (mode == 2)
        shade = clay;
    if (tag == 9)
        shade = vec3(.084, .13, .17) + .29 * k + .37 * rim + .38 * spec + .2 * z * z;
    vec3 dd = bary / max(fwidth(bary), vec3(.000001)) + 100. * (1. - edges);
    float edge = 1. - smoothstep(.16, 1.24, min(dd.x, min(dd.y, dd.z)));
    if (mode == 3) {
        shade = vec3(.019, .048, .072) + vec3(.08, .11, .14) * k + .06 * z;
        shade += WIRE_COLOR * edge * (.33 + .67 * z);
    } else if (mode == 1) {
        float a = smoothstep(.03, .7, z);
        shade = shade * .96 + OVERLAY_COLOR * edge * a * .48 *
                                  (tag == 5    ? .05
                                   : tag == 23 ? .46
                                               : 1.) *
                                  (.32 + .68 * smoothstep(.002, .018, abs(P.y))) *
                                  (.48 + .52 * smoothstep(.001, .013, abs(P.y + .065)));
    }
    float alpha = 1.;
    if (tag == 16) {
        if (mode == 3)
            discard;
        shade = vec3(.63, .8, .96);
        alpha = .074 + .20 * rim + .44 * pow(max(0., dot(n, normalize(vec3(.12, .08, 1.)))), 180.);
    }
    if (GEOMETRY_ONLY && mode == 0)
        shade = .5 + .5 * n;
    color = vec4(shade, alpha);
}
