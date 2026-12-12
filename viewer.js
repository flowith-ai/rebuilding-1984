const $ = (s) => document.getElementById(s),
  canvas = document.querySelector("canvas");
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x)),
  rad = Math.PI / 180;
const controls = document.querySelectorAll("button, input");
controls.forEach((c) => (c.disabled = true));
const imageURL = (number) => "./frames/" + number + ".jpg";
const cached = new Map();
function warmup(n) {
  if (cached.has(n)) return cached.get(n);
  const img = new Image();
  img.decoding = "async";
  img.src = imageURL(n);
  cached.set(n, img);
  return img;
}
let preloading = false;
async function prepareFrames() {
  if (preloading) return;
  preloading = true;
  const first = Number($("scrub").value);
  const order = Array.from({ length: 56 }, (_, i) => 218 + ((first - 218 + i) % 56));
  for (let i = 0; i < order.length; i += 6) {
    await Promise.allSettled(order.slice(i, i + 6).map((n) => warmup(n).decode()));
  }
}

async function startViewer() {
  const packed = typeof DecompressionStream === "function";
  const response = await fetch(packed ? "./heads.bin" : "./geometry.glb");
  if (!response.ok) throw new Error("The model could not be loaded. Refresh to try again.");
  const bytes = await response.arrayBuffer();
  $("loading").textContent = "Preparing meshes…";
  const buffer = packed
    ? await new Response(
        new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip")),
      ).arrayBuffer()
    : bytes;
  const bin = new Uint8Array(buffer),
    dv = new DataView(bin.buffer),
    size = dv.getUint32(12, true);
  const gltf = JSON.parse(new TextDecoder().decode(bin.slice(20, 20 + size))),
    base = 28 + size;
  $("export").href = URL.createObjectURL(new Blob([bin], { type: "model/gltf-binary" }));
  const view = (i) => {
    const { byteOffset, byteLength } = gltf.bufferViews[i];
    return new Uint8Array(bin.buffer, base + byteOffset, byteLength);
  };
  const attr = (i) => {
    const a = gltf.accessors[i],
      v = view(a.bufferView),
      T =
        a.componentType === 5126 ? Float32Array : a.componentType === 5125 ? Uint32Array : Uint16Array;
    return new T(bin.buffer, v.byteOffset, v.byteLength / T.BYTES_PER_ELEMENT);
  };
  const gl = canvas.getContext("webgl2", { antialias: true, alpha: true, preserveDrawingBuffer: true });
  function shader(type, code) {
    const s = gl.createShader(type);
    gl.shaderSource(s, code);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }
  const vertex =
    "#version 300 es\nlayout(location = 0) in vec3 position;\nlayout(location = 1) in vec3 normal;\nlayout(location = 2) in vec2 UV;\nlayout(location = 3) in float confidence;\nlayout(location = 4) in vec3 tri;\nlayout(location = 5) in vec3 flags;\nuniform vec3 off;\nuniform vec4 q;\nuniform float scale, aspect, fov;\nuniform vec2 orbit;\nout vec3 N, L, P, bary, edges;\nout float visibility;\nout vec2 uv;\nvec3 rotate(vec3 a) { return a + 2. * cross(q.xyz, cross(q.xyz, a) + q.w * a); }\nvec3 spin(vec3 a) {\n    vec2 c = cos(orbit), s = sin(orbit);\n    a.xz = mat2(c.x, -s.x, s.x, c.x) * a.xz;\n    a.yz = mat2(c.y, s.y, -s.y, c.y) * a.yz;\n    return a;\n}\nvoid main() {\n    P = position;\n    vec3 xyz = spin(rotate(P) * scale + off);\n    gl_Position = vec4(xyz.x / (fov * aspect), xyz.y / fov, -xyz.z, 1.);\n    N = spin(rotate(normal));\n    L = normal;\n    uv = UV;\n    bary = tri;\n    edges = flags;\n    visibility = confidence;\n}\n";
  const fragment =
    "#version 300 es\nprecision highp float;\nin vec3 N, L, P, bary, edges;\nin float visibility;\nin vec2 uv;\nout vec4 color;\nuniform sampler2D atlas;\nuniform int tag, mode, subject;\nuniform float showGrid;\nvoid main() {\n    vec3 n = normalize(N);\n    if (!gl_FrontFacing)\n        n = -n;\n    float z = max(0., n.z);\n    float k = clamp(dot(n, normalize(vec3(0.820000, 0.340000, 0.550000))), 0., 1.);\n    float bounce = max(0., dot(n, normalize(vec3(.23, -.93, .23))));\n    float rim = pow(1. - z, 3.);\n    float spec = pow(max(0., dot(n, normalize(vec3(.5, .2, 1.)))), 35.);\n    vec3 film = texture(atlas, uv).rgb;\n    float mask = film.g * smoothstep(.0, .087, uv.y) * smoothstep(.0, .095, 1. - uv.y);\n    if (subject == 1) {\n        mask *= 1. - smoothstep(.486, .64, uv.x) * (1. - smoothstep(.06, .22, abs(uv.y - .41)));\n    }\n    float observed = visibility * mask;\n    float key = .18 + .41 * k + .093 * bounce + .11 * z + .12 * rim + .064 * spec;\n    vec3 clay = vec3(.9, .96, 1.) * key + vec3(.02, .04, .06);\n    if (tag == 19)\n        clay *= .26;\n    if (tag == 5) {\n        vec2 o = subject == 0 ? vec2(-.0275, -.00082) : vec2(-.0281, .00034);\n        if (P.x > 0.)\n            o = subject == 0 ? vec2(.02993, -.00026) : vec2(.03119, .00271);\n        vec2 q = (P.xy - o) * 1000.;\n        float d = length(q);\n        float az = atan(q.y, q.x);\n        float fibers = .062 * sin(54. * az + .43 * d) + .044 * sin(19. * az - .68 * d);\n        float iris = .18 + (.38 + fibers) * smoothstep(1.88, 2.34, d) -\n                     .23 * smoothstep(4.5, 5.34, d) + .58 * smoothstep(5.33, 5.87, d);\n        clay *= iris;\n        clay += .28 * (1. - smoothstep(.0, .72, distance(q, vec2(1.3, 1.64)))) + .065 * pow(z, 23.);\n    }\n    vec3 projected = vec3(.83, .928, 1.02) * (film.r * .94 + .022) * (.78 + .28 * k + .13 * z) +\n                     vec3(.015, .02, .032) + .075 * spec;\n    vec3 shade = mix(clay * .71, projected, observed * .88);\n    if (mode == 2)\n        shade = clay;\n    if (tag == 9)\n        shade = vec3(.084, .13, .17) + .29 * k + .37 * rim + .38 * spec + .2 * z * z;\n    vec3 dd = bary / max(fwidth(bary), vec3(.000001)) + 100. * (1. - edges);\n    float edge = 1. - smoothstep(.16, 1.24, min(dd.x, min(dd.y, dd.z)));\n    if (mode == 3) {\n        shade = vec3(.019, .048, .072) + vec3(.08, .11, .14) * k + .06 * z;\n        shade += vec3(0.439216, 0.690196, 0.839216) * edge * (.33 + .67 * z);\n    } else if (mode == 1) {\n        float a = smoothstep(.03, .7, z);\n        shade = shade * .96 + vec3(0.211765, 0.521569, 0.650980) * edge * a * .48 *\n                                  (tag == 5    ? .05\n                                   : tag == 23 ? .46\n                                               : 1.) *\n                                  (.32 + .68 * smoothstep(.002, .018, abs(P.y))) *\n                                  (.48 + .52 * smoothstep(.001, .013, abs(P.y + .065)));\n    }\n    float alpha = 1.;\n    if (tag == 16) {\n        if (mode == 3)\n            discard;\n        shade = vec3(.63, .8, .96);\n        alpha = .074 + .20 * rim + .44 * pow(max(0., dot(n, normalize(vec3(.12, .08, 1.)))), 180.);\n    }\n    if (true && mode == 0)\n        shade = .5 + .5 * n;\n    color = vec4(shade, alpha);\n}\n";
  async function init() {
    if (!gl) throw new Error("This study needs WebGL 2.");
    const prog = gl.createProgram();
    gl.attachShader(prog, shader(gl.VERTEX_SHADER, vertex));
    gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, fragment));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    gl.useProgram(prog);
    const loc = (name) => gl.getUniformLocation(prog, name),
      float = (n, x) => gl.uniform1f(loc(n), x),
      int = (n, x) => gl.uniform1i(loc(n), x);
    const meshes = await Promise.all(
      gltf.meshes.map(async (m, id) => {
        const tex = gl.createTexture(),
          image = new Image();
        image.src = URL.createObjectURL(new Blob([view(m.extras.textureView)], { type: "image/png" }));
        await image.decode();
        URL.revokeObjectURL(image.src);
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, image);
        gl.generateMipmap(gl.TEXTURE_2D);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        const parts = m.primitives.map((p) => {
          const tri = attr(p.indices),
            bits = view(p.extras.edgeView),
            vbo = new Float32Array(tri.length * 15);
          const cols = ["POSITION", "NORMAL", "TEXCOORD_0", "_COVERAGE"].map((a) =>
            attr(p.attributes[a]),
          );
          let j = 0;
          for (let i = 0; i < tri.length; i++) {
            let vi = tri[i],
              b = bits[Math.floor(i / 3)];
            for (let l = 0; l < 4; l++) {
              const w = [3, 3, 2, 1][l];
              for (let c = 0; c < w; c++) vbo[j++] = cols[l][vi * w + c];
            }
            for (let l = 0; l < 3; l++) vbo[j++] = Number(l === i % 3);
            for (let l = 0; l < 3; l++) vbo[j++] = (b >> l) & 1;
          }
          const vao = gl.createVertexArray();
          gl.bindVertexArray(vao);
          gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
          gl.bufferData(gl.ARRAY_BUFFER, vbo, gl.STATIC_DRAW);
          let start = 0;
          [3, 3, 2, 1, 3, 3].forEach((d, i) => {
            gl.vertexAttribPointer(i, d, gl.FLOAT, false, 60, start);
            gl.enableVertexAttribArray(i);
            start += d * 4;
          });
          return { vao, n: tri.length, tag: p.extras.tag };
        });
        const keys = gltf.animations[0].samplers.slice(id * 3, id * 3 + 3).map((s) => attr(s.output));
        return { tex, parts, keys, ...m.extras };
      }),
    );
    let mode = 1,
      subject = 0,
      frame = 235,
      yaw = 0,
      pitch = 0,
      zoom = 1,
      speed = 0.5,
      playing = false,
      origin = 0,
      anim = 0;
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    function draw() {
      const w = canvas.width,
        h = canvas.height;
      gl.viewport(0, 0, w, h);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      float("aspect", w / h);
      float("fov", (subject === 2 ? 0.108 : 0.133) / zoom);
      int("mode", mode);
      gl.uniform2f(loc("orbit"), yaw * rad, pitch * rad);
      const meshesShown = subject === 2 ? [0, 1] : [subject];
      for (const i of meshesShown) {
        const m = meshes[i],
          t = frame - 218;
        gl.bindTexture(gl.TEXTURE_2D, m.tex);
        int("atlas", 0);
        int("subject", i);
        let off, q, sc;
        if (subject === 2) {
          off = m.keys[0].slice(3 * t, 3 * t + 3);
          off[2] += 1.85;
          q = m.keys[1].slice(4 * t, 4 * t + 4);
          sc = m.keys[2][t * 3];
        } else {
          off = i === 0 ? [0.016, 0.016, 0.038] : [0.01, 0.013, 0.04];
          q = [0, 0, 0, 1];
          sc = 1;
        }
        gl.uniform3fv(loc("off"), off);
        gl.uniform4fv(loc("q"), q);
        float("scale", sc);
        for (const p of m.parts) {
          gl.depthMask(p.tag !== 16);
          gl.bindVertexArray(p.vao);
          int("tag", p.tag);
          gl.drawArrays(gl.TRIANGLES, 0, p.n);
        }
        gl.depthMask(true);
      }
      $("ruler").textContent = "Yaw  " + (yaw > 0 ? "+" : "") + Math.round(yaw) + "°";
    }
    function resize() {
      const dpr = Math.min(2, devicePixelRatio || 1);
      canvas.width = Math.round(canvas.clientWidth * dpr);
      canvas.height = Math.round(canvas.clientHeight * dpr);
      draw();
    }
    function refresh() {
      $("original").src = warmup(frame).src;
      $("frame").textContent = "F " + String(frame).padStart(4, "0");
      $("time").textContent =
        "00:" +
        String(Math.floor(frame / 25)).padStart(2, "0") +
        ":" +
        String(frame % 25).padStart(2, "0");
      $("scrub").value = frame;
      draw();
    }
    function reset() {
      yaw = pitch = 0;
      zoom = 1;
      draw();
    }
    const press = (g, i) =>
      [...$(g).children].forEach((a, j) => a.setAttribute("aria-pressed", j === i));
    function select(i, rest = true) {
      subject = i;
      press("subjects", i);
      if (i < 2) frame = meshes[i].frame;
      $("heading").textContent = ["Lead portrait", "Round spectacles", "3D tracking shot"][i];
      $("count").textContent =
        (i === 2 ? meshes[0].faces + meshes[1].faces : meshes[i].faces).toLocaleString("en-US") +
        " tris";
      $("label").textContent = ["Jaw and cheek", "Round spectacles", "Two tracked heads"][i];
      $("info").textContent = [
        "A fitted cheekbone, lower eyelid and jaw keep the face in register as it crosses the light. " +
          (true ? "The eye and skin have separate surfaces." : "The texture combines 15 frames."),
        "The bridge, rims and lenses are separate from the skin. " +
          (true
            ? "Orbit to see how the frame sits on the bridge."
            : "A texture from 18 frames preserves the shadows behind the glass."),
        "The heads move independently over 56 frames. Scrub through the shot to watch the nearer ear pass in front of the glasses.",
      ][i];
      if (rest) reset();
      refresh();
    }
    function style(i) {
      mode = i;
      press("style", i);
      draw();
    }
    function playIcon() {
      $("play").innerHTML =
        '<svg viewBox="0 0 24 24"><path d="' +
        (playing ? "M6 5h4v14H6zM14 5h4v14h-4z" : "M7 4l13 8-13 8z") +
        '"/></svg>';
      $("play").setAttribute("aria-label", playing ? "Pause" : "Play tracking shot");
    }
    function pause() {
      playing = false;
      cancelAnimationFrame(anim);
      playIcon();
    }
    function tick(now) {
      if (!playing) return;
      let f = 218 + (Math.floor((now - origin) * 0.025 * speed) % 56);
      if (f !== frame) {
        frame = f;
        refresh();
      }
      anim = requestAnimationFrame(tick);
    }
    function start() {
      prepareFrames();
      if (subject !== 2) {
        frame = 218;
        select(2);
      }
      origin = performance.now() - ((frame - 218) * 40) / speed;
      playing = true;
      playIcon();
      anim = requestAnimationFrame(tick);
    }
    const toggle = () => (playing ? pause() : start());
    [...$("subjects").children].forEach(
      (b, i) =>
        (b.onclick = () => {
          pause();
          select(i);
        }),
    );
    [...$("style").children].forEach((b, i) => (b.onclick = () => style(i)));
    $("scrub").oninput = (e) => {
      pause();
      frame = +e.target.value;
      if (subject !== 2) select(2);
      else refresh();
    };
    $("zero").onclick = reset;
    $("play").onclick = toggle;
    $("rate").onclick = () => {
      speed = speed === 0.5 ? 1 : speed === 1 ? 0.25 : 0.5;
      $("rate").textContent = speed + "×";
      origin = performance.now() - ((frame - 218) * 40) / speed;
    };
    const pointers = new Map();
    let drag, pinch;
    function rebase() {
      const [a, b] = [...pointers.values()];
      drag = a && [a.x, a.y, yaw, pitch];
      pinch = b && [Math.max(2, Math.hypot(a.x - b.x, a.y - b.y)), zoom];
    }
    canvas.onpointerdown = (e) => {
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      canvas.setPointerCapture(e.pointerId);
      rebase();
    };
    function move(x, y) {
      const lim = subject === 2 ? 10 : 90;
      yaw = clamp(x, -lim, lim);
      pitch = clamp(y, -lim * 0.46, lim * 0.46);
      draw();
    }
    canvas.onpointermove = (e) => {
      if (!pointers.has(e.pointerId)) return;
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (pinch) {
        const [a, b] = [...pointers.values()];
        zoom = clamp((pinch[1] * Math.hypot(a.x - b.x, a.y - b.y)) / pinch[0], 0.66, 2.8);
        draw();
      } else if (drag) {
        const s = subject === 2 ? 0.062 : 0.34;
        move(drag[2] + (e.clientX - drag[0]) * s, drag[3] + (e.clientY - drag[1]) * s);
      }
    };
    canvas.onlostpointercapture =
      canvas.onpointerup =
      canvas.onpointercancel =
        (e) => {
          pointers.delete(e.pointerId);
          rebase();
        };
    canvas.ondblclick = reset;
    canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        zoom = clamp(zoom * Math.exp(-e.deltaY * 0.0019), 0.66, 2.8);
        draw();
      },
      { passive: false },
    );
    canvas.onkeydown = (e) => {
      const d = { ArrowRight: [4, 0], ArrowLeft: [-4, 0], ArrowUp: [0, -4], ArrowDown: [0, 4] }[e.key];
      if (d) {
        e.preventDefault();
        move(yaw + d[0], pitch + d[1]);
      }
      if (e.code === "Space") {
        e.preventDefault();
        toggle();
      }
    };
    document.onvisibilitychange = () => {
      if (document.hidden) pause();
    };
    new ResizeObserver(resize).observe(canvas);
    resize();
    select(0);
    style(1);
    playIcon();
    $("loading").hidden = true;
    $("hero").classList.remove("busy");
    controls.forEach((c) => (c.disabled = false));
    warmup(250);
    if (!navigator.connection?.saveData) {
      window.addEventListener("pointerdown", prepareFrames, { once: true });
      window.addEventListener("keydown", prepareFrames, { once: true });
    }
  }
  await init();
}
startViewer().catch((e) => {
  $("loading").textContent = e.message;
  console.error(e);
});
