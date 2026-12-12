const $ = (s) => document.getElementById(s),
  canvas = document.querySelector("canvas");
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x)),
  rad = Math.PI / 180;
const photographs = JSON.parse($("photographs").textContent);
const bin = Uint8Array.from(atob($("geometry").textContent.trim()), (c) => c.charCodeAt(0)),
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
    T = a.componentType === 5126 ? Float32Array : a.componentType === 5125 ? Uint32Array : Uint16Array;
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
const vertex = GLSL_VERTEX_SOURCE;
const fragment = GLSL_FRAGMENT_SOURCE;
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
    $("original").src = "data:image/jpeg;base64," + photographs[frame - 218];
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
  const press = (g, i) => [...$(g).children].forEach((a, j) => a.setAttribute("aria-pressed", j === i));
  function select(i, rest = true) {
    subject = i;
    press("subjects", i);
    if (i < 2) frame = meshes[i].frame;
    $("heading").textContent = ["Lead portrait", "Round spectacles", "3D tracking shot"][i];
    $("count").textContent =
      (i === 2 ? meshes[0].faces + meshes[1].faces : meshes[i].faces).toLocaleString("en-US") + " tris";
    $("label").textContent = ["Jaw and cheek", "Round spectacles", "Two tracked heads"][i];
    $("info").textContent = [
      "A fitted cheekbone, lower eyelid and jaw keep the face in register as it crosses the light. " +
        (GEOMETRY_ONLY
          ? "The eye and skin have separate surfaces."
          : "The texture combines 15 frames."),
      "The bridge, rims and lenses are separate from the skin. " +
        (GEOMETRY_ONLY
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
  let drag;
  canvas.onpointerdown = (e) => {
    drag = [e.clientX, e.clientY, yaw, pitch];
    canvas.setPointerCapture(e.pointerId);
  };
  function move(x, y) {
    let lim = subject === 2 ? 10 : 90;
    yaw = clamp(x, -lim, lim);
    pitch = clamp(y, -lim * 0.46, lim * 0.46);
    draw();
  }
  canvas.onpointermove = (e) => {
    if (drag) {
      let s = subject === 2 ? 0.062 : 0.34;
      move(drag[2] + (e.clientX - drag[0]) * s, drag[3] + (e.clientY - drag[1]) * s);
    }
  };
  canvas.onlostpointercapture = canvas.onpointerup = canvas.onpointercancel = () => (drag = null);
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
}
init().catch((e) => {
  $("loading").textContent = e.message;
  console.error(e);
});
