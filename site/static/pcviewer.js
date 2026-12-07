/* Minimal WebGL point-cloud viewer. Several views can share one camera (PCCamera), so they rotate together.
   Data per cloud (static/pc/<scene>_<method>.bin): uint16 xyz * n (quantised to the scene box), uint8 rgb * n, uint8 agent * n. */
(function () {
  const A1 = [0.902, 0.098, 0.294], A2 = [0.122, 0.435, 0.878];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = a => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
  function persp(fovy, asp, n, f) { const t = 1 / Math.tan(fovy / 2); return [t / asp, 0, 0, 0, 0, t, 0, 0, 0, 0, (f + n) / (n - f), -1, 0, 0, 2 * f * n / (n - f), 0]; }
  function lookAt(e, c, up) {
    const z = norm(sub(e, c)), x = norm(cross(up, z)), y = cross(z, x);
    return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, e), -dot(y, e), -dot(z, e), 1];
  }
  function mm(a, b) { const o = new Array(16); for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + j] * b[i * 4 + k]; o[i * 4 + j] = s; } return o; }

  /** Orbit camera, z up. phi / elev in degrees. */
  class PCCamera {
    constructor() { this.views = []; this.set({ target: [0, 0, 0], phi: 0, elev: 35, dist: 50 }); }
    set(v) { this.home = JSON.parse(JSON.stringify(v)); Object.assign(this, JSON.parse(JSON.stringify(v))); this.changed(); }
    reset() { Object.assign(this, JSON.parse(JSON.stringify(this.home))); this.changed(); }
    eye() {
      const ph = this.phi * Math.PI / 180, el = this.elev * Math.PI / 180;
      return add(this.target, mul([Math.cos(el) * Math.sin(ph), -Math.cos(el) * Math.cos(ph), Math.sin(el)], this.dist));
    }
    changed() { this.views.forEach(v => v.request()); }
    zoom(f) { this.dist = Math.max(2, Math.min(600, this.dist * f)); this.changed(); }
    rotate(dx, dy) { this.phi -= dx * 0.35; this.elev = Math.max(-5, Math.min(89, this.elev + dy * 0.3)); this.changed(); }
    pan(dx, dy) {
      const e = this.eye(), z = norm(sub(e, this.target)), x = norm(cross([0, 0, 1], z)), y = cross(z, x), k = this.dist * 0.0016;
      this.target = add(this.target, add(mul(x, -dx * k), mul(y, dy * k))); this.changed();
    }
  }

  const VS = `attribute vec3 p;attribute vec3 c;attribute float ag;uniform mat4 mvp;uniform vec3 lo;uniform vec3 sc;uniform float psize;uniform float mode;
uniform vec3 a1;uniform vec3 a2;varying vec3 vc;
void main(){gl_Position=mvp*vec4(lo+p*sc,1.);gl_PointSize=clamp(psize/gl_Position.w,1.6,22.);
 float lum=dot(c,vec3(.299,.587,.114));vec3 t=ag<.5?a1:a2;vc=mix(c,mix(t*.55,mix(t,vec3(1.),.45),lum),mode);}`;
  const FS = `precision mediump float;varying vec3 vc;void main(){vec2 q=gl_PointCoord-.5;if(dot(q,q)>.25)discard;gl_FragColor=vec4(vc,1.);}`;
  const VL = `attribute vec3 p;uniform mat4 mvp;uniform float size;void main(){gl_Position=mvp*vec4(p,1.);gl_PointSize=size;}`;
  const FL = `precision mediump float;uniform vec3 col;void main(){vec2 q=gl_PointCoord-.5;if(dot(q,q)>.25)discard;gl_FragColor=vec4(col,1.);}`;

  class PCView {
    constructor(canvas, camera) {
      this.canvas = canvas; this.cam = camera; camera.views.push(this);
      this.mode = 0; this.n = 0; this.lines = []; this.pending = false; this.pointSize = 0.085;
      const gl = this.gl = canvas.getContext("webgl", { antialias: true, alpha: false });
      if (!gl) { this.dead = true; return; }
      this.P = this.program(VS, FS); this.L = this.program(VL, FL);
      this.buf = { p: gl.createBuffer(), c: gl.createBuffer(), a: gl.createBuffer(), l: gl.createBuffer() };
      new ResizeObserver(() => this.request()).observe(canvas);
      this.bindInput();
    }
    program(vs, fs) {
      const gl = this.gl, p = gl.createProgram();
      for (const [t, s] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
        const sh = gl.createShader(t); gl.shaderSource(sh, s); gl.compileShader(sh);
        if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
        gl.attachShader(p, sh);
      }
      gl.linkProgram(p); return p;
    }
    bindInput() {
      const c = this.canvas; let last = null;
      c.addEventListener("contextmenu", e => e.preventDefault());
      c.addEventListener("pointerdown", e => { last = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey }; c.setPointerCapture(e.pointerId); });
      c.addEventListener("pointermove", e => {
        if (!last) return;
        const dx = e.clientX - last.x, dy = e.clientY - last.y; last.x = e.clientX; last.y = e.clientY;
        last.pan ? this.cam.pan(dx, dy) : this.cam.rotate(dx, dy);
      });
      const end = () => { last = null; };
      c.addEventListener("pointerup", end); c.addEventListener("pointercancel", end);
      c.addEventListener("wheel", e => { if (!(e.ctrlKey || e.metaKey)) return; e.preventDefault(); this.cam.zoom(Math.exp(e.deltaY * 0.0015)); }, { passive: false });
    }
    /** buf: ArrayBuffer of the .bin file; meta: {n, cams}, box: {lo, hi} */
    setData(buf, n, lo, hi, cams) {
      if (this.dead) return;
      const gl = this.gl;
      this.n = n; this.lo = lo; this.sc = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.p); gl.bufferData(gl.ARRAY_BUFFER, new Uint16Array(buf, 0, 3 * n), gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.c); gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(buf, 6 * n, 3 * n), gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.a); gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(buf, 9 * n, n), gl.STATIC_DRAW);
      // camera trajectories as dense dots (WebGL lines are 1 px wide)
      this.lines = (cams || []).map(tr => {
        const out = [];
        for (let i = 0; i + 1 < tr.length; i++) {
          const a = tr[i], b = tr[i + 1], k = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) / 0.06));
          for (let j = 0; j < k; j++) { const u = j / k; out.push(a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u); }
        }
        return new Float32Array(out);
      });
      this.request();
    }
    clear() { this.n = 0; this.lines = []; this.request(); }
    request() { if (this.pending || this.dead) return; this.pending = true; requestAnimationFrame(() => { this.pending = false; this.draw(); }); }
    draw() {
      const gl = this.gl, c = this.canvas, dpr = Math.min(window.devicePixelRatio || 1, 2);
      const W = Math.max(1, Math.round(c.clientWidth * dpr)), H = Math.max(1, Math.round(c.clientHeight * dpr));
      if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
      gl.viewport(0, 0, W, H); gl.clearColor(1, 1, 1, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      if (!this.n) return;
      const fovy = 38 * Math.PI / 180, mvp = new Float32Array(mm(persp(fovy, W / H, 0.3, 2000), lookAt(this.cam.eye(), this.cam.target, [0, 0, 1])));
      const focal = H / 2 / Math.tan(fovy / 2);
      gl.enable(gl.DEPTH_TEST);
      let p = this.P; gl.useProgram(p);
      const U = n => gl.getUniformLocation(p, n);
      gl.uniformMatrix4fv(U("mvp"), false, mvp); gl.uniform3fv(U("lo"), this.lo); gl.uniform3fv(U("sc"), this.sc);
      gl.uniform1f(U("psize"), this.pointSize * 2 * focal); gl.uniform1f(U("mode"), this.mode); gl.uniform3fv(U("a1"), A1); gl.uniform3fv(U("a2"), A2);
      const at = (name, b, size, type, nrm) => { const l = gl.getAttribLocation(p, name); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, size, type, nrm, 0, 0); };
      at("p", this.buf.p, 3, gl.UNSIGNED_SHORT, true); at("c", this.buf.c, 3, gl.UNSIGNED_BYTE, true); at("ag", this.buf.a, 1, gl.UNSIGNED_BYTE, false);
      gl.drawArrays(gl.POINTS, 0, this.n);
      for (const l of ["c", "ag"]) gl.disableVertexAttribArray(gl.getAttribLocation(p, l));
      // trajectories on top
      gl.disable(gl.DEPTH_TEST); p = this.L; gl.useProgram(p);
      gl.uniformMatrix4fv(gl.getUniformLocation(p, "mvp"), false, mvp);
      this.lines.forEach((arr, a) => {
        if (!arr.length) return;
        gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.l); gl.bufferData(gl.ARRAY_BUFFER, arr, gl.DYNAMIC_DRAW);
        const l = gl.getAttribLocation(p, "p"); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, 3, gl.FLOAT, false, 0, 0);
        for (const [size, col] of [[6.5 * dpr, [1, 1, 1]], [4 * dpr, a ? A2 : A1]]) {
          gl.uniform1f(gl.getUniformLocation(p, "size"), size); gl.uniform3fv(gl.getUniformLocation(p, "col"), col); gl.drawArrays(gl.POINTS, 0, arr.length / 3);
        }
      });
    }
  }
  window.PCCamera = PCCamera; window.PCView = PCView;
})();
