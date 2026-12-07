(function () {
  const D = window.PAGE_DATA, $ = id => document.getElementById(id);
  const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
  const V = "site/static/videos/", I = "site/static/img/";
  const REF = { "Solaris": "https://solaris-wm.github.io/", "MultiWorld": "https://multi-world.github.io/", "γ-World": "https://research.nvidia.com/labs/sil/projects/gamma-world/" };
  const ref = n => REF[n] ? `<a class="ref" href="${REF[n]}" target="_blank" rel="noopener">${n}</a>` : n;

  // play a video only while it is on screen
  const io = new IntersectionObserver(es => es.forEach(e => {
    const v = e.target;
    if (e.isIntersecting) { if (v.dataset.src && !v.src) v.src = v.dataset.src; if (!v.dataset.userPaused) v.play().catch(() => {}); }
    else v.pause();
  }), { threshold: 0.25 });
  const watch = v => { io.observe(v); return v; };
  watch($("teaser"));

  // ---------------------------------------------------------------- carousels: one video per scene
  // camera trajectories, method names, agent tags and the highlight stops are baked into the videos (tools/bake_videos.py)
  function carousel(root, list, prefix) {
    const q = s => root.querySelector(s), video = q("video"), dots = q(".car-dots");
    let cur = -1;
    function show(i, play) {
      cur = (i + list.length) % list.length; const c = list[cur];
      video.poster = `${I}${prefix}_${c.id}.jpg`; video.src = `${V}${prefix}_${c.id}.mp4`; delete video.dataset.userPaused;
      const badge = q(".car-badge"); badge.textContent = c.unseen ? "unseen scene" : c.dynamic ? "dynamic scene" : "static scene"; badge.classList.toggle("dyn", c.dynamic);
      q(".car-count").textContent = `${cur + 1} / ${list.length}`;
      [...dots.children].forEach((d, k) => d.classList.toggle("on", k === cur));
      if (play) video.play().catch(() => {});
    }
    list.forEach((_, k) => { const d = el("button"); d.title = `scene ${k + 1}`; d.onclick = () => show(k, true); dots.appendChild(d); });
    q(".car-prev").onclick = () => show(cur - 1, true); q(".car-next").onclick = () => show(cur + 1, true);
    root.tabIndex = 0;
    root.addEventListener("keydown", e => { if (e.key === "ArrowLeft") show(cur - 1, true); else if (e.key === "ArrowRight") show(cur + 1, true); });
    let sx = null;                                                                 // swipe
    root.addEventListener("touchstart", e => { sx = e.touches[0].clientX; }, { passive: true });
    root.addEventListener("touchend", e => { if (sx == null) return; const dx = e.changedTouches[0].clientX - sx; sx = null; if (Math.abs(dx) > 60) show(cur + (dx < 0 ? 1 : -1), true); });
    if (list.length) { show(0, false); watch(video); }
  }
  $("bib-copy").onclick = e => navigator.clipboard.writeText($("bib-text").textContent).then(() => { e.target.textContent = "Copied"; setTimeout(() => e.target.textContent = "Copy", 1500); });
  carousel($("cmp-car"), D.cases.filter(c => c.compare), "cmp");
  carousel($("res-car"), D.cases.filter(c => !c.compare && !c.unseen), "ours");
  carousel($("unseen-car"), D.cases.filter(c => c.unseen), "ours");

  // ---------------------------------------------------------------- 3D reconstruction
  const VIEWS = {   // initial camera per scene (z up, degrees / metres), target relative to the mean camera position
    egypt_r003: { phi: 240, elev: 42, dist: 50, off: [0, 0, 1.5] },
    downtown_r008: { phi: 20, elev: 50, dist: 108, off: [-1, 10.5, 1.5] },
  };
  const cam = new PCCamera(), views = {}, cache = {};
  let scene = null, loaded = false;
  D.methods.forEach(([k, name]) => {
    const cell = el("div", "recon-cell" + (k === "ours" ? " ours" : "")), cv = el("canvas");
    cell.appendChild(cv); cell.appendChild(el("div", "name", ref(name))); const st = el("div", "stat"); cell.appendChild(st);
    $("recon-grid").appendChild(cell); views[k] = { view: new PCView(cv, cam), stat: st };
  });
  // clouds are base64 .js files loaded with a script tag, so the page also works when opened from disk (file://)
  function loadPC(key) {
    return new Promise((ok, bad) => {
      const sc = el("script"); sc.src = `site/static/pc/${key}.js`;
      sc.onload = () => { const b = atob(window.__PC[key]), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); delete window.__PC[key]; ok(u.buffer); };
      sc.onerror = bad; document.head.appendChild(sc);
    });
  }
  async function showScene(s) {
    scene = s; const si = D.recon.indexOf(s);
    [...$("recon-dots").children].forEach((d, k) => d.classList.toggle("on", k === si)); $("recon-count").textContent = `${si + 1} / ${D.recon.length}`;
    const v = VIEWS[s.id] || { phi: 0, elev: 40, dist: 2 * s.extent, off: [0, 0, 1.5] };
    cam.set({ target: [s.center[0] + v.off[0], s.center[1] + v.off[1], s.center[2] + v.off[2]], phi: v.phi, elev: v.elev, dist: v.dist });
    for (const [k] of D.methods) {
      const m = s.methods[k], w = views[k]; if (!m) { w.view.clear(); continue; }
      if (w.view.dead) { w.stat.textContent = "WebGL is not available in this browser"; continue; }
      w.view.clear(); w.stat.textContent = "loading…";
      const key = `${s.id}_${k}`;
      (cache[key] || (cache[key] = loadPC(key))).then(buf => {
        if (scene !== s) return;
        w.view.setData(buf, m.n, s.lo, s.hi, m.cams); w.stat.textContent = "";
      }).catch(e => { w.stat.textContent = "could not load the point cloud"; console.error(e); });
    }
  }
  D.recon.forEach((s, k) => { const d = el("button"); d.title = `scene ${k + 1}`; d.onclick = () => showScene(s); $("recon-dots").appendChild(d); });
  const reconStep = d => { const n = D.recon.length; showScene(D.recon[(D.recon.indexOf(scene) + d + n) % n]); };
  $("recon-car").querySelector(".car-prev").onclick = () => reconStep(-1); $("recon-car").querySelector(".car-next").onclick = () => reconStep(1);
  $("recon-mode").querySelectorAll("button").forEach(b => b.onclick = () => {
    $("recon-mode").querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b));
    for (const k in views) { views[k].view.mode = b.dataset.mode === "agent" ? 1 : 0; views[k].view.request(); }
  });
  $("recon-zin").onclick = () => cam.zoom(0.8); $("recon-zout").onclick = () => cam.zoom(1.25); $("recon-reset").onclick = () => cam.reset();
  // deep links: ?recon=<scene id>&mode=agent&anchor
  const Q = new URLSearchParams(location.search), q0 = D.recon.find(s => s.id === Q.get("recon")) || D.recon[0];
  if (Q.get("mode") === "agent") $("recon-mode").querySelector('[data-mode="agent"]').click();
  if (D.recon.length) new IntersectionObserver((es, o) => { if (es.some(e => e.isIntersecting) && !loaded) { loaded = true; showScene(q0); o.disconnect(); } },
    { rootMargin: "600px" }).observe($("recon"));

  // ---------------------------------------------------------------- quantitative results (Table 1 of the paper)
  const QG = [["Scene consistency", [["TSED", 1], ["MEt3R", 0], ["RPE", 0]]], ["Camera control", [["Rot.", 0], ["Trans.", 0]]],
              ["Visual quality", [["FVD", 0], ["FID", 0]]], ["Fidelity", [["PSNR", 1], ["SSIM", 1], ["LPIPS", 0]]]];
  const QT = [["Static scenes", false, {
    "Solaris": ["0.277", "0.379", "0.432", "0.989", "3.643", "93.69", "17.82", "11.99", "0.336", "0.474"],
    "γ-World": ["0.154", "0.432", "0.449", "1.051", "3.692", "97.77", "19.16", "11.98", "0.334", "0.480"],
    "MultiWorld": ["0.182", "0.401", "0.431", "1.042", "1.718", "75.38", "16.49", "12.70", "0.360", "0.440"],
    "Ours": ["0.742", "0.297", "0.380", "0.495", "0.790", "67.00", "15.69", "14.70", "0.439", "0.339"] }],
  ["Dynamic scenes", true, {
    "Solaris": ["0.403", "0.271", "0.366", "1.003", "2.633", "71.78", "12.84", "13.30", "0.417", "0.395"],
    "γ-World": ["0.127", "0.355", "0.369", "1.036", "2.916", "69.31", "12.62", "12.66", "0.395", "0.430"],
    "MultiWorld": ["0.213", "0.315", "0.400", "0.916", "1.311", "56.59", "11.56", "14.29", "0.452", "0.334"],
    "Ours": ["0.822", "0.246", "0.367", "0.412", "0.778", "58.55", "11.62", "16.31", "0.541", "0.250"] }]];
  const qm = QG.flatMap(g => g[1]);
  $("quant-tables").innerHTML = QT.map(([title, dyn, rows]) => {
    const names = Object.keys(rows);
    const rank = qm.map(([, up], j) => { const v = [...new Set(names.map(n => +rows[n][j]))].sort((a, b) => up ? b - a : a - b); return [v[0], v[1]]; });
    return `<div class="quant-card"><div class="quant-title"><span class="badge${dyn ? " dyn" : ""}">${title}</span></div><div class="quant-scroll"><table class="quant">
      <thead><tr><th rowspan="2" class="m">Method</th>${QG.map(g => `<th colspan="${g[1].length}" class="g">${g[0]}</th>`).join("")}</tr>
      <tr>${QG.map(g => g[1].map(([n, up], k) => `<th class="${k ? "" : "gs"}">${n} <span class="ar">${up ? "↑" : "↓"}</span></th>`).join("")).join("")}</tr></thead>
      <tbody>${names.map(n => `<tr class="${n === "Ours" ? "ours" : ""}"><td class="m">${ref(n)}</td>${rows[n].map((x, j) => {
        const gs = QG.some((g, gi) => QG.slice(0, gi).reduce((a, h) => a + h[1].length, 0) === j) ? "gs" : "";
        return `<td class="${gs}${+x === rank[j][0] ? " best" : +x === rank[j][1] ? " second" : ""}">${x}</td>`; }).join("")}</tr>`).join("")}</tbody></table></div></div>`;
  }).join("");

  // ---------------------------------------------------------------- anchor viewers (a few MB each): one iframe, loaded when the section comes close
  const AN = 5; let ai = 0, aOn = false;                       // number of site/static/anchor/viewer_<n>.html examples
  function loadAnchor(i, play) {
    ai = (i + AN) % AN; const frame = $("anchor-frame"); frame.querySelectorAll("iframe").forEach(f => f.remove());
    if (!$("anchor-load")) frame.appendChild(Object.assign(el("span", "hint", "loading viewer…"), { id: "anchor-load" }));
    const f = el("iframe"); f.title = "Anchor refinement viewer"; f.src = `site/static/anchor/viewer_${ai + 1}.html`;
    f.addEventListener("load", () => { const n = $("anchor-load"); if (n) n.remove(); if (play) setTimeout(() => f.contentWindow.postMessage("anchor-play", "*"), 600); });
    frame.appendChild(f);
    [...$("anchor-dots").children].forEach((d, k) => d.classList.toggle("on", k === ai)); $("anchor-count").textContent = `${ai + 1} / ${AN}`;
  }
  for (let k = 0; k < AN; k++) { const d = el("button"); d.title = `example ${k + 1}`; d.onclick = () => loadAnchor(k, true); $("anchor-dots").appendChild(d); }
  $("anchor-car").querySelector(".car-prev").onclick = () => loadAnchor(ai - 1, true); $("anchor-car").querySelector(".car-next").onclick = () => loadAnchor(ai + 1, true);
  new IntersectionObserver((es, o) => { if (es.some(e => e.isIntersecting)) { if (!$("anchor-frame").querySelector("iframe")) loadAnchor(0, false); o.disconnect(); } }, { rootMargin: "500px" }).observe($("anchors"));
  // start the refinement animation the first time the viewer is really on screen
  new IntersectionObserver((es, o) => {
    if (!es.some(e => e.isIntersecting) || aOn) return; aOn = true;
    const f = $("anchor-frame").querySelector("iframe"); if (!f) return;
    const go = () => setTimeout(() => f.contentWindow.postMessage("anchor-play", "*"), 600);
    $("anchor-load") ? f.addEventListener("load", go) : go(); o.disconnect();
  }, { threshold: 0.6 }).observe($("anchor-frame"));
})();
