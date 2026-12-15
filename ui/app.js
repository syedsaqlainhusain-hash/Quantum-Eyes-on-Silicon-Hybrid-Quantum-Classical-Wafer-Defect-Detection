import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { CSS2DRenderer, CSS2DObject } from "three/addons/renderers/CSS2DRenderer.js";
import model from "./model.js";
import { inspect, parseWaferMap } from "./predict.js";

const $ = (id) => document.getElementById(id);
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;
const NICE = { none: "Normal" };
const nice = (label) => esc(NICE[label] ?? label);
const fmt = (v, d = 2) => v.toFixed(d);
const esc = (v) => String(v).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const STAGES = ["Load", "Encode 1", "Layer 1", "Encode 2", "Layer 2", "Encode 3", "Layer 3"];

const demo = await (await fetch("data/demo.json")).json();
const N = model.qubits;
const state = { wafer: null, task: "detection", t: -1, playing: !REDUCED, runs: {}, filter: "all", autoNext: false };

// ---------- 3D scene ----------
const host = $("scene");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
host.appendChild(renderer.domElement);
const labels = new CSS2DRenderer();
labels.domElement.style.cssText = "position:absolute;inset:0;pointer-events:none";
host.appendChild(labels.domElement);

const scene = new THREE.Scene();
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.5;
const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 200);
camera.position.set(-2.6, 3.4, 21);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(-2.4, 0, 0);
controls.enableDamping = true;
controls.minDistance = 6;
controls.maxDistance = 40;
scene.add(new THREE.AmbientLight(0x6688cc, 0.35));
const key = new THREE.DirectionalLight(0xffffff, 1.4);
key.position.set(-6, 8, 10);
scene.add(key);

const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.55, 0.4, 0.86);
composer.addPass(bloom);
composer.addPass(new OutputPass());

function label(text, cls, parent, pos) {
  const el = document.createElement("div");
  el.className = `label3d ${cls ?? ""}`;
  el.innerHTML = text;
  const obj = new CSS2DObject(el);
  obj.position.copy(pos);
  parent.add(obj);
  return el;
}

// Silicon wafer: an iridescent disc with one box per die.
const WAFER_R = 3.1;
const wafer = new THREE.Group();
wafer.position.set(-8.2, 0, 0);
wafer.rotation.set(-0.35, 0.55, 0);
scene.add(wafer);
const spinner = new THREE.Group();
wafer.add(spinner);
const disc = new THREE.Mesh(
  new THREE.CylinderGeometry(WAFER_R, WAFER_R, 0.1, 128),
  new THREE.MeshPhysicalMaterial({ color: 0x8a9bb8, metalness: 0.85, roughness: 0.22, iridescence: 0.9,
    iridescenceIOR: 1.35, iridescenceThicknessMinimum: 200, iridescenceThicknessMaximum: 600 }),
);
disc.rotation.x = Math.PI / 2;
spinner.add(disc);
const dieGeo = new THREE.BoxGeometry(1, 1, 1);
const passMat = new THREE.MeshStandardMaterial({ color: 0x3a4d6e, metalness: 0.4, roughness: 0.5 });
const failMat = new THREE.MeshStandardMaterial({ color: 0xff5a3a, emissive: 0xff3a1a, emissiveIntensity: 0.7 });
let dieMeshes = [];

function buildWafer(map) {
  dieMeshes.forEach((m) => { spinner.remove(m); m.dispose(); });
  const H = map.length, W = map[0].length;
  const cell = (2 * WAFER_R * 0.9) / Math.max(H, W);
  const cells = { 1: [], 2: [] };
  map.forEach((row, r) => [...row].forEach((v, c) => v !== "0" && cells[v].push([r, c])));
  const m4 = new THREE.Matrix4();
  dieMeshes = [[cells[1], passMat, 0.06], [cells[2], failMat, 0.34]].map(([list, mat, h]) => {
    const mesh = new THREE.InstancedMesh(dieGeo, mat, Math.max(list.length, 1));
    mesh.count = list.length;
    list.forEach(([r, c], i) => {
      m4.compose(new THREE.Vector3((c - (W - 1) / 2) * cell, -(r - (H - 1) / 2) * cell, 0.05 + h / 2),
        new THREE.Quaternion(), new THREE.Vector3(cell * 0.86, cell * 0.86, h));
      mesh.setMatrixAt(i, m4);
    });
    spinner.add(mesh);
    return mesh;
  });
}

// Quantum circuit: 8 rails, three layers of encode, trainable and entangling gates.
const RAIL_Y = (i) => (3.5 - i) * 0.82;
const X0 = -3.6, LAYER_W = 3.05;
const COL = (l) => ({ enc: X0 + 0.9 + l * LAYER_W, rot: X0 + 1.8 + l * LAYER_W, cnot: X0 + 2.75 + l * LAYER_W });
const BLOCH_X = X0 + 3 * LAYER_W + 1.45;
const STAGE_X = [X0 + 0.25, ...[0, 1, 2].flatMap((l) => [COL(l).enc + 0.45, COL(l).cnot + 0.55])];
const circuit = new THREE.Group();
scene.add(circuit);
const railMat = new THREE.MeshBasicMaterial({ color: 0x22b3d6, transparent: true, opacity: 0.35 });
const gates = [];
const encMat = () => new THREE.MeshStandardMaterial({ color: 0x0e3a48, emissive: 0x22b3d6, emissiveIntensity: 0.5, metalness: 0.3, roughness: 0.3 });
const rotMat = () => new THREE.MeshStandardMaterial({ color: 0x241a4a, emissive: 0x9b7bff, emissiveIntensity: 0.45, metalness: 0.3, roughness: 0.3 });
const cnotMat = new THREE.MeshStandardMaterial({ color: 0x9b7bff, emissive: 0x9b7bff, emissiveIntensity: 0.6 });
const qubitLabels = [];
for (let i = 0; i < N; i++) {
  const rail = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.018, BLOCH_X - X0, 8), railMat);
  rail.rotation.z = Math.PI / 2;
  rail.position.set((X0 + BLOCH_X) / 2, RAIL_Y(i), 0);
  circuit.add(rail);
  qubitLabels.push(label(`q${i}`, "", circuit, new THREE.Vector3(X0 - 0.95, RAIL_Y(i), 0)));
}
for (let l = 0; l < 3; l++) {
  const c = COL(l);
  for (let i = 0; i < N; i++) {
    const enc = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.42, 0.42), encMat());
    enc.position.set(c.enc, RAIL_Y(i), 0);
    const rot = new THREE.Mesh(new THREE.OctahedronGeometry(0.27), rotMat());
    rot.position.set(c.rot, RAIL_Y(i), 0);
    circuit.add(enc, rot);
    gates.push({ mesh: enc, x: c.enc, base: 0.5, kind: "enc", l, i }, { mesh: rot, x: c.rot, base: 0.45, kind: "rot", l, i });
  }
  for (let i = 0; i < N; i++) {
    const t = (i + 1) % N, x = c.cnot + (i - 3.5) * 0.09;
    const ctrl = new THREE.Mesh(new THREE.SphereGeometry(0.07, 12, 12), cnotMat);
    ctrl.position.set(x, RAIL_Y(i), 0);
    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.13, 0.025, 8, 24), cnotMat);
    ring.position.set(x, RAIL_Y(t), 0);
    const len = Math.abs(RAIL_Y(i) - RAIL_Y(t));
    const wire = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, len, 6), cnotMat);
    wire.position.set(x, (RAIL_Y(i) + RAIL_Y(t)) / 2, t === 0 ? -0.18 : 0);
    circuit.add(ctrl, ring, wire);
  }
  label(`Layer ${l + 1}`, "col", circuit, new THREE.Vector3(c.rot, RAIL_Y(0) + 0.7, 0));
}
label("Measure", "col", circuit, new THREE.Vector3(BLOCH_X, RAIL_Y(0) + 0.7, 0));

// Scan plane that sweeps through the circuit as the state is computed.
const scan = new THREE.Mesh(new THREE.PlaneGeometry(0.05, RAIL_Y(0) - RAIL_Y(N - 1) + 1.2),
  new THREE.MeshBasicMaterial({ color: 0x7fe7ff, transparent: true, opacity: 0.8 }));
circuit.add(scan);

// Bloch spheres: the arrow is each qubit's state; a shorter arrow means it is entangled with others.
const blochs = [];
const arrowMat = new THREE.MeshStandardMaterial({ color: 0xbff4ff, emissive: 0x7fe7ff, emissiveIntensity: 1.4 });
const UP = new THREE.Vector3(0, 1, 0);
for (let i = 0; i < N; i++) {
  const g = new THREE.Group();
  g.position.set(BLOCH_X, RAIL_Y(i), 0);
  g.add(new THREE.Mesh(new THREE.SphereGeometry(0.34, 14, 10),
    new THREE.MeshBasicMaterial({ color: 0x22b3d6, wireframe: true, transparent: true, opacity: 0.07 })));
  g.add(new THREE.Mesh(new THREE.SphereGeometry(0.33, 24, 16),
    new THREE.MeshStandardMaterial({ color: 0x0b2a3a, transparent: true, opacity: 0.35, depthWrite: false })));
  const eq = new THREE.Mesh(new THREE.TorusGeometry(0.34, 0.006, 6, 48), railMat);
  eq.rotation.x = Math.PI / 2;
  g.add(eq);
  // Solid arrow along +y, rotated and stretched to the qubit's Bloch vector each frame.
  const arrow = new THREE.Group();
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, 1, 8), arrowMat);
  shaft.position.y = 0.5;
  const head = new THREE.Mesh(new THREE.ConeGeometry(0.06, 0.12, 12), arrowMat);
  arrow.add(shaft, head);
  arrow.userData = { shaft, head };
  g.add(arrow);
  circuit.add(g);
  blochs.push({ arrow, text: label("", "z", circuit, new THREE.Vector3(BLOCH_X + 1.2, RAIL_Y(i), 0)) });
}

// Data streams: particles carry the eight encoded values from the wafer to the qubits.
const STREAM = 26;
const streamGeo = new THREE.BufferGeometry();
streamGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(N * STREAM * 3), 3));
const streamMat = new THREE.PointsMaterial({ color: 0x7fe7ff, size: 0.09, transparent: true, opacity: 0.9 });
scene.add(new THREE.Points(streamGeo, streamMat));
const curves = Array.from({ length: N }, (_, i) => new THREE.QuadraticBezierCurve3(
  new THREE.Vector3(-8.2, 0, 0.6), new THREE.Vector3(-5.2, RAIL_Y(i) * 0.4, 1.4), new THREE.Vector3(X0, RAIL_Y(i), 0)));

function resize() {
  const { clientWidth: w, clientHeight: h } = host;
  renderer.setSize(w, h);
  composer.setSize(w, h);
  labels.setSize(w, h);
  camera.aspect = w / h;
  if (!w || !h) return;
  camera.position.z = w / h < 1.4 ? 28 : 21;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(host);

// ---------- Animation ----------
const lerp = (a, b, f) => a + (b - a) * f;
let last = performance.now();
renderer.setAnimationLoop((now) => {
  const dt = Math.min((now - last) / 1000, 0.25);
  last = now;
  if (!host.clientWidth) return;
  const run = state.runs[state.task];
  if (state.playing && run) {
    state.t += dt * 0.95;
    if (state.t >= 6) {
      state.t = 6;
      onCircuitFinished();
    }
    $("scrub").value = state.t;
  }
  if (!REDUCED) spinner.rotation.z += dt * 0.12;

  const t = Math.max(state.t, 0);
  const k = Math.min(Math.floor(t), 5), f = t - k;
  const scanX = state.t < 0 ? STAGE_X[0] : lerp(STAGE_X[k], STAGE_X[k + 1], f);
  scan.position.x = scanX;
  scan.material.opacity = state.t < 0 ? 0.15 : 0.75;
  for (const g of gates) g.mesh.material.emissiveIntensity = g.base + 2.2 * Math.exp(-(((g.x - scanX) / 0.32) ** 2));

  if (run) {
    const a = run.snapshots[k].bloch, b = run.snapshots[k + 1].bloch;
    blochs.forEach((bl, i) => {
      const v = new THREE.Vector3(...[0, 1, 2].map((j) => lerp(a[i][j], b[i][j], state.t < 0 ? 0 : f)));
      // Physics axes (x, y, z) drawn as (x, z, -y) so |0> points up.
      const dir = new THREE.Vector3(v.x, v.z, -v.y);
      const len = dir.length();
      bl.arrow.visible = len > 0.03;
      if (len > 0.03) {
        const L = 0.34 * Math.min(len, 1), { shaft, head } = bl.arrow.userData;
        bl.arrow.quaternion.setFromUnitVectors(UP, dir.normalize());
        shaft.scale.y = Math.max(L - 0.1, 0.001);
        shaft.position.y = shaft.scale.y / 2;
        head.position.y = Math.max(L - 0.06, 0.06);
      }
      bl.text.innerHTML = state.t >= 6 ? `⟨Z⟩ <b>${fmt(v.z)}</b>` : "";
    });
  }

  // Particles flow while data is being loaded and encoded.
  const flowing = state.t < 1.2;
  const pos = streamGeo.attributes.position.array;
  for (let i = 0; i < N; i++)
    for (let p = 0; p < STREAM; p++) {
      const u = (p / STREAM + now / 2600 + i * 0.07) % 1;
      const pt = curves[i].getPoint(u);
      pos.set([pt.x, pt.y, pt.z], (i * STREAM + p) * 3);
    }
  streamGeo.attributes.position.needsUpdate = true;
  streamMat.opacity = lerp(streamMat.opacity, flowing ? 0.9 : 0.12, 0.08);

  controls.update();
  composer.render();
  labels.render(scene, camera);
  updateTimeline();
});

// ---------- Wafer selection and pipeline ----------
// Runs the whole pipeline in the browser: features, compression and both circuits.
function load(wafer) {
  const result = inspect(wafer.map.map((row) => [...row].map(Number)));
  state.wafer = wafer;
  state.runs = result;
  state.defect = result.isDefect;
  state.forceDetermination = false;
  if (wafer.python) {
    let worst = 0;
    for (const task of ["detection", "determination"])
      result[task].probs.forEach((p, i) => (worst = Math.max(worst, Math.abs(p - wafer.python[task][i]))));
    state.runs.worst = worst;
  }
  buildWafer(wafer.map);
  document.querySelectorAll(".thumb").forEach((el) => el.classList.toggle("active", demo.wafers[+el.dataset.i] === wafer.source));
  setTask("detection", true);
}

function select(index) {
  const w = demo.wafers[index];
  load({ map: w.map, label: w.label, lot: w.lot, python: { detection: w.detection, determination: w.determination }, source: w });
}

function setTask(task, restart) {
  state.task = task;
  document.querySelectorAll(".circuit-toggle button").forEach((b) => b.classList.toggle("active", b.dataset.task === task));
  if (restart) state.t = REDUCED ? 6 : -1;
  const angles = state.runs[task].angles;
  qubitLabels.forEach((el, i) => (el.innerHTML = `q${i} <b style="color:#7fe7ff">${angles[i] >= 0 ? "+" : ""}${fmt(angles[i])}</b>`));
  gates.filter((g) => g.kind === "rot").forEach((g) => {
    const [phi, theta, omega] = model.circuits[task].weights[g.l][g.i];
    g.mesh.rotation.set(theta, phi, omega);
  });
  if (!REDUCED) state.playing = true;
  syncPlay();
  renderReport();
}

function onCircuitFinished() {
  if (state.task === "detection" && state.defect && state.playing) {
    state.playing = false;
    syncPlay();
    setTimeout(() => setTask("determination", true), 900);
  } else {
    state.playing = false;
    syncPlay();
  }
}

function syncPlay() {
  $("play").textContent = state.playing ? "❚❚" : "▶";
  $("play").setAttribute("aria-label", state.playing ? "Pause" : "Play");
}

function updateTimeline() {
  const stage = state.t < 0 ? "Loading wafer features into the qubits" : `${STAGES[Math.min(Math.round(state.t), 6)]}`;
  const which = state.task === "detection" ? "Step 1 of 2 · <b>Detection circuit</b>" : "Step 2 of 2 · <b>Determination circuit</b>";
  const html = `${which} · ${state.t >= 6 ? "Measured" : stage}`;
  if ($("banner").innerHTML !== html) $("banner").innerHTML = html;
  document.querySelectorAll("#ticks span").forEach((s, i) => s.classList.toggle("on", Math.round(state.t) === i));
}

// ---------- Panels ----------
function prettyFeature(name) {
  let m;
  if (name === "fail_rate") return "Overall failure rate";
  if ((m = name.match(/^ring(\d)_fail_rate$/))) return `Failure rate in ring ${+m[1] + 1} of 8 (1 = centre)`;
  if ((m = name.match(/^(inner|outer)_harmonic(\d)$/))) return `${m[1] === "inner" ? "Inner" : "Edge"} failures bunched on one side (${m[2]})`;
  const table = { proj_peak_max: "Strongest line of failures", proj_peak_mean: "Average line strength", proj_peak_std: "Line strength varies by direction",
    proj_std_max: "Uneven failures across the wafer", proj_std_mean: "Average unevenness", n_regions: "Number of failing clusters",
    largest_area: "Size of largest cluster", largest_share: "Share of failures in largest cluster", largest_major: "Length of largest cluster",
    largest_minor: "Width of largest cluster", largest_elongation: "How stretched the largest cluster is", largest_radius: "Distance of largest cluster from centre",
    largest_extent: "How solid the largest cluster is" };
  return table[name] ?? name;
}

function dial(angle, i) {
  const a = angle, r = 20, cx = 24, cy = 24;
  const x = cx + r * Math.sin(a), y = cy - r * Math.cos(a);
  return `<div class="dial"><svg viewBox="0 0 48 30"><path d="M4 24 A20 20 0 0 1 44 24" fill="none" stroke="#1f2b42" stroke-width="3"/>
    <line x1="${cx}" y1="${cy}" x2="${x}" y2="${y}" stroke="#22b3d6" stroke-width="2.5" stroke-linecap="round"/>
    <circle cx="${cx}" cy="${cy}" r="2.5" fill="#e6edf7"/></svg>q${i} <span class="num">${a >= 0 ? "+" : ""}${fmt(a)}</span></div>`;
}

function renderReport() {
  if (state.wafer == null) return;
  const w = state.wafer;
  const det = state.runs.detection, dtm = state.runs.determination;
  const p = det.probs[1], thr = model.detection_threshold;
  const known = w.label != null;
  const truthDefect = w.label !== "none";
  const cls = model.circuits.determination.classes;
  const order = dtm.probs.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
  const predicted = cls[order[0][1]];
  const showType = state.defect || state.forceDetermination;
  const right = state.defect === truthDefect && (!truthDefect || !state.defect || predicted === w.label);
  const outcome = !state.defect && !truthDefect ? "Correct" : state.defect !== truthDefect
    ? (state.defect ? "False alarm" : "Missed defect") : predicted === w.label ? "Correct" : "Wrong defect type";

  const { mean, scale } = model.reducers.detection;
  const stood = state.runs.features.map((f, i) => [(f - mean[i]) / scale[i], i]).sort((a, b) => Math.abs(b[0]) - Math.abs(a[0])).slice(0, 4);
  $("report").innerHTML = `
    <div class="card">
      ${known ? `<h3><span>Wafer</span><span class="num">${esc(w.lot)}</span></h3>
      <div class="verdict">${nice(w.label)} <span class="sub" style="font-weight:400">true label from the dataset</span></div>
      <div class="sub" style="margin-top:6px">Pipeline result: <span class="pill ${right ? "good" : "bad"}">${right ? "✓" : "✗"} ${outcome}</span></div>`
      : `<h3><span>Wafer</span><span class="num">${w.map.length} × ${w.map[0].length}</span></h3>
      <div class="verdict">${esc(w.name)}</div>
      <div class="sub" style="margin-top:6px">Your input has no true label, so the result can't be scored.</div>`}
    </div>
    <div class="card">
      <h3><span>1 · Detection</span><span>quantum circuit</span></h3>
      <div class="verdict">${state.defect ? "Defect detected" : "No defect found"}</div>
      <div class="meter" title="Defect probability"><span style="width:${p * 100}%"></span><i style="left:${thr * 100}%"></i></div>
      <div class="sub">Defect probability <span class="num">${fmt(p)}</span>. The alarm level is <span class="num">${fmt(thr)}</span>, chosen on validation wafers.</div>
    </div>
    <div class="card">
      <h3><span>2 · Determination</span><span>quantum circuit</span></h3>
      ${showType ? `<div class="bars">${order.map(([v, i]) => `
        <div class="bar-row ${i === order[0][1] ? "top" : ""}"><span>${esc(cls[i])}${known && cls[i] === w.label ? '<span class="tag">true</span>' : ""}</span>
        <div class="track2"><span style="width:${v * 100}%"></span></div><span class="num">${Math.round(v * 100)}%</span></div>`).join("")}</div>
        ${state.defect ? "" : '<div class="sub" style="margin-top:8px">For reference only. This model was trained on defective wafers, and detection found no defect here.</div>'}`
        : `<div class="sub">Not run, because the wafer passed detection.</div><button class="link-btn" id="force">Classify the defect type anyway</button>`}
    </div>
    <div class="card">
      <h3><span>Qubit inputs</span><span>${state.task}</span></h3>
      <div class="angles">${state.runs[state.task].angles.map(dial).join("")}</div>
      <div class="sub" style="margin-top:8px">28 wafer features are compressed to 8 rotation angles, one per qubit.</div>
    </div>
    <div class="card">
      <h3><span>What stood out</span><span>vs. typical wafer</span></h3>
      <ul class="stood">${stood.map(([z, i]) => `<li><span>${prettyFeature(model.feature_names[i])}</span>
        <span class="num" style="color:var(--muted)">${z > 0 ? "high" : "low"} ${z > 0 ? "+" : ""}${fmt(z, 1)}σ</span></li>`).join("")}</ul>
    </div>
    <div class="verify">${w.python ? `Browser result matches the Python model (largest difference ${state.runs.worst.toExponential(1)})`
      : "Computed in your browser with the trained model"}</div>`;
  const force = $("force");
  if (force) force.onclick = () => { state.forceDetermination = true; setTask("determination", true); };
}

function thumb(w) {
  const H = w.map.length, W = w.map[0].length;
  const c = document.createElement("canvas");
  c.width = W; c.height = H;
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(W, H);
  const col = { 1: [58, 77, 110], 2: [255, 90, 58] };
  w.map.forEach((row, r) => [...row].forEach((v, x) => {
    if (v === "0") return;
    img.data.set([...col[v], 255], (r * W + x) * 4);
  }));
  ctx.putImageData(img, 0, 0);
  return c;
}

function renderLibrary() {
  const labelsAll = ["all", "none", ...model.circuits.determination.classes];
  $("filters").innerHTML = labelsAll.map((l) => `<button class="chip ${state.filter === l ? "active" : ""}" data-l="${esc(l)}" aria-pressed="${state.filter === l}">${l === "all" ? "All" : nice(l)}</button>`).join("");
  const lib = $("library");
  lib.innerHTML = "";
  demo.wafers.forEach((w, i) => {
    if (state.filter !== "all" && w.label !== state.filter) return;
    const b = document.createElement("button");
    b.className = `thumb ${state.wafer?.source === w ? "active" : ""}`;
    b.dataset.i = i;
    b.title = `${NICE[w.label] ?? w.label} · ${w.lot}`;
    b.setAttribute("aria-label", `Wafer from ${w.lot}, labelled ${NICE[w.label] ?? w.label}`);
    b.appendChild(thumb(w));
    b.onclick = () => select(i);
    lib.appendChild(b);
  });
}

$("filters").addEventListener("click", (e) => {
  const l = e.target.closest(".chip")?.dataset.l;
  if (!l) return;
  state.filter = l;
  renderLibrary();
});
$("play").onclick = () => {
  if (state.t >= 6) state.t = -1;
  state.playing = !state.playing;
  syncPlay();
};
$("scrub").oninput = (e) => { state.t = +e.target.value; state.playing = false; syncPlay(); };
document.querySelectorAll(".circuit-toggle button").forEach((b) => (b.onclick = () => setTask(b.dataset.task, true)));
$("ticks").innerHTML = STAGES.map((s, i) => `<span style="left:${((i + 1) / 7) * 100}%${i === 6 ? ";transform:translateX(-100%)" : ""}">${s}</span>`).join("");

// Header statistics
const ds = demo.dataset;
$("stats").innerHTML = [[ds.total, "wafers in WM-811K"], [ds.labelled, "labelled"], [ds.defective, "defective"], [N, "qubits"]]
  .map(([v, t]) => `<div class="stat"><b>${v.toLocaleString("en-US")}</b><span>${t}</span></div>`).join("");

// ---------- Results view ----------
const tip = $("tooltip");
function showTip(e, html) { tip.innerHTML = html; tip.hidden = false; tip.style.left = `${e.clientX + 14}px`; tip.style.top = `${e.clientY + 12}px`; }

function barChart(task) {
  const rows = demo.comparison[task];
  const lo = 0.4, hi = 1, sx = (v) => ((Math.max(v, lo) - lo) / (hi - lo)) * 100;
  return `<div class="axis"><span></span><div><span>${lo}</span><span>0.6</span><span>0.8</span><span>1.0</span></div><span></span></div>` +
    rows.map((r, i) => `<div class="hbar ${r.model === "Quantum" ? "q" : ""}" data-task="${task}" data-i="${i}">
      <span>${r.model === "Quantum" ? "Quantum circuit (ours)" : esc(r.model)}</span>
      <div class="t"><span style="width:${sx(r.macro_f1[0])}%"></span>
      ${r.runs > 1 ? "" : "<!--"}<i style="left:${sx(r.macro_f1[0] - r.macro_f1[1])}%;width:${sx(r.macro_f1[0] + r.macro_f1[1]) - sx(r.macro_f1[0] - r.macro_f1[1])}%"></i>${r.runs > 1 ? "" : "-->"}</div>
      <span class="num">${fmt(r.macro_f1[0], 3)}${r.runs > 1 ? ` ± ${fmt(r.macro_f1[1], 3)}` : ""}</span></div>`).join("");
}

function table(task) {
  return `<table><thead><tr><th>Model</th><th>Macro F1</th><th>Accuracy</th><th>Balanced acc.</th><th>Parameters</th><th>Train time</th></tr></thead><tbody>${
    demo.comparison[task].map((r) => `<tr><td>${esc(r.model)}</td><td class="num">${fmt(r.macro_f1[0], 3)}</td><td class="num">${fmt(r.accuracy[0], 3)}</td>
    <td class="num">${fmt(r.balanced_accuracy[0], 3)}</td><td class="num">${r.parameters ?? "–"}</td><td class="num">${fmt(r.seconds[0], 1)} s</td></tr>`).join("")}</tbody></table>`;
}

function confusion() {
  const q = demo.comparison.determination.find((r) => r.model === "Quantum");
  const cls = model.circuits.determination.classes, cm = q.confusion;
  const cols = `grid-template-columns: 80px repeat(${cls.length}, 1fr)`;
  let html = `<div class="cm" style="${cols}"><div></div>${cls.map((c) => `<div class="h">${esc(c)}</div>`).join("")}`;
  cm.forEach((row, i) => {
    const total = row.reduce((a, b) => a + b, 0) || 1;
    html += `<div class="h" style="justify-content:end;display:flex;align-items:center">${esc(cls[i])}</div>` + row.map((v, j) => {
      const s = v / total;
      return `<div data-tip="${esc(cls[i])} predicted as ${esc(cls[j])}: ${v} wafers (${Math.round(s * 100)}% of true ${cls[i]})"
        style="background:rgba(34,179,214,${0.06 + 0.94 * s});color:${s > 0.5 ? "#06121a" : "#8b9ab3"}">${Math.round(s * 100)}</div>`;
    }).join("");
  });
  return html + "</div>";
}

function renderResults() {
  const best = (task) => demo.comparison[task].filter((r) => !r.model.includes("28")).sort((a, b) => b.macro_f1[0] - a.macro_f1[0])[0];
  const q = (task) => demo.comparison[task].find((r) => r.model === "Quantum");
  const runs = q("detection").runs;
  $("results-view").innerHTML = `
    <p class="lead">${runs > 1 ? `Scores are averaged over <strong>${runs} runs</strong>, each with a different data split.` : "Scores come from <strong>1 run</strong>."} Test wafers come from production lots never seen in training.
    Every model except the last row sees the <strong>same 8 inputs</strong> as the quantum circuit. Detection: quantum macro F1
    <strong>${fmt(q("detection").macro_f1[0], 3)}</strong> vs best classical <strong>${fmt(best("detection").macro_f1[0], 3)}</strong>.
    Determination: <strong>${fmt(q("determination").macro_f1[0], 3)}</strong> vs <strong>${fmt(best("determination").macro_f1[0], 3)}</strong>.</p>
    <div class="results-grid">
      <div class="card"><h3><span>Detection · macro F1</span><span>normal vs defect</span></h3>${barChart("detection")}</div>
      <div class="card"><h3><span>Determination · macro F1</span><span>8 defect types</span></h3>${barChart("determination")}</div>
      <div class="card wide cm-card"><h3><span>Quantum determination · confusion matrix</span><span>% of each true class, all runs</span></h3>${confusion()}
        <div class="sub" style="margin-top:8px">Rows are the true defect type and columns the predicted type. A strong diagonal means correct answers.</div></div>
      <div class="card"><h3><span>Detection · table</span></h3>${table("detection")}</div>
      <div class="card"><h3><span>Determination · table</span></h3>${table("determination")}</div>
      <div class="card wide sub">Data: MIR-WM811K. Ming-Ju Wu, Jyh-Shing Roger Jang and Jui-Long Chen, "Wafer Map Failure Pattern Recognition and
        Similarity Ranking for Large-Scale Data Sets," IEEE Transactions on Semiconductor Manufacturing, 28(1), 1-12, 2015, doi:10.1109/TSM.2014.2364237.
        MIR-WM811K: Dataset for wafer map failure pattern recognition, 2015, http://mirlab.org/dataset/public/</div>
    </div>`;
}

document.querySelector(".views").addEventListener("click", (e) => {
  const v = e.target.closest(".view-btn")?.dataset.view;
  if (!v) return;
  document.querySelectorAll(".view-btn").forEach((b) => { b.classList.toggle("active", b.dataset.view === v); b.setAttribute("aria-pressed", b.dataset.view === v); });
  $("inspect-view").hidden = v !== "inspect";
  $("results-view").hidden = v !== "results";
  if (v === "inspect") resize();
});
$("results-view").addEventListener("mousemove", (e) => {
  const bar = e.target.closest(".hbar"), cell = e.target.closest("[data-tip]");
  if (bar) {
    const r = demo.comparison[bar.dataset.task][bar.dataset.i];
    showTip(e, `<b>${esc(r.model)}</b><br>Macro F1 ${fmt(r.macro_f1[0], 3)} ± ${fmt(r.macro_f1[1], 3)}<br>Accuracy ${fmt(r.accuracy[0], 3)}<br>Training ${fmt(r.seconds[0], 1)} s${r.parameters ? `<br>${r.parameters} trainable parameters` : ""}`);
  } else if (cell) showTip(e, cell.dataset.tip);
  else tip.hidden = true;
});
$("results-view").addEventListener("mouseleave", () => (tip.hidden = true));

renderLibrary();
renderResults();
resize();
select(demo.wafers.findIndex((w) => w.label === "Edge-Ring"));
setupEditor();
$("loading").remove();

// ---------- Your wafer: draw, generate or upload a wafer map ----------
function setupEditor() {
  const canvas = $("editor");
  const ctx = canvas.getContext("2d");
  let size = 36, grid = [], brush = 2, painting = false;
  const inside = (r, c) => Math.hypot(r - (size - 1) / 2, c - (size - 1) / 2) <= size / 2 - 0.3;
  const polar = (r, c) => {
    const y = (r - (size - 1) / 2) / (size / 2), x = (c - (size - 1) / 2) / (size / 2);
    return [Math.hypot(x, y), Math.atan2(y, x), x, y];
  };
  // Synthetic patterns that resemble each defect type. They are generated here, not taken from the dataset.
  const PATTERNS = {
    Clean: () => 0.01,
    Center: (rad) => (rad < 0.3 ? 0.85 : 0.02),
    Donut: (rad) => (rad > 0.35 && rad < 0.62 ? 0.7 : 0.02),
    "Edge-Ring": (rad) => (rad > 0.86 ? 0.8 : 0.02),
    "Edge-Loc": (rad, th, x, y, k) => (rad > 0.68 && Math.cos(th - k.angle) > 0.82 ? 0.75 : 0.02),
    Loc: (rad, th, x, y, k) => (Math.hypot(x - k.x, y - k.y) < 0.22 ? 0.8 : 0.02),
    Scratch: (rad, th, x, y, k) => (Math.abs((x - k.x) * Math.sin(k.angle) - (y - k.y) * Math.cos(k.angle)) < 0.035
      && Math.abs((x - k.x) * Math.cos(k.angle) + (y - k.y) * Math.sin(k.angle)) < 0.4 ? 0.95 : 0.015),
    Random: () => 0.3,
    "Near-full": () => 0.9,
  };
  const make = (name) => {
    const a = Math.random() * 2 * Math.PI, d = 0.25 + Math.random() * 0.25;
    const k = { angle: a, x: d * Math.cos(a + 1), y: d * Math.sin(a + 1) };
    grid = Array.from({ length: size }, (_, r) => Array.from({ length: size }, (_, c) =>
      inside(r, c) ? (Math.random() < PATTERNS[name](...polar(r, c), k) ? 2 : 1) : 0));
    draw();
    run(`${name} pattern (generated)`);
  };
  const draw = () => {
    const H = grid.length, W = grid[0].length, cell = canvas.width / Math.max(H, W);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    grid.forEach((row, r) => row.forEach((v, c) => {
      if (!v) return;
      ctx.fillStyle = v === 2 ? "#ff5a3a" : "#3a4d6e";
      ctx.fillRect(c * cell + 0.5, r * cell + 0.5, cell - 1, cell - 1);
    }));
  };
  let label = "Your drawing";
  const run = (name) => {
    label = name;
    $("editor-error").textContent = "";
    load({ map: grid.map((r) => r.join("")), name });
  };
  const paint = (e) => {
    const box = canvas.getBoundingClientRect(), H = grid.length, W = grid[0].length, n = Math.max(H, W);
    const c = Math.floor(((e.clientX - box.left) / box.width) * n), r = Math.floor(((e.clientY - box.top) / box.height) * n);
    if (r < 0 || r >= H || c < 0 || c >= W || !grid[r][c]) return;
    grid[r][c] = brush;
    draw();
  };
  canvas.addEventListener("pointerdown", (e) => { painting = true; canvas.setPointerCapture(e.pointerId); paint(e); });
  canvas.addEventListener("pointermove", (e) => painting && paint(e));
  canvas.addEventListener("pointerup", () => { if (painting) { painting = false; run(label.includes("edited") ? label : `${label} (edited)`); } });
  $("patterns").innerHTML = Object.keys(PATTERNS).map((n) => `<button class="chip" data-p="${n}">${n}</button>`).join("");
  $("patterns").onclick = (e) => { const n = e.target.closest("[data-p]")?.dataset.p; if (n) make(n); };
  $("brush").onclick = (e) => {
    const b = e.target.closest("[data-b]");
    if (!b) return;
    brush = +b.dataset.b;
    $("brush").querySelectorAll("button").forEach((x) => x.classList.toggle("active", x === b));
  };
  $("size").onchange = (e) => { size = +e.target.value; make("Clean"); };
  $("upload").onchange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    try {
      const text = await file.text();
      let data = text;
      if (/^\s*[\[{]/.test(text)) { data = JSON.parse(text); if (!Array.isArray(data)) data = data.map ?? data.waferMap; }
      grid = parseWaferMap(data);
      draw();
      run(file.name);
    } catch (err) {
      $("editor-error").textContent = `Could not read ${file.name}: ${err.message}`;
    }
    e.target.value = "";
  };
  $("copy-map").onclick = async () => {
    try { await navigator.clipboard.writeText(grid.map((r) => r.join(",")).join("\n")); $("copy-map").textContent = "Copied"; }
    catch { $("copy-map").textContent = "Copy blocked by the browser"; }
    setTimeout(() => ($("copy-map").textContent = "Copy map as CSV"), 1800);
  };
  $("api-url").textContent = `${location.origin}/api/predict`;
  grid = Array.from({ length: size }, (_, r) => Array.from({ length: size }, (_, c) => (inside(r, c) ? 1 : 0)));
  draw();
  document.querySelectorAll(".lib-tab").forEach((t) => (t.onclick = () => {
    const mine = t.dataset.tab === "mine";
    document.querySelectorAll(".lib-tab").forEach((x) => { x.classList.toggle("active", x === t); x.setAttribute("aria-selected", x === t); });
    $("tab-test").hidden = mine;
    $("tab-mine").hidden = !mine;
    if (mine && !state.wafer?.name) make("Scratch");
  }));
}
