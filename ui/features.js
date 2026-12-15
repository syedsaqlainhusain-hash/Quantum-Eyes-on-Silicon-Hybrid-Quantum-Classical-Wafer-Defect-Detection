// JavaScript port of src/wafer/features.py. Keep the two in step:
// tests/check_ui_features.mjs compares them on real wafers.
// A wafer map is an array of rows; each value is 0 (no die), 1 (pass) or 2 (fail).

const N_RINGS = 8, N_HARMONICS = 3, N_ANGLES = 12, N_BINS = 20;

export function extractFeatures(map) {
  const H = map.length, W = map[0].length;
  const rows = [], cols = [], fail = [];
  for (let r = 0; r < H; r++)
    for (let c = 0; c < W; c++) {
      const v = +map[r][c];
      if (v > 0) { rows.push(r); cols.push(c); fail.push(v === 2 ? 1 : 0); }
    }
  const n = rows.length;
  if (n === 0) return new Array(28).fill(0);

  const r0 = Math.min(...rows), r1 = Math.max(...rows), c0 = Math.min(...cols), c1 = Math.max(...cols);
  const cy = (r0 + r1) / 2, cx = (c0 + c1) / 2;
  const hy = Math.max((r1 - r0) / 2, 0.5), hx = Math.max((c1 - c0) / 2, 0.5);
  const x = cols.map((c) => (c - cx) / hx), y = rows.map((r) => (r - cy) / hy);
  const radius = x.map((v, i) => Math.sqrt(v * v + y[i] * y[i]));
  const theta = x.map((v, i) => Math.atan2(y[i], v));
  const totalFail = sum(fail);
  const out = [totalFail / n];

  // Radial profile over equal-area rings.
  const ringFail = new Array(N_RINGS).fill(0), ringCount = new Array(N_RINGS).fill(0);
  radius.forEach((rad, i) => {
    const k = Math.min(Math.trunc(Math.min(rad, 1) ** 2 * N_RINGS), N_RINGS - 1);
    ringFail[k] += fail[i];
    ringCount[k] += 1;
  });
  ringFail.forEach((f, k) => out.push(ringCount[k] ? f / ringCount[k] : 0));

  // Angular concentration inside and near the edge.
  for (const outerZone of [false, true]) {
    let total = 0;
    const idx = [];
    radius.forEach((rad, i) => { if ((rad > 0.75) === outerZone) { idx.push(i); total += fail[i]; } });
    for (let h = 1; h <= N_HARMONICS; h++) {
      let re = 0, im = 0;
      for (const i of idx) { re += fail[i] * Math.cos(h * theta[i]); im += fail[i] * Math.sin(h * theta[i]); }
      out.push(total ? Math.hypot(re, im) / total : 0);
    }
  }

  // Projections along several directions.
  const peaks = [], stds = [];
  for (let k = 0; k < N_ANGLES; k++) {
    const a = (k * Math.PI) / N_ANGLES, ca = Math.cos(a), sa = Math.sin(a);
    const cnt = new Array(N_BINS).fill(0), fl = new Array(N_BINS).fill(0);
    for (let i = 0; i < n; i++) {
      const t = x[i] * ca + y[i] * sa;
      const b = Math.min(Math.max(Math.trunc(((t + 1) / 2) * N_BINS), 0), N_BINS - 1);
      cnt[b] += 1;
      fl[b] += fail[i];
    }
    let rate = [];
    cnt.forEach((c, b) => { if (c >= 3) rate.push(fl[b] / c); });
    if (!rate.length) rate = [0];
    peaks.push(Math.max(...rate) - mean(rate));
    stds.push(std(rate));
  }
  out.push(Math.max(...peaks), mean(peaks), std(peaks), Math.max(...stds), mean(stds));

  // Largest group of failing dies, with diagonal neighbours counted as connected.
  const label = new Int32Array(H * W);
  let groups = 0, bestId = 0, bestSize = 0;
  for (let r = 0; r < H; r++)
    for (let c = 0; c < W; c++) {
      if (+map[r][c] !== 2 || label[r * W + c]) continue;
      groups += 1;
      let size = 0;
      const stack = [r * W + c];
      label[r * W + c] = groups;
      while (stack.length) {
        const p = stack.pop(), pr = Math.floor(p / W), pc = p % W;
        size += 1;
        for (let dr = -1; dr <= 1; dr++)
          for (let dc = -1; dc <= 1; dc++) {
            const qr = pr + dr, qc = pc + dc;
            if (qr < 0 || qr >= H || qc < 0 || qc >= W) continue;
            const q = qr * W + qc;
            if (!label[q] && +map[qr][qc] === 2) { label[q] = groups; stack.push(q); }
          }
      }
      if (size > bestSize) { bestSize = size; bestId = groups; }
    }
  if (groups === 0) return out.concat(new Array(8).fill(0));

  const sel = [];
  for (let i = 0; i < n; i++) if (label[rows[i] * W + cols[i]] === bestId) sel.push(i);
  const area = sel.length;
  const px = sel.map((i) => x[i]), py = sel.map((i) => y[i]);
  let major = 0, minor = 0;
  if (area > 1) {
    // Eigenvalues of the 2x2 sample covariance matrix.
    const mx = mean(px), my = mean(py);
    let sxx = 0, syy = 0, sxy = 0;
    for (let k = 0; k < area; k++) { const dx = px[k] - mx, dy = py[k] - my; sxx += dx * dx; syy += dy * dy; sxy += dx * dy; }
    sxx /= area - 1; syy /= area - 1; sxy /= area - 1;
    const tr = (sxx + syy) / 2, d = Math.sqrt(((sxx - syy) / 2) ** 2 + sxy ** 2);
    major = Math.sqrt(Math.max(tr + d, 0));
    minor = Math.sqrt(Math.max(tr - d, 0));
  }
  const sr = sel.map((i) => rows[i]), sc = sel.map((i) => cols[i]);
  const bbox = (Math.max(...sr) - Math.min(...sr) + 1) * (Math.max(...sc) - Math.min(...sc) + 1);
  out.push(Math.log1p(groups), area / n, area / totalFail, major, minor,
    major > 0 ? 1 - minor / major : 0, Math.hypot(mean(px), mean(py)), area / bbox);
  return out;
}

function sum(a) { let s = 0; for (const v of a) s += v; return s; }
function mean(a) { return sum(a) / a.length; }
function std(a) { const m = mean(a); return Math.sqrt(mean(a.map((v) => (v - m) ** 2))); }
