// State-vector simulator for the trained circuit, matching PennyLane's conventions:
// wire 0 is the most significant bit; Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi).

export function simulate(circuit, angles) {
  const n = circuit.qubits;
  const dim = 1 << n;
  const re = new Float64Array(dim);
  const im = new Float64Array(dim);
  re[0] = 1;
  const snapshots = [{ stage: "start", bloch: blochVectors(re, im, n) }];

  const apply = (wire, m) => {
    // m = [a, b, c, d] complex 2x2 as [[re, im], ...]
    const bit = 1 << (n - 1 - wire);
    for (let k = 0; k < dim; k++) {
      if (k & bit) continue;
      const j = k | bit;
      const [ar, ai] = [re[k], im[k]];
      const [br, bi] = [re[j], im[j]];
      re[k] = m[0][0] * ar - m[0][1] * ai + m[1][0] * br - m[1][1] * bi;
      im[k] = m[0][0] * ai + m[0][1] * ar + m[1][0] * bi + m[1][1] * br;
      re[j] = m[2][0] * ar - m[2][1] * ai + m[3][0] * br - m[3][1] * bi;
      im[j] = m[2][0] * ai + m[2][1] * ar + m[3][0] * bi + m[3][1] * br;
    }
  };
  const cnot = (control, target) => {
    const cb = 1 << (n - 1 - control);
    const tb = 1 << (n - 1 - target);
    for (let k = 0; k < dim; k++) {
      if (k & cb && !(k & tb)) {
        const j = k | tb;
        [re[k], re[j]] = [re[j], re[k]];
        [im[k], im[j]] = [im[j], im[k]];
      }
    }
  };

  for (let l = 0; l < circuit.layers; l++) {
    for (let w = 0; w < n; w++) apply(w, ry(angles[w] * circuit.scale[l][w]));
    snapshots.push({ stage: `encode ${l + 1}`, bloch: blochVectors(re, im, n) });
    for (let w = 0; w < n; w++) {
      const [phi, theta, omega] = circuit.weights[l][w];
      apply(w, rot(phi, theta, omega));
    }
    for (let w = 0; w < n; w++) cnot(w, (w + 1) % n);
    snapshots.push({ stage: `entangle ${l + 1}`, bloch: blochVectors(re, im, n) });
  }

  const z = snapshots.at(-1).bloch.map((v) => v[2]);
  const logits = circuit.readout_w.map((row, c) => row.reduce((s, w, i) => s + w * z[i], circuit.readout_b[c]));
  const top = Math.max(...logits);
  const e = logits.map((v) => Math.exp(v - top));
  const sum = e.reduce((a, b) => a + b, 0);
  const amplitudes = Array.from(re, (r, k) => r * r + im[k] * im[k]);
  return { probs: e.map((v) => v / sum), expectations: z, snapshots, amplitudes };
}

function ry(t) {
  const c = Math.cos(t / 2), s = Math.sin(t / 2);
  return [[c, 0], [-s, 0], [s, 0], [c, 0]];
}

function rot(phi, theta, omega) {
  const c = Math.cos(theta / 2), s = Math.sin(theta / 2);
  const p = (phi + omega) / 2, m = (phi - omega) / 2;
  return [
    [Math.cos(p) * c, -Math.sin(p) * c],
    [-Math.cos(m) * s, -Math.sin(m) * s],
    [Math.cos(m) * s, -Math.sin(m) * s],
    [Math.cos(p) * c, Math.sin(p) * c],
  ];
}

// Expectation values of X, Y and Z on each qubit: the arrow drawn in its Bloch sphere.
function blochVectors(re, im, n) {
  const out = [];
  for (let w = 0; w < n; w++) {
    const bit = 1 << (n - 1 - w);
    let x = 0, y = 0, z = 0;
    for (let k = 0; k < re.length; k++) {
      const p = re[k] * re[k] + im[k] * im[k];
      if (k & bit) { z -= p; continue; }
      z += p;
      const j = k | bit;
      x += 2 * (re[k] * re[j] + im[k] * im[j]);
      y += 2 * (re[k] * im[j] - im[k] * re[j]);
    }
    out.push([x, y, z]);
  }
  return out;
}
