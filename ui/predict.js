// Full pipeline for one wafer map: features, compression to qubit angles, then both circuits.
// Shared by the web page (ui/app.js) and the web API (api/predict.js).
import model from "./model.js";
import { extractFeatures } from "./features.js";
import { simulate } from "./quantum.js";

export const MAX_SIDE = 300;

// Accepts rows as arrays of numbers or strings of digits, or CSV / plain text with one row per line.
export function parseWaferMap(input) {
  let rows = input;
  if (typeof input === "string") {
    rows = input.trim().split(/\r?\n/).filter((l) => l.trim()).map((l) => {
      const parts = l.trim().split(/[\s,;]+/);
      return parts.length === 1 ? [...parts[0]] : parts;
    });
  }
  if (!Array.isArray(rows) || !rows.length) throw new Error("The wafer map must be a non-empty list of rows.");
  const grid = rows.map((r) => (typeof r === "string" ? [...r] : r).map(Number));
  const W = grid[0].length;
  if (!W) throw new Error("The first row of the wafer map is empty.");
  if (grid.length > MAX_SIDE || W > MAX_SIDE) throw new Error(`The wafer map can be at most ${MAX_SIDE} by ${MAX_SIDE}.`);
  grid.forEach((r, i) => {
    if (r.length !== W) throw new Error(`Row ${i + 1} has ${r.length} values, but row 1 has ${W}.`);
    if (r.some((v) => v !== 0 && v !== 1 && v !== 2)) throw new Error(`Row ${i + 1} contains a value other than 0, 1 or 2.`);
  });
  if (!grid.some((r) => r.some((v) => v > 0))) throw new Error("The wafer map has no dies: use 1 for a passing die and 2 for a failing die.");
  return grid;
}

export function toAngles(task, features) {
  const { mean, scale, pca_mean, components, variance } = model.reducers[task];
  const z = features.map((v, i) => (v - mean[i]) / scale[i] - pca_mean[i]);
  return components.map((row, k) => {
    const p = row.reduce((s, w, i) => s + w * z[i], 0) / Math.sqrt(variance[k]);
    return (Math.PI / 2) * Math.tanh(p / 2);
  });
}

export function inspect(grid) {
  const features = extractFeatures(grid);
  const run = (task) => {
    const angles = toAngles(task, features);
    return { angles, ...simulate(model.circuits[task], angles) };
  };
  const detection = run("detection"), determination = run("determination");
  const defectProbability = detection.probs[1];
  const isDefect = defectProbability >= model.detection_threshold;
  const classes = model.circuits.determination.classes;
  const top = determination.probs.indexOf(Math.max(...determination.probs));
  return {
    features, detection, determination, isDefect,
    summary: {
      verdict: isDefect ? "defect" : "normal",
      defect_probability: defectProbability,
      alarm_threshold: model.detection_threshold,
      defect_type: isDefect ? classes[top] : null,
      defect_type_probabilities: Object.fromEntries(classes.map((c, i) => [c, determination.probs[i]])),
      note: isDefect ? undefined : "Defect type probabilities are for reference only: the wafer passed detection.",
      wafer_size: [grid.length, grid[0].length],
    },
  };
}
