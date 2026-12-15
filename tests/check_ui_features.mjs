// Compares ui/features.js with src/wafer/features.py on wafers exported by the Python side.
// Usage: node tests/check_ui_features.mjs <file written by scripts/export_ui.py --feature-check>
import { readFileSync } from "node:fs";
import { extractFeatures } from "../ui/features.js";

const cases = JSON.parse(readFileSync(process.argv[2]));
let worst = 0, where = "";
for (const [k, c] of cases.entries()) {
  const f = extractFeatures(c.map);
  f.forEach((v, i) => { const d = Math.abs(v - c.f[i]); if (d > worst) { worst = d; where = `case ${k}, feature ${i}`; } });
}
console.log(`${cases.length} wafers, largest feature difference ${worst.toExponential(2)} (${where})`);
// Line projections sit on bin edges for a few dies, where cos and sin round differently in
// JavaScript and NumPy; such differences stay below 1e-3.
process.exit(worst < 1e-3 ? 0 : 1);
