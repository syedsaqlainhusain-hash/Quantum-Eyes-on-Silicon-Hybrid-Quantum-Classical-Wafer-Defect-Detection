// End-to-end check of the browser pipeline against Python on the exported test wafers:
// JavaScript features, compression and circuit must give the probabilities PyTorch and PennyLane gave.
import { readFileSync } from "node:fs";
import { inspect } from "../ui/predict.js";

const demo = JSON.parse(readFileSync(new URL("../ui/data/demo.json", import.meta.url)));
let worst = 0, flips = 0;
for (const w of demo.wafers) {
  const r = inspect(w.map.map((row) => [...row].map(Number)));
  for (const task of ["detection", "determination"]) {
    r[task].probs.forEach((p, i) => (worst = Math.max(worst, Math.abs(p - w[task][i]))));
    const argmax = (a) => a.indexOf(Math.max(...a));
    if (argmax(r[task].probs) !== argmax(w[task])) flips++;
  }
}
console.log(`${demo.wafers.length} wafers: largest probability difference ${worst.toExponential(2)}, ${flips} changed answers`);
process.exit(worst < 1e-3 && flips === 0 ? 0 : 1);
