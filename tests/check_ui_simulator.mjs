// Compares the browser simulator with PennyLane's predictions stored in ui/data/demo.json.
import { readFileSync } from "node:fs";
import { simulate } from "../ui/quantum.js";

const demo = JSON.parse(readFileSync(new URL("../ui/data/demo.json", import.meta.url)));
let worst = 0;
for (const w of demo.wafers)
  for (const task of ["detection", "determination"]) {
    const { probs } = simulate(demo.circuits[task], w[task].angles);
    probs.forEach((p, i) => (worst = Math.max(worst, Math.abs(p - w[task].python_probs[i]))));
  }
console.log(`${demo.wafers.length} wafers, largest probability difference ${worst.toExponential(2)}`);
process.exit(worst < 1e-4 ? 0 : 1);
