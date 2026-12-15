// Calls the Vercel function directly with fake request and response objects.
import { readFileSync } from "node:fs";
import handler from "../api/predict.js";

const call = async (method, body, raw) => {
  const res = { code: 0, out: null, headers: {}, setHeader(k, v) { this.headers[k] = v; },
    status(c) { this.code = c; return this; }, json(o) { this.out = o; return this; }, end() { return this; } };
  const req = { method, body, async *[Symbol.asyncIterator]() { if (raw) yield Buffer.from(raw); } };
  await handler(req, res);
  return res;
};
const demo = JSON.parse(readFileSync(new URL("../ui/data/demo.json", import.meta.url)));
const wafer = demo.wafers.find((w) => w.label === "Center");
const checks = [
  ["GET shows usage", (await call("GET")).code === 200],
  ["POST JSON strings", (await call("POST", { map: wafer.map })).out.verdict !== undefined],
  ["POST number rows", (await call("POST", { map: wafer.map.map((row) => [...row].map(Number)) })).code === 200],
  ["POST CSV text", (await call("POST", wafer.map.map((row) => [...row].join(",")).join("\n"))).code === 200],
  ["POST JSON as text", (await call("POST", JSON.stringify({ map: wafer.map }))).code === 200],
  ["POST CSV as raw bytes", (await call("POST", Buffer.from(wafer.map.map((row) => [...row].join(",")).join("\n")))).code === 200],
  ["POST CSV with no parsed body", (await call("POST", undefined, wafer.map.map((row) => [...row].join(",")).join("\n"))).code === 200],
  ["Bad value rejected", (await call("POST", { map: ["0130", "0110"] })).code === 400],
  ["Ragged rows rejected", (await call("POST", { map: ["011", "01"] })).code === 400],
  ["Empty wafer rejected", (await call("POST", { map: ["000", "000"] })).code === 400],
  ["Missing map rejected", (await call("POST", { nothing: 1 })).code === 400],
  ["PUT rejected", (await call("PUT")).code === 405],
];
const r = (await call("POST", { map: wafer.map })).out;
const pyDefect = wafer.detection[1];
checks.push(["Matches Python defect probability", Math.abs(r.defect_probability - pyDefect) < 1e-3]);
checks.forEach(([name, ok]) => console.log(`${ok ? "pass" : "FAIL"}  ${name}`));
console.log(JSON.stringify({ ...r, qubit_angles: "…" }, null, 1));
process.exit(checks.every(([, ok]) => ok) ? 0 : 1);
