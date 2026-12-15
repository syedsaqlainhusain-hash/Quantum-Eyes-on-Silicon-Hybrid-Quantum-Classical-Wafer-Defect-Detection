// Vercel serverless function: POST a wafer map, get the quantum model's verdict as JSON.
// It runs the same JavaScript pipeline as the web page (ui/predict.js), so both always agree.
import { inspect, parseWaferMap } from "../ui/predict.js";

const USAGE = {
  about: "Hybrid quantum-classical wafer defect classifier (8 qubits) trained on WM-811K.",
  request: "POST JSON {\"map\": rows} where rows is a list of strings like \"0112110\" or a list of number lists. " +
    "Use 0 for no die, 1 for a passing die and 2 for a failing die. Plain text or CSV with one row per line also works.",
  example: { map: ["0011100", "0121110", "1111211", "0112110", "0011100"] },
  response: "verdict, defect_probability, alarm_threshold, defect_type and defect_type_probabilities.",
};

async function readRaw(req) {
  const chunks = [];
  for await (const c of req) chunks.push(typeof c === "string" ? Buffer.from(c) : c);
  return Buffer.concat(chunks).toString("utf8");
}

export default async function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");
  if (req.method === "OPTIONS") return res.status(204).end();
  if (req.method === "GET") return res.status(200).json(USAGE);
  if (req.method !== "POST") return res.status(405).json({ error: "Use POST with a wafer map, or GET for usage." });

  try {
    // Vercel parses JSON and plain text into req.body. Other types such as text/csv may arrive
    // as raw bytes or not at all, so fall back to reading the request stream.
    let body;
    try { body = req.body; } catch { body = undefined; }
    if (Buffer.isBuffer(body)) body = body.toString("utf8");
    if (body == null || (typeof body === "object" && !Array.isArray(body) && !Object.keys(body).length)) body = await readRaw(req);
    if (typeof body === "string" && /^\s*[[{]/.test(body)) body = JSON.parse(body);
    const raw = Array.isArray(body) || typeof body === "string" ? body : body?.map ?? body?.wafer_map ?? body?.waferMap;
    if (raw == null) throw new Error("Send JSON with a \"map\" field, or the map itself as text.");
    const grid = parseWaferMap(raw);
    const result = inspect(grid);
    return res.status(200).json({ ...result.summary, qubit_angles: { detection: result.detection.angles, determination: result.determination.angles } });
  } catch (err) {
    return res.status(400).json({ error: err.message, usage: USAGE.request });
  }
}
