import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createDense } from "../js/index.mjs";
import { performance } from "node:perf_hooks";

const api = createDense(new WebAssembly.Module(readFileSync(process.argv[2])));
const { x, y, z, p, reps } = JSON.parse(readFileSync(0, "utf8"));
const a = Float64Array.from(x),
  b = Float64Array.from(y),
  c = Float64Array.from(z);
const layout = (length) => ({ capacity: length, length });
function request(train = api.train) {
  const state = train(a, b, p, 1, layout(3 * p + 1));
  if (state.status !== 1) throw Error("Training failed");
  const result = api.predict(c, state.values, layout(c.length / p));
  if (result.status !== 1) throw Error("Prediction failed");
  return result.values;
}
const reference = request();
const times = { wasm: [], wasm_reference: [] };
const runs = [
  ["wasm", api.train],
  ["wasm_reference", api.trainReference],
];
for (let i = 0; i < 21; i++) {
  for (const [key, train] of runs.reverse()) {
    let result;
    const start = performance.now();
    for (let j = 0; j < reps; j++) result = request(train);
    const elapsed = ((performance.now() - start) * 1000) / reps;
    assert.deepEqual(result, reference);
    if (i >= 6) times[key].push(elapsed);
  }
}
api.dispose();
console.log(
  JSON.stringify({
    times,
    predictions: Array.from(reference),
    node: process.version,
  }),
);
