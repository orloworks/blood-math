// Run from the project root. No Python or sklearn runtime.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createDense } from "../js/index.mjs";

const wasm = new WebAssembly.Module(
  readFileSync(process.argv[2] || "build/bmath.wasm"),
);
assert.deepEqual(WebAssembly.Module.imports(wasm), []);
const api = createDense(wasm);
const state = api.train([1, 2, 3, 2, 5, 2], [2, 6, 10], 2, 1.0, {
  length: 7,
  capacity: 7,
});
assert.equal(state.status, 1);
const result = api.predict([0, 2, 6, 2], state.values, {
  length: 2,
  capacity: 2,
});
assert.equal(result.status, 1);
assert.ok(
  Math.abs(result.values[0] - 1.5) < 1e-12 &&
    Math.abs(result.values[1] - 10.5) < 1e-12,
);
console.log("Wasm predictions", ...result.values);
api.dispose();
