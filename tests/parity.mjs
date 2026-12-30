import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
const installed = process.argv[2] === "--installed";
const { createMath } = await import(
  installed ? "@orloworks/blood-math" : "../js/index.mjs"
);
const file = installed
  ? new URL(import.meta.resolve("@orloworks/blood-math/wasm"))
  : process.argv[2];
const module = new WebAssembly.Module(readFileSync(file));
assert.deepEqual(WebAssembly.Module.imports(module), []);
const { symbols, cases, model, unseen } = JSON.parse(readFileSync(0, "utf8"));
const names = WebAssembly.Module.exports(module)
  .map((e) => e.name)
  .filter((s) => s.startsWith("bm_"));
assert.deepEqual(names.sort(), symbols.sort());
const math = createMath(module);
const retained = math.unary("sqrt", [1, 4, 9]);
const prepared = math.raw.prepare([1, 2, 3, 4]);
assert.equal(math.dot(prepared, prepared), 30);
prepared.dispose();
assert.throws(() => math.dot(prepared, prepared));
for (const invalid of [
  () => math.binary("divide", [1], [0]),
  () => math.unary("log", [-1]),
  () => math.reduce("std", [1, 2], 2, 2, 2),
  () => math.binary("add", [1, 2], [1, 2, 3]),
  () => math.matmul([1, 2], [1, 2], 3),
  () => math.eigh([1, 2, 3, 4]),
  () => math.solve([1, 1, 1, 1], [1, 2]),
  () => math.cholesky([1, 2, 2, 1]),
  () => math.fitRidge([1, 2], [1, 2], 1, 0),
  () => math.unary("abs", [NaN]),
  () => math.predict([1], { ...model, format: "unknown" }),
])
  assert.throws(invalid, RangeError);
function pack(r) {
  if (typeof r === "number") return [r];
  if (r instanceof Float64Array) return Array.from(r);
  return Object.values(r).flatMap(pack);
}
const results = cases.map(([name, ...args]) => {
  if (name === "trainReference") {
    const n = 3 * args[2] + 1;
    const control = math.raw.trainReference(...args, {
      length: n,
      capacity: n,
    });
    assert.equal(control.status, 1);
    return pack(control.values);
  }
  if (name === "fitRidge") return math.fitRidge(...args).values;
  return pack(math[name](...args));
});
const own = math.fitRidge([1, 2, 3, 2, 5, 2], [2, 6, 10], 2);
const predictions = math.predict(unseen, model);
math.dispose();
assert.deepEqual(Array.from(retained), [1, 2, 3]);
console.log(
  JSON.stringify({ results, predictions: Array.from(predictions), model: own }),
);
