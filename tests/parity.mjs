import { createHash } from "node:crypto";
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
const { symbols, cases, model, unseen, reductions, expHashes, expChecks } =
  JSON.parse(readFileSync(0, "utf8"));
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
  () => math.polyval([1], [NaN]),
  () => math.polyval([1e308, 0], new Float64Array(16).fill(2)),
  () => math.scan([1e308, 1e308, 1, 2], 2),
  () => math.scan([1e308, 2, 0], 3, 1),
  ...["count_nonzero", "ptp", "var"].map(
    (op) => () => math.reduce(op, new Float64Array(257).fill(NaN, 4, 5)),
  ),
  () => math.gather([1, 2], [3], [-1], 1),
  () => math.sample(12, "normal", 3, 0, -1),
  () => math.csrMatvec([1], [0.5], [0, 1], [1]),
  () => math.csrCg([1, 3], [0, 1], [0, 1, 2], [1, 1], 1e-10, 1),
  () => math.linearFit([1, 2], [1], 2, 0, -1),
  () => math.binary("add", [1, Infinity], [2, 3]),
  () => math.reduce("var", [1, Infinity]),
  () => math.reduce("var", [1, 2], 2, 2, 0, "unknown"),
  () => math.reduce("max", [1, 2], 2, 2, 0, "stable"),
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
assert.throws(() => createMath(module, { expProfile: "unknown" }), RangeError);
const hash = (x) => createHash("sha256").update(x).digest("hex");
let expCount = 0;
for (const [index, [input, expected]] of expChecks.entries()) {
  const bytes = Buffer.from(input, "base64");
  const x = new Float64Array(
    bytes.buffer,
    bytes.byteOffset,
    bytes.byteLength / 8,
  );
  assert.equal(hash(math.unary("exp", x)), expected);
  expCount += x.length;
  if (index === 0) {
    for (const [expProfile, reference] of Object.entries(expHashes)) {
      const instance = createMath(module, { expProfile });
      assert.equal(hash(instance.unary("exp", x)), reference);
      assert.throws(() => instance.unary("exp", [710]), RangeError);
      instance.dispose();
    }
  }
}
let exactCount = 0;
for (const [input, cols, requests] of reductions) {
  const bytes = Buffer.from(input, "base64");
  const x = new Float64Array(
    bytes.buffer,
    bytes.byteOffset,
    bytes.byteLength / 8,
  );
  for (const [op, axis, ddof, expected] of requests) {
    const values = math.reduce(op, x, cols, axis, ddof);
    const result = Buffer.from(
      values.buffer,
      values.byteOffset,
      values.byteLength,
    );
    assert.equal(
      result.toString("base64"),
      expected,
      [op, x.length, cols, axis, ddof].join(", "),
    );
    exactCount++;
  }
}
const own = math.fitRidge([1, 2, 3, 2, 5, 2], [2, 6, 10], 2);
const predictions = math.predict(unseen, model);
math.dispose();
assert.deepEqual(Array.from(retained), [1, 2, 3]);
console.log(
  JSON.stringify({
    results,
    exactCount,
    expCount,
    predictions: Array.from(predictions),
    model: own,
  }),
);
