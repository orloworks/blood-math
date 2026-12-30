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
const { symbols, cases, model, unseen, reductions, expHashes, expChecks, orderChecks, nanChecks } =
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
  () => math.quantile([1, 2], 1.1),
  () => math.quantile([1, 2], [0.2, NaN]),
  () => math.percentile([1, 2], 101),
  () => math.quantile([1, 2], 0.5, 2, 2, "linear", [1, 2]),
  () => math.quantile([1, 2], 0.5, 2, 2, "inverted_cdf", [0, 0]),
  () => math.median([1, 2], 2, 3),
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
function unpack(encoded) {
  const buf = Buffer.from(encoded, "base64");
  return new Float64Array(buf.buffer, buf.byteOffset, buf.length / 8);
}
let nanCount = 0;
for (const [input, cols, requests] of nanChecks) {
  const x = math.raw.prepare(unpack(input));
  for (const [name, axis, options, expected] of requests) {
    const run = () => {
      if (name === "nancumsum" || name === "nancumprod")
        return math[name](x, axis === 2 ? x.length : cols);
      if ("initial" in options || "mean" in options || "where" in options)
        return math.nanReduce(name, x, cols, axis, options);
      return math.reduce(name, x, cols, axis, options.ddof ?? 0);
    };
    if (expected === null) assert.throws(run, RangeError);
    else {
      const actual = run(), ref = unpack(expected);
      assert.equal(actual.length, ref.length);
      for (let i = 0; i < ref.length; i++)
        assert.equal(actual[i], ref[i], [name, axis, cols, i].join(", "));
    }
    nanCount++;
  }
  x.dispose();
}
for (const name of ["nanmin", "nanmax", "nanargmin", "nanargmax"]) {
  const x = new Float64Array(65).fill(NaN);
  x[32] = 4;
  x[33] = Infinity;
  assert.throws(() => math.reduce(name, x), RangeError);
}
for (const [name, sign] of [["nanmin", -1], ["nanmax", 1]]) {
  const x = new Float64Array(4097);
  new BigUint64Array(x.buffer).fill(0x7ff0000000000001n);
  x[0] = -1;
  x[1] = 1;
  x[512] = 2 * sign;
  assert.equal(math.reduce(name, x)[0], 2 * sign);
  x[512] = -sign * Infinity;
  assert.throws(() => math.reduce(name, x), RangeError);
  x.fill(0);
  x[4096] = -0;
  assert.equal(math.reduce(name, x)[0], 0 * sign);
}
assert.throws(() => math.nanReduce("nanmin", [1,2], 2, 2, { where: [1,0] }), RangeError);
assert.throws(() => math.nanReduce("nanvar", [1,2], 2, 2, { where: [1,2] }), RangeError);
assert.throws(() => math.reduce("nanmean", [NaN], 1, 2, 0, "stable"), RangeError);
let orderCount = 0;
for (const [input, cols, requests] of orderChecks) {
  const handle = math.raw.prepare(unpack(input));
  for (const [name, q, axis, method, weights, expected] of requests) {
    const actual = q === null
      ? math[name](handle, cols, axis)
      : math[name](handle, q, cols, axis, method, weights ?? undefined);
    const ref = unpack(expected);
    assert.equal(actual.length, ref.length);
    for (let i = 0; i < ref.length; i++)
      assert.equal(actual[i], ref[i], [name, method, axis, cols, i].join(", "));
    orderCount++;
  }
  handle.dispose();
}
const own = math.fitRidge([1, 2, 3, 2, 5, 2], [2, 6, 10], 2);
const predictions = math.predict(unseen, model);
math.dispose();
assert.deepEqual(Array.from(retained), [1, 2, 3]);
console.log(
  JSON.stringify({
    results,
    exactCount,
    orderCount,
    nanCount,
    expCount,
    predictions: Array.from(predictions),
    model: own,
  }),
);
