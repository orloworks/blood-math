import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { pathToFileURL } from "node:url";
import assert from "node:assert/strict";

const [dir, ops] = process.argv.slice(2);
const { createMath } = await import(pathToFileURL(dir + "/index.mjs"));
const module = new WebAssembly.Module(readFileSync(dir + "/bmath.wasm"));
assert.deepEqual(WebAssembly.Module.imports(module), []);
const math = createMath(module);
const bytes = readFileSync(0);
const data = new Float64Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 8);
const x = data.subarray(0, data.length / 2);
const factors = data.subarray(x.length);
const hashes = JSON.parse(ops).map((op) => {
  const a = op.includes("prod") ? factors : x;
  let y = op.startsWith("nancum") ? math[op](a) : math.reduce(op, a);
  if (op.startsWith("nanarg")) {
    assert.equal(y.length, 1);
    assert.ok(Number.isSafeInteger(y[0]) && y[0] >= 0 && y[0] < a.length);
    // The ABI carries numeric indices in f64. Python returns intp.
    y = BigInt64Array.of(BigInt(y[0]));
  }
  return createHash("sha256").update(y).digest("hex");
});
math.dispose();
console.log(JSON.stringify(hashes));
