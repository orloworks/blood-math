// Read one binary64 input vector. Hash complete output buffers before reuse.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import { createMath } from "../js/index.mjs";

const module = new WebAssembly.Module(readFileSync(process.argv[2]));
assert.deepEqual(WebAssembly.Module.imports(module), []);
const bytes = readFileSync(0);
const data = new Float64Array(
  bytes.buffer,
  bytes.byteOffset,
  bytes.byteLength / 8,
);
const hash = (values) => createHash("sha256").update(values).digest("hex");

function replay(n) {
  const math = createMath(module);
  const x = data.subarray(0, n);
  const y = data.subarray(n, 2 * n);
  const product = data.subarray(2 * n, 3 * n);
  const coeffs = data.subarray(3 * n);
  const results = {
    add: hash(math.binary("add", x, y)),
    exp: hash(math.unary("exp", x)),
    cumsum: hash(math.scan(x, n, 0)),
    cumprod: hash(math.scan(product, n, 1)),
    polyval: hash(math.polyval(coeffs, x)),
  };
  for (const op of ["sum", "var", "std", "ptp", "count_nonzero"]) {
    results[op] = hash(math.reduce(op, x));
  }
  math.dispose();
  return results;
}

function profiles() {
  const hashes = {};
  for (const expProfile of ["auto", "apple-arm64", "glibc-x86_64"]) {
    const math = createMath(module, { expProfile });
    const result = math.unary("exp", data);
    assert.equal(result.length, data.length);
    hashes[expProfile] = hash(result);
    math.dispose();
  }
  return hashes;
}

console.log(JSON.stringify(process.argv[3] ? replay(Number(process.argv[3])) : profiles()));
