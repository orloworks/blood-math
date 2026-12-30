import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { pathToFileURL } from "node:url";
import assert from "node:assert/strict";

const [dir, size, encoded] = process.argv.slice(2);
const { createMath } = await import(pathToFileURL(dir + "/index.mjs"));
const module = new WebAssembly.Module(readFileSync(dir + "/bmath.wasm"));
assert.deepEqual(WebAssembly.Module.imports(module), []);
const api = createMath(module);
const bytes = readFileSync(0);
const vector = (i) => new Float64Array(bytes.buffer, bytes.byteOffset + 8 * i, Number(size));
const hashes = JSON.parse(encoded).map(([op, offset, q, weights]) => {
  const x = vector(offset);
  const y = weights !== null
    ? api[op](x, q, x.length, 2, "inverted_cdf", vector(weights))
    : q === null ? api[op](x) : api[op](x, q);
  return createHash("sha256").update(y).digest("hex");
});
api.dispose();
console.log(JSON.stringify(hashes));
