// One persistent Node process. Python rotates native, reference and Wasm
// batches together. File reads, IPC and verification are outside the timer.
import { createInterface } from "node:readline";
import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { performance } from "node:perf_hooks";

const apis = {};
for (const [name, dir] of [
  ["wasm", "."],
  ["old_wasm", "build/baseline"],
]) {
  const { createDense } = await import(
    pathToFileURL(resolve(dir, "js/index.mjs"))
  );
  const module = new WebAssembly.Module(
    readFileSync(join(dir, "build/bmath.wasm")),
  );
  if (WebAssembly.Module.imports(module).length)
    throw Error("Unexpected imports");
  apis[name] = createDense(module);
}
const layout = (length) => ({ length, capacity: length });
function checked(result) {
  if (result.status !== 1) throw Error("Wasm status " + result.status);
  return result.values;
}
function runner(api, method, args, n) {
  if (method === "pipeline") {
    const [x, y, z, p] = args;
    return () => {
      const model = checked(api.train(x, y, p, 1, layout(3 * p + 1)));
      return checked(api.predict(z, model, layout(n)));
    };
  }
  const f = api[method.replace(/_([a-z])/g, (_, c) => c.toUpperCase())];
  return () => checked(f(...args, layout(n)));
}
function floats(path) {
  const b = readFileSync(path);
  return new Float64Array(b.buffer, b.byteOffset, b.byteLength / 8);
}
let cases,
  expected,
  tol,
  prepared = [];
for await (const line of createInterface({ input: process.stdin })) {
  const msg = JSON.parse(line);
  if (msg.method) {
    for (const p of prepared) p.dispose();
    prepared = [];
    cases = {};
    expected = floats(msg.expected);
    tol = msg.tolerance;
    const args = msg.args.map((x) => (typeof x === "string" ? floats(x) : x));
    for (const [name, api] of Object.entries(apis)) {
      if (name === "old_wasm" && !msg.baseline) continue;
      cases[name] = runner(api, msg.method, args, expected.length);
      if (name === "wasm" && msg.prepared) {
        const stored = args.map((x) => {
          if (typeof x === "number") return x;
          const p = api.prepare(x);
          prepared.push(p);
          return p;
        });
        cases.prepared = runner(api, msg.method, stored, expected.length);
      }
    }
    console.log(JSON.stringify({ version: process.version }));
    continue;
  }
  const fn = cases[msg.side];
  let values,
    total = 0;
  const start = performance.now();
  for (let i = 0; i < msg.reps; i++) {
    values = fn();
    total += values[i % values.length];
  }
  const us = ((performance.now() - start) * 1000) / msg.reps;
  if (!Number.isFinite(total) || values.length !== expected.length)
    throw Error("Nonfinite result or invalid length");
  let error = 0;
  for (let i = 0; i < values.length; i++) {
    const e = Math.abs(values[i] - expected[i]);
    if (!(e <= tol[0] + tol[1] * Math.abs(expected[i])))
      throw Error(`${msg.side}[${i}] ${values[i]} vs ${expected[i]}`);
    error = Math.max(e, error);
  }
  console.log(JSON.stringify({ us, error, total }));
}
for (const p of prepared) p.dispose();
for (const api of Object.values(apis)) api.dispose();
