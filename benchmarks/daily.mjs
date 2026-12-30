import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { join } from "node:path";
const load = (file) => import(pathToFileURL(join(process.argv[2], file)));
const { default: port } = await load("dist/node.mjs");
const ref = await load(".work/ts/dist/index.mjs");
const methods = [
  ref.volatility,
  ref.downsideDeviation,
  ref.maxDrawdown,
  ref.sharpe,
  ref.sortino,
];
const cases = JSON.parse(readFileSync(0, "utf8"));
const results = cases.map((values) => {
  const out = port.batchMetrics(Float64Array.from(values));
  return { wasm: Array.from(out), typescript: methods.map((f) => f(values)) };
});

const timings = {};
for (const n of [1, 2, 4, 8, 16, 32, 64, 128, 252, 504, 756]) {
  const inputs = Float64Array.from(cases.slice(0, n).flat());
  const expected = results.slice(0, n).flatMap((x) => x.typescript);
  function trial(reps) {
    let out;
    const t = performance.now();
    for (let i = 0; i < reps; i++) out = port.batchMetrics(inputs, 252);
    const us = ((performance.now() - t) * 1000) / reps;
    if (out.length !== expected.length) throw Error("length");
    for (let i = 0; i < out.length; i++) {
      if (
        !(
          Math.abs(expected[i] - out[i]) <=
          1e-12 + 1e-9 * Math.abs(expected[i])
        )
      )
        throw Error("value");
    }
    return us;
  }
  const reps = Math.max(1, Math.min(4096, Math.round(2000 / trial(5))));
  const samples = Array.from({ length: 18 }, () => trial(reps)).slice(3);
  timings[n] = { samples, reps };
}
console.log(JSON.stringify({ results, timings, version: process.version }));
