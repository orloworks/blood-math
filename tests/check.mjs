import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createDense } from "../js/index.mjs";

const program = new WebAssembly.Module(readFileSync(process.argv[2]));
assert.deepEqual(WebAssembly.Module.imports(program), []);
const api = createDense(program);
const layout = (length) => ({ length, capacity: length });
function run(res) {
  assert.equal(res.status, 1);
  return Array.from(res.values);
}
for (const [res, code] of [
  [api.solveSpd([1, 2, 2, 1], [1, 1], layout(2)), -3],
  [api.solveSpd([1, 2, 1, 1], [1, 1], layout(2)), -3],
  [api.train([1, 2], [3], 1, 1, layout(4)), -1],
  [api.train([1], [3], 1, 0, layout(4)), -3],
  [api.train([1], [NaN], 1, 1, layout(4)), -2],
  [api.predict([1], [0, 0, 1, 1], layout(1)), -3],
  [api.scaleFit([1, NaN], 1, layout(2)), -2],
]) {
  assert.equal(res.status, code);
  assert.equal(res.values.length, 0);
}
const data = JSON.parse(readFileSync(0, "utf8"));
const result = data.map(({ x, y, p, penalty, unseen, native, a, b }) => {
  const samples = api.prepare(x);
  try {
    const model = run(api.train(samples, y, p, penalty, layout(3 * p + 1)));
    return {
      model,
      predictions: run(api.predict(unseen, model, layout(unseen.length / p))),
      fromNative: run(api.predict(unseen, native, layout(unseen.length / p))),
      gram: run(api.gram(samples, p, layout(p * p))),
      scaler: run(api.scaleFit(samples, p, layout(2 * p))),
      solve: run(api.solveSpd(a, b, layout(p))),
    };
  } finally {
    samples.dispose();
  }
});
api.dispose();
console.log(JSON.stringify(result));
