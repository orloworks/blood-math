import {
  createMath,
  createDense,
  type BloodMath,
  type RidgeModel,
} from "@orloworks/blood-math";

declare const module: WebAssembly.Module;
const math: BloodMath = createMath(module);
createMath(module, { expProfile: "glibc-x86_64" }).dispose();
const a = new Float64Array([1, 2, 3, 4]);
const b = [1, 2];
const x = math.raw.prepare(a);
const model: RidgeModel = math.fitRidge(x, b, 2);
const arrays: Float64Array[] = [
  math.quantile(x, [0.1, 0.9]),
  math.quantile(x, 0.5, 2, 1, "inverted_cdf", b),
  math.percentile(x, 95),
  math.median(x, 2, 0),
  math.nanquantile(x, 0.5),
  math.nanpercentile(x, [25, 75]),
  math.nanmedian(x),
  math.reduce("nansum", x),
  math.reduce("nanmean", x),
  math.reduce("nanvar", x),
  math.reduce("nanstd", x),
  math.reduce("nanmin", x),
  math.reduce("nanmax", x),
  math.reduce("nanargmin", x),
  math.reduce("nanargmax", x),
  math.reduce("nanprod", x),
  math.nanReduce("nanstd", x, 2, 1, { ddof: 1, mean: b }),
  math.nanReduce("nanmax", x, 2, 1, { where: a, initial: 1 }),
  math.nancumsum(x, 2),
  math.nancumprod(x),
  math.unary("sigmoid", x),
  math.binary("divide", x, b, 2),
  math.clip(x, -1, 1),
  math.polyval(b, x),
  math.reduce("count_nonzero", x),
  math.reduce("std", x, 2, 1),
  math.reduce("var", x, 2, 1, 1, "stable"),
  math.softmax(x, 2),
  math.unary("absolute", x),
  math.binary("atan2", x, x),
  math.reduce("amax", x),
  math.cumulativeSum(x, 2, true),
  math.cumulativeProd(x),
  math.transpose(x, 2),
  math.matmul(x, x, 2),
  math.gram(x, 2),
  math.covariance(x, 2),
  math.distances(x, a, 2),
  math.cholesky(a),
  math.solve(x, b),
  math.solveSpd(x, b),
  math.qr(x, 2).r,
  math.eigh(a).vectors,
  math.svd(x, 2).s,
  math.leastSquares(x, b, 2).solution,
  math.fitScaler(x, 2).mean,
  math.predict(x, model),
  createDense(module).trainReference(a, b, 2, 1, { length: 7, capacity: 7 })
    .values,
];
const value: number = math.dot(b, b);
x.dispose();
math.dispose();
console.log(arrays, value);
