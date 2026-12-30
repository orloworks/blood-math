import type { Dense } from "./_bridge/dense.mjs";
import type { Vector } from "./_bridge/index.mjs";
export { createDense, type Dense } from "./_bridge/dense.mjs";
export type { Input, Prepared, Vector } from "./_bridge/index.mjs";
export type Unary =
  | "absolute"
  | "acos"
  | "acosh"
  | "asin"
  | "asinh"
  | "atan"
  | "atanh"
  | "deg2rad"
  | "rad2deg"
  | "abs"
  | "sqrt"
  | "exp"
  | "log"
  | "log1p"
  | "expm1"
  | "sin"
  | "cos"
  | "tanh"
  | "square"
  | "negative"
  | "sigmoid"
  | "tan"
  | "arcsin"
  | "arccos"
  | "arctan"
  | "sinh"
  | "cosh"
  | "exp2"
  | "log2"
  | "log10"
  | "cbrt"
  | "floor"
  | "ceil"
  | "trunc"
  | "rint"
  | "reciprocal"
  | "sign"
  | "positive"
  | "degrees"
  | "radians"
  | "logical_not"
  | "arcsinh"
  | "arccosh"
  | "arctanh";
export type Binary =
  | "pow"
  | "true_divide"
  | "atan2"
  | "add"
  | "subtract"
  | "multiply"
  | "divide"
  | "minimum"
  | "maximum"
  | "power"
  | "hypot"
  | "arctan2"
  | "copysign"
  | "logaddexp"
  | "logaddexp2"
  | "equal"
  | "not_equal"
  | "less"
  | "less_equal"
  | "greater"
  | "greater_equal"
  | "logical_and"
  | "logical_or"
  | "logical_xor";
export type NanReduction =
  | "nansum"
  | "nanmean"
  | "nanvar"
  | "nanstd"
  | "nanmin"
  | "nanmax"
  | "nanargmin"
  | "nanargmax"
  | "nanprod";
export interface NanOptions {
  ddof?: number;
  where?: Vector;
  mean?: Vector;
  initial?: number;
}
export type Reduction =
  | NanReduction
  | "amin"
  | "amax"
  | "sum"
  | "mean"
  | "var"
  | "std"
  | "min"
  | "max"
  | "argmin"
  | "argmax"
  | "norm"
  | "logsumexp"
  | "prod"
  | "any"
  | "all"
  | "ptp"
  | "count_nonzero";
export type QuantileMethod =
  | "linear" | "lower" | "higher" | "nearest" | "midpoint" | "inverted_cdf"
  | "averaged_inverted_cdf" | "closest_observation" | "interpolated_inverted_cdf"
  | "hazen" | "weibull" | "median_unbiased" | "normal_unbiased";
export type Quantile = (
  x: Vector, q: number | Vector, cols?: number, axis?: 0 | 1 | 2,
  method?: QuantileMethod, weights?: Vector
) => Float64Array;
export interface RidgeModel {
  format: "blood-math/ridge/1";
  columns: number;
  values: number[];
}
export interface BloodMath {
  readonly raw: Dense;
  quantile: Quantile;
  percentile: Quantile;
  nanquantile: Quantile;
  nanpercentile: Quantile;
  median(x: Vector, cols?: number, axis?: 0 | 1 | 2): Float64Array;
  nanmedian(x: Vector, cols?: number, axis?: 0 | 1 | 2): Float64Array;
  dispose(): void;
  gather(
    x: Vector,
    shape: number[],
    strides: number[],
    offset?: number,
    dtype?: 0 | 1 | 2 | 3,
  ): Float64Array;
  cumulativeSum(x: Vector, width?: number, includeInitial?: boolean): Float64Array;
  cumulativeProd(x: Vector, width?: number, includeInitial?: boolean): Float64Array;
  nanReduce(
    op: NanReduction,
    x: Vector,
    cols?: number,
    axis?: 0 | 1 | 2,
    options?: NanOptions,
  ): Float64Array;
  nancumsum(x: Vector, width?: number): Float64Array;
  nancumprod(x: Vector, width?: number): Float64Array;
  scan(x: Vector, width?: number, op?: 0 | 1 | 2 | 3): Float64Array;
  sortRows(x: Vector, width?: number): Float64Array;
  sample(
    seed: number,
    dist: "uniform" | "normal" | "exponential" | "randint",
    size: number,
    first?: number,
    second?: number,
  ): Float64Array;
  csrMatvec(
    data: Vector,
    indices: Vector,
    indptr: Vector,
    x: Vector,
  ): Float64Array;
  csrCg(
    data: Vector,
    indices: Vector,
    indptr: Vector,
    rhs: Vector,
    tol?: number,
    limit?: number,
  ): Float64Array;
  linearFit(
    x: Vector,
    y: Vector,
    cols: number,
    alpha?: number,
    ratio?: number,
    intercept?: boolean,
    tol?: number,
    limit?: number,
  ): Float64Array;
  linearPredict(x: Vector, model: Vector): Float64Array;
  unary(op: Unary, x: Vector): Float64Array;
  binary(
    op: Binary,
    a: Vector,
    b: Vector,
    acols?: number,
    bcols?: number,
  ): Float64Array;
  polyval(coeffs: Vector, x: Vector): Float64Array;
  clip(x: Vector, low: number, high: number): Float64Array;
  reduce(
    op: Reduction,
    x: Vector,
    cols?: number,
    axis?: 0 | 1 | 2,
    ddof?: number,
    method?: "numpy" | "stable",
  ): Float64Array;
  softmax(x: Vector, cols?: number, axis?: 0 | 1 | 2): Float64Array;
  transpose(x: Vector, cols: number): Float64Array;
  dot(a: Vector, b: Vector): number;
  matmul(a: Vector, b: Vector, inner: number): Float64Array;
  gram(x: Vector, cols: number): Float64Array;
  covariance(x: Vector, cols: number, ddof?: number): Float64Array;
  distances(
    a: Vector,
    b: Vector,
    cols: number,
    squared?: boolean,
  ): Float64Array;
  cholesky(a: Vector): Float64Array;
  solve(a: Vector, b: Vector): Float64Array;
  solveSpd(a: Vector, b: Vector): Float64Array;
  qr(x: Vector, cols: number): { q: Float64Array; r: Float64Array };
  eigh(x: Vector): { values: Float64Array; vectors: Float64Array };
  svd(
    x: Vector,
    cols: number,
  ): { u: Float64Array; s: Float64Array; vh: Float64Array };
  leastSquares(
    x: Vector,
    y: Vector,
    cols: number,
    rcond?: number,
  ): { solution: Float64Array; rank: number };
  fitScaler(
    x: Vector,
    cols: number,
  ): { mean: Float64Array; scale: Float64Array };
  fitRidge(x: Vector, y: Vector, columns: number, alpha?: number): RidgeModel;
  predict(x: Vector, model: RidgeModel): Float64Array;
}
export type ExpProfile = "auto" | "apple-arm64" | "glibc-x86_64" | "portable";
export function createMath(
  module: WebAssembly.Module | WebAssembly.Instance,
  options?: { expProfile?: ExpProfile },
): BloodMath;
