import type { Dense } from "./_bridge/dense.mjs";
import type { Vector } from "./_bridge/index.mjs";
export { createDense, type Dense } from "./_bridge/dense.mjs";
export type { Input, Prepared, Vector } from "./_bridge/index.mjs";
export type Unary =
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
  | "sigmoid";
export type Binary =
  | "add"
  | "subtract"
  | "multiply"
  | "divide"
  | "minimum"
  | "maximum"
  | "power";
export type Reduction =
  | "sum"
  | "mean"
  | "var"
  | "std"
  | "min"
  | "max"
  | "argmin"
  | "argmax"
  | "norm"
  | "logsumexp";
export interface RidgeModel {
  format: "blood-math/ridge/1";
  columns: number;
  values: number[];
}
export interface BloodMath {
  readonly raw: Dense;
  dispose(): void;
  unary(op: Unary, x: Vector): Float64Array;
  binary(
    op: Binary,
    a: Vector,
    b: Vector,
    acols?: number,
    bcols?: number,
  ): Float64Array;
  clip(x: Vector, low: number, high: number): Float64Array;
  reduce(
    op: Reduction,
    x: Vector,
    cols?: number,
    axis?: 0 | 1 | 2,
    ddof?: number,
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
export function createMath(
  module: WebAssembly.Module | WebAssembly.Instance,
): BloodMath;
