import { createDense } from "./_bridge/dense.mjs";
export { createDense };

const unary = [
  "abs",
  "sqrt",
  "exp",
  "log",
  "log1p",
  "expm1",
  "sin",
  "cos",
  "tanh",
  "square",
  "negative",
  "sigmoid",
  "tan",
  "arcsin",
  "arccos",
  "arctan",
  "sinh",
  "cosh",
  "exp2",
  "log2",
  "log10",
  "cbrt",
  "floor",
  "ceil",
  "trunc",
  "rint",
  "reciprocal",
  "sign",
  "positive",
  "degrees",
  "radians",
  "logical_not",
  "arcsinh",
  "arccosh",
  "arctanh",
];
const binary = [
  "add",
  "subtract",
  "multiply",
  "divide",
  "minimum",
  "maximum",
  "power",
  "hypot",
  "arctan2",
  "copysign",
  "logaddexp",
  "logaddexp2",
  "equal",
  "not_equal",
  "less",
  "less_equal",
  "greater",
  "greater_equal",
  "logical_and",
  "logical_or",
  "logical_xor",
];
const reductions = [
  "sum",
  "mean",
  "var",
  "std",
  "min",
  "max",
  "argmin",
  "argmax",
  "norm",
  "logsumexp",
  "prod",
  "any",
  "all",
  "ptp",
  "count_nonzero",
];
const nanReductions = [
  "nansum",
  "nanmean",
  "nanvar",
  "nanstd",
  "nanmin",
  "nanmax",
  "nanargmin",
  "nanargmax",
  "nanprod",
];
const quantileMethods = [
  "linear", "lower", "higher", "nearest", "midpoint", "inverted_cdf",
  "averaged_inverted_cdf", "closest_observation", "interpolated_inverted_cdf",
  "hazen", "weibull", "median_unbiased", "normal_unbiased",
];
const format = "blood-math/ridge/1";

const aliases = new Map([
  ["absolute", "abs"],
  ["acos", "arccos"],
  ["acosh", "arccosh"],
  ["asin", "arcsin"],
  ["asinh", "arcsinh"],
  ["atan", "arctan"],
  ["atanh", "arctanh"],
  ["deg2rad", "radians"],
  ["rad2deg", "degrees"],
  ["pow", "power"],
  ["true_divide", "divide"],
  ["atan2", "arctan2"],
  ["amin", "min"],
  ["amax", "max"],
]);
function code(names, name) {
  const op = names.indexOf(aliases.get(name) ?? name);
  if (op < 0) throw RangeError("Unknown operation " + name);
  return op;
}
function rows(x, cols) {
  if (
    !Number.isInteger(cols) ||
    cols <= 0 ||
    !x.length ||
    x.length % cols !== 0
  )
    throw RangeError("Expected a nonempty row-major matrix");
  return x.length / cols;
}
function square(a) {
  const n = Math.sqrt(a.length);
  if (!n || !Number.isInteger(n)) throw RangeError("Expected a square matrix");
  return n;
}
function checkModel(model) {
  const p = model.columns;
  if (
    model.format !== format ||
    !Number.isInteger(p) ||
    p < 1 ||
    p > 1024 ||
    !Array.isArray(model.values) ||
    model.values.length !== 3 * p + 1 ||
    !model.values.every(Number.isFinite) ||
    model.values.slice(p, 2 * p).some((v) => v <= 0)
  )
    throw RangeError("Invalid Ridge model state");
}

function expCode(profile) {
  switch (profile) {
    case "auto":
      if (typeof process !== "undefined") {
        if (process.platform === "darwin" && process.arch === "arm64") return 35;
        if (process.platform === "linux" && process.arch === "x64") return 36;
      }
      return 37;
    case "apple-arm64":
      return 35;
    case "glibc-x86_64":
      return 36;
    case "portable":
      return 37;
    default:
      throw RangeError("Unknown exp profile");
  }
}

export function createMath(module, { expProfile = "auto" } = {}) {
  const exp = expCode(expProfile);
  const raw = createDense(module);
  function call(name, length, ...args) {
    if (!Number.isSafeInteger(length) || length < 1 || length >= 2 ** 28)
      throw RangeError("Invalid result size");
    const result = raw[name](...args, { length, capacity: length });
    if (result.status !== 1)
      throw RangeError(name + " failed with status " + result.status);
    return result.values;
  }
  function nanReduce(op, x, cols = x.length, axis = 2, options = {}) {
    const { ddof = 0, where, mean, initial } = options;
    const n = rows(x, cols);
    if (![0, 1, 2].includes(axis)) throw RangeError("Invalid reduction axis");
    const length = axis === 0 ? cols : axis === 1 ? n : 1;
    const id = code(nanReductions, op);
    const flags = (initial !== undefined ? 1 : 0) |
      (mean !== undefined ? 2 : 0) | (where !== undefined ? 4 : 0);
    if (!flags) return call("nanReduce", length, x, cols, axis, id, ddof);
    return call("nanReduceEx", length, x, where ?? [0], mean ?? [0],
      cols, axis, id, ddof, 0, initial ?? 0, flags);
  }
  function order(x, q, cols, axis, method, flags, weights) {
    const n = rows(x, cols);
    if (![0, 1, 2].includes(axis)) throw RangeError("Invalid quantile axis");
    if (weights === undefined && typeof q === "number" && axis === 2)
      return call("quantile", 1, x, q, method, flags);
    const probs = typeof q === "number" ? [q] : q;
    const length = probs.length * (axis === 0 ? cols : axis === 1 ? n : 1);
    if (weights !== undefined) {
      if (method !== 5) throw RangeError("Weights require inverted_cdf");
      return call("weightedQuantiles", length, x, probs, weights, cols, axis, flags);
    }
    return call("quantiles", length, x, probs, cols, axis, method, flags);
  }
  function quantile(flags) {
    return (x, q, cols = x.length, axis = 2, method = "linear", weights) =>
      order(x, q, cols, axis, code(quantileMethods, method), flags, weights);
  }
  return {
    raw,
    dispose: raw.dispose,
    quantile: quantile(0),
    percentile: quantile(1),
    nanquantile: quantile(2),
    nanpercentile: quantile(3),
    median(x, cols = x.length, axis = 2) {
      return order(x, 0.5, cols, axis, 13, 0);
    },
    nanmedian(x, cols = x.length, axis = 2) {
      return order(x, 0.5, cols, axis, 13, 2);
    },
    gather(x, shape, strides, offset = 0, dtype = 0) {
      if (
        shape.length > 64 ||
        strides.length !== shape.length ||
        !shape.every((d) => Number.isInteger(d) && d > 0)
      )
        throw RangeError("Invalid shape");
      return call(
        "gather",
        shape.reduce((n, d) => n * d, 1),
        x,
        shape,
        strides,
        offset,
        dtype,
      );
    },
    nanReduce,
    nancumsum(x, width = x.length) {
      return call("scan", x.length, x, width, 6);
    },
    nancumprod(x, width = x.length) {
      return call("scan", x.length, x, width, 7);
    },
    scan(x, width = x.length, op = 0) {
      return call("scan", x.length, x, width, op);
    },
    cumulativeSum(x, width = x.length, includeInitial = false) {
      const length = x.length + (includeInitial ? rows(x, width) : 0);
      return call("scan", length, x, width, includeInitial ? 4 : 0);
    },
    cumulativeProd(x, width = x.length, includeInitial = false) {
      const length = x.length + (includeInitial ? rows(x, width) : 0);
      return call("scan", length, x, width, includeInitial ? 5 : 1);
    },
    sortRows(x, width = x.length) {
      return call("sortRows", x.length, x, width);
    },
    sample(seed, dist, size, first = 0, second = 1) {
      return call(
        "sample",
        size,
        seed,
        code(["uniform", "normal", "exponential", "randint"], dist),
        first,
        second,
      );
    },
    csrMatvec(data, indices, indptr, x) {
      return call("csrMatvec", indptr.length - 1, data, indices, indptr, x);
    },
    csrCg(data, indices, indptr, rhs, tol = 1e-10, limit = 500) {
      return call("csrCg", rhs.length, data, indices, indptr, rhs, tol, limit);
    },
    linearFit(
      x,
      y,
      cols,
      alpha = 0,
      ratio = 0,
      intercept = true,
      tol = 1e-10,
      limit = 10000,
    ) {
      if (rows(x, cols) !== y.length) throw RangeError("Invalid response");
      return call(
        "linearFit",
        cols + 1,
        x,
        y,
        cols,
        alpha,
        ratio,
        Number(intercept),
        tol,
        limit,
      );
    },
    linearPredict(x, model) {
      return call("linearPredict", rows(x, model.length - 1), x, model);
    },
    unary(op, x) {
      return call("unary", x.length, x, op === "exp" ? exp : code(unary, op));
    },
    binary(op, a, b, acols = a.length, bcols = b.length) {
      const m = rows(a, acols),
        n = rows(b, bcols);
      if (
        (m !== n && m !== 1 && n !== 1) ||
        (acols !== bcols && acols !== 1 && bcols !== 1)
      )
        throw RangeError("Incompatible shapes");
      return call(
        "binary",
        Math.max(m, n) * Math.max(acols, bcols),
        a,
        b,
        acols,
        bcols,
        code(binary, op),
      );
    },
    polyval(coeffs, x) {
      return call("polyval", x.length, coeffs, x);
    },
    clip(x, low, high) {
      return call("clip", x.length, x, low, high);
    },
    reduce(op, x, cols = x.length, axis = 2, ddof = 0, method = "numpy") {
      if (nanReductions.includes(op)) {
        if (method !== "numpy") throw RangeError("Invalid reduction method");
        return nanReduce(op, x, cols, axis, { ddof });
      }
      const id = code(reductions, op);
      if (method !== "numpy" && (method !== "stable" || id > 3))
        throw RangeError("Invalid reduction method");
      const n = rows(x, cols);
      return call(
        "reduceAxis",
        axis === 0 ? cols : axis === 1 ? n : 1,
        x,
        cols,
        axis,
        id < 4 && method === "numpy" ? id + 15 : id,
        ddof,
      );
    },
    softmax(x, cols = x.length, axis = 1) {
      return call("softmax", x.length, x, cols, axis);
    },
    transpose(x, cols) {
      return call("transpose", x.length, x, cols);
    },
    dot(a, b) {
      if (a.length !== b.length) throw RangeError("Incompatible vectors");
      return call("matmul", 1, a, b, a.length)[0];
    },
    matmul(a, b, inner) {
      return call("matmul", rows(a, inner) * rows(b, inner), a, b, inner);
    },
    gram(x, cols) {
      rows(x, cols);
      return call("gram", cols * cols, x, cols);
    },
    covariance(x, cols, ddof = 1) {
      rows(x, cols);
      return call("covariance", cols * cols, x, cols, ddof);
    },
    distances(a, b, cols, squared = false) {
      return call(
        "distances",
        rows(a, cols) * rows(b, cols),
        a,
        b,
        cols,
        Number(squared),
      );
    },
    cholesky(a) {
      return call("cholesky", a.length, a, square(a));
    },
    solve(a, b) {
      return call("solve", b.length, a, b, square(a));
    },
    solveSpd(a, b) {
      return call("solveSpd", b.length, a, b);
    },
    qr(x, cols) {
      const m = rows(x, cols),
        k = Math.min(m, cols);
      const z = call("qr", k * (m + cols), x, cols);
      return { q: z.subarray(0, m * k), r: z.subarray(m * k) };
    },
    eigh(x) {
      const n = square(x);
      const z = call("eigh", n + n * n, x, n);
      return { values: z.subarray(0, n), vectors: z.subarray(n) };
    },
    svd(x, cols) {
      const m = rows(x, cols),
        k = Math.min(m, cols);
      const z = call("svd", k * (m + cols + 1), x, cols);
      return {
        u: z.subarray(0, m * k),
        s: z.subarray(m * k, m * k + k),
        vh: z.subarray(m * k + k),
      };
    },
    leastSquares(
      x,
      y,
      cols,
      rcond = Number.EPSILON * Math.max(rows(x, cols), cols),
    ) {
      rows(x, cols);
      const z = call("leastSquares", cols + 1, x, y, cols, rcond);
      return { solution: z.subarray(0, cols), rank: z[cols] };
    },
    fitScaler(x, cols) {
      rows(x, cols);
      const z = call("scaleFit", 2 * cols, x, cols);
      return { mean: z.subarray(0, cols), scale: z.subarray(cols) };
    },
    fitRidge(x, y, columns, alpha = 1) {
      rows(x, columns);
      const z = call("train", 3 * columns + 1, x, y, columns, alpha);
      return { format, columns, values: Array.from(z) };
    },
    predict(x, model) {
      checkModel(model);
      return call("predict", rows(x, model.columns), x, model.values);
    },
  };
}
