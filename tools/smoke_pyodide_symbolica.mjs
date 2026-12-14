// Smoke test of a Pyodide wheel of Symbolica (see tools/build_pyodide_wheel.sh) in Node.js.
//
// Usage:
//   PYODIDE_ROOT=<Pyodide dist directory or the root that contains dist/> \
//   SYMBOLICA_PYODIDE_WHEEL=<wheel> node tools/smoke_pyodide_symbolica.mjs
//
// Optional environment variables:
//   SYMBOLICA_NATIVE_PYTHON  a native Python with Symbolica installed (built from the same
//                            sources). It saves an evaluator with JIT-compiled code, which
//                            the test then loads in Pyodide and compares with the native
//                            results, and it loads the evaluator that Pyodide saves. It runs
//                            in isolated mode (-I): PYTHONPATH and the working directory are
//                            not on its module path.
//   SYMBOLICA_SMOKE_TIMING   set to 0 to skip the timing of the JIT against the interpreter.
//
// With a wheel built with the `wasm_jit` feature, the test checks the WebAssembly JIT: it is
// on by default, evaluates real and complex batches, calls Python functions, falls back to
// the interpreter with a warning, and saved evaluators load in both directions. Last, it runs
// itself again in a Node.js that refuses `eval` (SYMBOLICA_SMOKE_NO_EVAL=1, set internally),
// where evaluators must be interpreted after a warning.
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const pyodideRoot = process.env.PYODIDE_ROOT;
const wheelPath = process.env.SYMBOLICA_PYODIDE_WHEEL;

if (!pyodideRoot || !wheelPath) {
  throw new Error("Set PYODIDE_ROOT and SYMBOLICA_PYODIDE_WHEEL");
}

// The model that the native build saves and Pyodide loads: a registered Python function
// and a retained function body. Python functions are not saved, so both sides register them.
const MODEL = String.raw`
import cmath
import math

from symbolica import E, S, FunctionDefinition

def smoke_model():
    x, y = S("x", "y")
    S("smoke_native_cb", eval={
        "float": lambda a: math.exp(-a[0] * a[0]) + 0.5,
        "complex": lambda a: cmath.exp(-a[0] * a[0]) + 0.5,
    })
    body = FunctionDefinition(
        S("smoke_native_body"), [S("smoke_u")], E("smoke_u^3 - 2*smoke_u + 1"), inlining="never"
    )
    expr = E(
        "x^2*y + sin(x) + smoke_native_cb(x*y)"
        " + smoke_native_body(x + y)*smoke_native_body(x - y)"
    )
    return expr, [x, y], [body]

MODEL_INPUTS = [[0.5, 1.5], [-1.25, 2.0], [3.0, -0.75]]
`;

const NATIVE_SAVE = String.raw`
import json
import sys

import numpy as np

expr, params, functions = smoke_model()
ev = expr.evaluator(params, functions=functions)
inputs = np.array(MODEL_INPUTS)
real = ev.evaluate(inputs)
complex_ = ev.evaluate_complex(inputs + 0.25j)
saved = ev.save()
assert saved[:10] == b"\xffSYMEVAL\x02\x01", saved[:10]
json.dump(
    {
        "save": saved.hex(),
        "real": real.tolist(),
        "complex": [[[z.real, z.imag] for z in row] for row in complex_.tolist()],
    },
    open(sys.argv[1], "w"),
)
`;

const NATIVE_LOAD = String.raw`
import sys

import numpy as np

from symbolica import Evaluator

smoke_model()
data = json.load(open(sys.argv[1]))
ev = Evaluator.load(bytes.fromhex(data["save"]))
inputs = np.array(MODEL_INPUTS)
real = ev.evaluate(inputs)
complex_ = ev.evaluate_complex(inputs + 0.25j)
want = np.array(data["real"])
assert np.allclose(real, want, rtol=1e-12, atol=0), (real, want)
want = np.array([[complex(*z) for z in row] for row in data["complex"]])
assert np.allclose(complex_, want, rtol=1e-12, atol=0), (complex_, want)
print("PASS native build loads the Pyodide save")
`;

/** Run `script` with the native Python on the JSON `input`, and return its JSON output. */
function runNative(script, input) {
  const python = process.env.SYMBOLICA_NATIVE_PYTHON;
  const dir = mkdtempSync(join(tmpdir(), "symbolica-smoke-"));
  try {
    const file = join(dir, "data.json");
    if (input !== undefined) {
      writeFileSync(file, input);
    }
    // Isolated mode (-I): the working directory is not on sys.path, so that a Symbolica
    // module there (such as a `maturin develop` build at the root of a checkout) cannot
    // shadow the one installed for this Python.
    execFileSync(python, ["-I", "-c", MODEL + "import json\n" + script, file], {
      stdio: ["ignore", "inherit", "inherit"],
    });
    return input === undefined ? readFileSync(file, "utf8") : null;
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

const TEST = String.raw`
import cmath
import json
import math
import time
import warnings

import js
import numpy as np

import symbolica
from symbolica import E, S, get_version

Evaluator = symbolica.Evaluator
failures = []

def check(name, ok, detail=None):
    print(("PASS " if ok else "FAIL ") + name + ("" if detail is None else ": " + str(detail)))
    if not ok:
        failures.append(name)

def close(a, b, tol=1e-12):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and bool(np.all(np.abs(a - b) <= tol * (1 + np.abs(b))))

def compiled_modules():
    """The number of WebAssembly modules compiled so far."""
    return int(js.symbolicaSmokeModules)

def evaluate_recording(f, *args):
    """Return the result of f(*args), the warnings and the number of compiled modules."""
    before = compiled_modules()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = f(*args)
    return result, [str(w.message) for w in caught], compiled_modules() - before

# Basic functionality.
print(get_version())
x, y = S("x", "y")
e = E("x^2 + 2*x*y + 1")
print(e.derivative(x))
expanded = E("(x + y)^3").expand()
check("expand", str((expanded - E("x^3 + 3*x^2*y + 3*x*y^2 + y^3")).expand()) == "0")
check("evaluate", E("(x + y)^3").evaluate({x: 1., y: 2.}) == 27.)

try:
    E("x").evaluator([x]).export_symjit()
    has_wasm_jit = False
except RuntimeError as error:
    # Builds with the WebAssembly JIT refuse to export a SymJIT application.
    has_wasm_jit = "WebAssembly" in str(error)
except AttributeError:
    has_wasm_jit = False
print("WebAssembly JIT:", has_wasm_jit)

points = np.array([[3.0, 5.0], [1.0, 2.0], [-0.5, 0.25], [2.5, -1.5]])
cpoints = points + 1j * points[:, ::-1]

# Real and complex evaluation, single rows and batches; the JIT is on by default.
f = E("x^2 + 2*x*y + 1 + sin(x)*cos(y) + exp(-x^2)/(1 + y^2)")
ev = f.evaluator([x, y])
ref = f.evaluator([x, y], jit_compile=False)
got, caught, modules = evaluate_recording(ev.evaluate, points)
check("interpreted without JIT: no modules", evaluate_recording(ref.evaluate, points)[2] == 0)
check("real batch", close(got, ref.evaluate(points)), got.ravel())
check("real single row", close(ev.evaluate(points[:1]), ref.evaluate(points[:1])))
check("complex batch", close(ev.evaluate_complex(cpoints), ref.evaluate_complex(cpoints)))
check("complex single row", close(ev.evaluate_complex(cpoints[1:2]), ref.evaluate_complex(cpoints[1:2])))
check("lists as input", close(ev.evaluate(points.tolist()), ref.evaluate(points)))
check("transposed input", close(ev.evaluate(points.T.copy().T), ref.evaluate(points)))
check("transposed input, interpreted", close(ref.evaluate(points.T.copy().T), ref.evaluate(points)))
# A single row whose values are not contiguous (stride 2).
wide = np.array([[points[1, 0], 0.0, points[1, 1]]])
check("single non-contiguous row", close(ev.evaluate(wide[:, ::2]), ref.evaluate(points[1:2])))
check("single non-contiguous complex row",
      close(ev.evaluate_complex(wide[:, ::2] + 0.5j), ref.evaluate_complex(points[1:2] + 0.5j)))
# Unaligned data (an odd offset in a buffer): the JIT must not read shifted bytes.
def unaligned(values):
    values = np.asarray(values)
    data = np.frombuffer(bytearray(values.nbytes + 1), dtype=values.dtype, count=values.size, offset=1)
    data[:] = values.ravel()
    data = data.reshape(values.shape)
    assert not data.flags.aligned
    return data
check("unaligned input", close(ev.evaluate(unaligned(points)), ref.evaluate(points)))
check("unaligned single row", close(ev.evaluate(unaligned(points[2:3])), ref.evaluate(points[2:3])))
check("unaligned complex input", close(ev.evaluate_complex(unaligned(cpoints)), ref.evaluate_complex(cpoints)))
# x^y and y^x (calls with swapped arguments must not be merged).
swapped = E("x^y + 100*y^x")
positive = np.array([[1.5, 2.0], [3.0, 0.5], [0.25, 4.0]])
check("swapped arguments", close(swapped.evaluator([x, y]).evaluate(positive),
                                 swapped.evaluator([x, y], jit_compile=False).evaluate(positive)))
if has_wasm_jit:
    check("JIT on by default: module compiled, no warning", modules >= 1 and not caught, (modules, caught))
    ev2 = f.evaluator([x, y], jit_compile=False)
    ev2.jit_compile(True, optimization_level=2)
    got, caught, modules = evaluate_recording(ev2.evaluate, points)
    check("explicit jit_compile(True)", modules >= 1 and not caught and close(got, ref.evaluate(points)))
    ev2.jit_compile(False)
    check("jit_compile(False) interprets", evaluate_recording(ev2.evaluate, points)[2] == 0)

# Python functions with one and two arguments, real and complex.
S("smoke_sq", eval={"float": lambda a: a[0] * a[0] + 1, "complex": lambda a: a[0] * a[0] + 1j})
S("smoke_two", eval={
    "float": lambda a: math.atan2(a[0], a[1]),
    "complex": lambda a: cmath.exp(a[0]) * a[1],
})
g = E("smoke_sq(x) + smoke_two(x, y)*x + smoke_sq(x*y)")
ev = g.evaluator([x, y])
ref = g.evaluator([x, y], jit_compile=False)
got, caught, modules = evaluate_recording(ev.evaluate, points)
check("callbacks real", close(got, ref.evaluate(points)) and not caught, got.ravel())
got, caught, _ = evaluate_recording(ev.evaluate_complex, cpoints)
check("callbacks complex", close(got, ref.evaluate_complex(cpoints)) and not caught, got.ravel())
if has_wasm_jit:
    check("callbacks are JIT-compiled", modules >= 1, modules)

# Python functions with three and five arguments are JIT-compiled as well.
S("smoke_three", eval={
    "float": lambda a: a[0] + 2 * a[1] + 3 * a[2],
    "complex": lambda a: a[0] + 2 * a[1] + 3 * a[2],
})
S("smoke_five", eval={
    "float": lambda a: sum((k + 1) * v for k, v in enumerate(a)),
    "complex": lambda a: sum((k + 1j) * v for k, v in enumerate(a)),
})
h = E("smoke_three(x, y, x*y) + x + smoke_five(x, y, 1, x+y, x^2)")
ev = h.evaluator([x, y])
ref = h.evaluator([x, y], jit_compile=False)
expected = (points[:, 0] + 2 * points[:, 1] + 3 * points[:, 0] * points[:, 1] + points[:, 0]
            + points[:, 0] + 2 * points[:, 1] + 3 + 4 * (points[:, 0] + points[:, 1])
            + 5 * points[:, 0] ** 2)
got, caught, modules = evaluate_recording(ev.evaluate, points)
check("three and five arguments: real", close(got.ravel(), expected) and not caught, (got.ravel(), caught))
got, caught, _ = evaluate_recording(ev.evaluate_complex, cpoints)
check("three and five arguments: complex",
      close(got, ref.evaluate_complex(cpoints)) and not caught, (got.ravel(), caught))
if has_wasm_jit:
    check("three and five arguments are JIT-compiled", modules >= 1, modules)

# Evaluating an evaluator again from its own Python function: the JavaScript host refuses
# the inner JIT evaluation, which is interpreted instead.
holder = {}
depth = [0]
def reentrant(a):
    if depth[0] > 0:
        return a[0]
    depth[0] += 1
    try:
        return float(holder["ev"].evaluate(np.array([[a[0] * 0.5]]))[0][0])
    finally:
        depth[0] -= 1
S("smoke_reentrant", eval={"float": reentrant})
holder["ev"] = E("smoke_reentrant(x) + x").evaluator([x])
got = holder["ev"].evaluate(np.array([[2.0], [6.0]]))
check("re-entrant evaluation", close(got.ravel(), [4.0, 12.0]), got.ravel())

# Save and load round trip: the JIT is compiled again after loading.
exec(MODEL_SOURCE)
expr, params, functions = smoke_model()
ev = expr.evaluator(params, functions=functions)
inputs = np.array(MODEL_INPUTS)
real = ev.evaluate(inputs)
complex_ = ev.evaluate_complex(inputs + 0.25j)
saved = ev.save()
check("save header", saved[:9] == b"\xffSYMEVAL\x02" and saved[9] == (1 if has_wasm_jit else 0), saved[:11])
loaded = Evaluator.load(saved)
got, caught, modules = evaluate_recording(loaded.evaluate, inputs)
check("round trip real", close(got, real) and not caught, got.ravel())
check("round trip complex", close(loaded.evaluate_complex(inputs + 0.25j), complex_))
PYODIDE_SAVE_JSON = json.dumps({
    "save": saved.hex(),
    "real": real.tolist(),
    "complex": [[[z.real, z.imag] for z in row] for row in complex_.tolist()],
})
if has_wasm_jit:
    check("round trip: JIT compiled again", modules >= 1, modules)
    no_jit = expr.evaluator(params, functions=functions, jit_compile=False)
    reloaded = Evaluator.load(no_jit.save())
    check("round trip keeps jit_compile=False", evaluate_recording(reloaded.evaluate, inputs)[2] == 0)

# Load an evaluator saved by a native build, with its JIT-compiled code.
native = json.loads(NATIVE_SAVE_JSON) if NATIVE_SAVE_JSON else None
if native is None:
    print("SKIP native save (set SYMBOLICA_NATIVE_PYTHON)")
else:
    loaded = Evaluator.load(bytes.fromhex(native["save"]))
    got, caught, modules = evaluate_recording(loaded.evaluate, inputs)
    check("native save: real", close(got, native["real"]) and not caught, got.ravel())
    want = np.array([[complex(*z) for z in row] for row in native["complex"]])
    check("native save: complex", close(loaded.evaluate_complex(inputs + 0.25j), want))
    if has_wasm_jit:
        check("native save: JIT compiled again", modules >= 1, modules)

# Timing of the JIT against the interpreter on a medium-sized evaluator.
if TIMING:
    z, w = S("z", "w")
    medium = E("(1 + x + 2*y + 3*z + 4*w)^8 + sin(x*y)*cos(z - w) + exp(-x^2 - y^2)").expand()
    batch = np.random.default_rng(1).uniform(-1, 1, size=(20000, 4))
    cbatch = batch + 0.5j * batch[:, ::-1]

    def best(f, *args, reps=3):
        times = []
        for _ in range(reps):
            start = time.perf_counter()
            f(*args)
            times.append(time.perf_counter() - start)
        return min(times)

    start = time.perf_counter()
    jit = medium.evaluator([x, y, z, w])
    interp = medium.evaluator([x, y, z, w], jit_compile=False)
    built = time.perf_counter() - start
    start = time.perf_counter()
    first = jit.evaluate(batch[:1])
    compile_real = time.perf_counter() - start
    start = time.perf_counter()
    jit.evaluate_complex(cbatch[:1])
    compile_complex = time.perf_counter() - start
    # The expanded polynomial cancels: compare relative to the size of its terms.
    def deviation(a, b, data):
        scale = np.abs(interp.evaluate(np.abs(data)))
        return float(np.max(np.abs(np.asarray(a) - np.asarray(b)) / (1 + scale)))
    d = deviation(jit.evaluate(batch), interp.evaluate(batch), batch)
    check("timing: same results", d < 1e-12, "max deviation %.2g" % d)
    d = deviation(jit.evaluate_complex(cbatch), interp.evaluate_complex(cbatch), cbatch)
    check("timing: same complex results", d < 1e-12, "max deviation %.2g" % d)
    rows = len(batch)
    print("TIMING evaluator with %d instructions (built in %.2f s)" % (
        len(interp.get_instructions().instructions), built))
    print("TIMING first evaluation (JIT compilation): real %.1f ms, complex %.1f ms" % (
        1e3 * compile_real, 1e3 * compile_complex))
    for label, a, b, data in [
        ("real batch", jit.evaluate, interp.evaluate, batch),
        ("complex batch", jit.evaluate_complex, interp.evaluate_complex, cbatch),
    ]:
        tj, ti = best(a, data), best(b, data)
        print("TIMING %s of %d rows: JIT %.1f ms (%.0f ns/row), interpreter %.1f ms (%.0f ns/row), speedup %.1fx" % (
            label, rows, 1e3 * tj, 1e9 * tj / rows, 1e3 * ti, 1e9 * ti / rows, ti / tj))
    single = batch[:1]
    calls = 2000
    def repeat(f):
        for _ in range(calls):
            f(single)
    tj, ti = best(repeat, jit.evaluate), best(repeat, interp.evaluate)
    print("TIMING single row: JIT %.1f us/call, interpreter %.1f us/call" % (1e6 * tj / calls, 1e6 * ti / calls))

print("FAILURES:", failures if failures else "none")
assert not failures, failures
print("SMOKE OK")
`;

// Run in a Node.js that refuses to evaluate code from strings (as a Content Security Policy
// without 'unsafe-eval' or Cloudflare Workers do): the emscripten host of the JIT cannot be
// installed, so evaluators must be interpreted after one warning, instead of aborting Pyodide.
const NO_EVAL_TEST = String.raw`
import warnings

import js
import numpy as np

import symbolica
from symbolica import E, S

failures = []

def check(name, ok, detail=None):
    print(("PASS " if ok else "FAIL ") + name + ("" if detail is None else ": " + str(detail)))
    if not ok:
        failures.append(name)

try:
    js.eval("0")
    eval_refused = False
except Exception:
    eval_refused = True
check("no eval: JavaScript eval is refused", eval_refused)

try:
    E("x").evaluator([S("x")]).export_symjit()
    has_wasm_jit = False
except RuntimeError as error:
    has_wasm_jit = "WebAssembly" in str(error)
except AttributeError:
    has_wasm_jit = False

x, y = S("x", "y")
for k, (expression, inputs, want) in enumerate([
    ("x^2 + 1", [[2.0], [3.0]], [[5.0], [10.0]]),
    ("x*y + sin(0*x)", [[2.0, 3.0]], [[6.0]]),
]):
    ev = E(expression).evaluator([x, y][:len(inputs[0])])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        before = int(js.symbolicaSmokeModules)
        got = ev.evaluate(np.array(inputs))
        got_complex = ev.evaluate_complex(np.array(inputs) + 0j)
        again = ev.evaluate(np.array(inputs))
        modules = int(js.symbolicaSmokeModules) - before
    messages = [str(w.message) for w in caught]
    check("no eval: evaluator %d interpreted" % k,
          np.allclose(got, want) and np.allclose(got_complex, want) and np.allclose(again, want),
          got.ravel())
    if has_wasm_jit:
        check("no eval: evaluator %d warned once, no module compiled" % k,
              len(messages) == 1 and "from strings" in messages[0] and modules == 0,
              (messages, modules))

print("FAILURES:", failures if failures else "none")
assert not failures, failures
print("NO EVAL OK")
`;

const noEvalChild = process.env.SYMBOLICA_SMOKE_NO_EVAL === "1";

try {
  const pyodideDist = existsSync(`${pyodideRoot}/dist/pyodide.mjs`)
    ? `${pyodideRoot}/dist`
    : pyodideRoot;
  const native =
    process.env.SYMBOLICA_NATIVE_PYTHON && !noEvalChild ? runNative(NATIVE_SAVE) : null;

  const { loadPyodide } = await import(
    pathToFileURL(`${pyodideDist}/pyodide.mjs`).href
  );
  const pyodide = await loadPyodide({ indexURL: `${pyodideDist}/` });
  console.log("Pyodide", pyodide.version);

  await pyodide.loadPackage(["micropip", "numpy"]);
  const wheel = `/tmp/${basename(wheelPath)}`;
  pyodide.FS.writeFile(wheel, readFileSync(wheelPath));
  await pyodide.runPythonAsync(`
import micropip
await micropip.install(${JSON.stringify(`emfs:${wheel}`)})
`);

  // Count the WebAssembly modules that are compiled, such as those of the JIT.
  globalThis.symbolicaSmokeModules = 0;
  WebAssembly.Module = new Proxy(WebAssembly.Module, {
    construct(target, args, newTarget) {
      globalThis.symbolicaSmokeModules += 1;
      return Reflect.construct(target, args, newTarget);
    },
  });

  if (noEvalChild) {
    await pyodide.runPythonAsync(NO_EVAL_TEST);
  } else {
    pyodide.globals.set("MODEL_SOURCE", MODEL);
    pyodide.globals.set("NATIVE_SAVE_JSON", native ?? "");
    pyodide.globals.set("TIMING", process.env.SYMBOLICA_SMOKE_TIMING !== "0");
    await pyodide.runPythonAsync(MODEL + TEST);
    if (native !== null) {
      runNative(NATIVE_LOAD, pyodide.globals.get("PYODIDE_SAVE_JSON"));
    } else {
      console.log("SKIP loading the Pyodide save natively (set SYMBOLICA_NATIVE_PYTHON)");
    }
    // The same wheel in a Node.js without `eval` (see NO_EVAL_TEST), in a new process.
    execFileSync(
      process.execPath,
      ["--disallow-code-generation-from-strings", fileURLToPath(import.meta.url)],
      { env: { ...process.env, SYMBOLICA_SMOKE_NO_EVAL: "1" }, stdio: ["ignore", "inherit", "inherit"] },
    );
  }
} catch (error) {
  console.error(error?.message ?? String(error));
  if (error?.stack) {
    console.error(error.stack);
  }
  process.exitCode = 1;
}
