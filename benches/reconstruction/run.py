"""Compare Symbolica and FireFly on the same rational functions.

From this directory, with CMake, a C++17 compiler, Rust, GMP, FLINT and zlib installed:
    python3 build.py /tmp/firefly
    python3 run.py --work /tmp/firefly --output /tmp/results
    python3 summarize.py /tmp/results/runs.csv
"""

import argparse
import csv
import hashlib
import os
import random
import subprocess
import sys
from pathlib import Path

PRIME = 2**61 - 1
CASES = {
    "f1": 20,
    "f2": 5,
    "f3": 5,
    "f4": 5,
    "factors1": 4,
    "factors2": 4,
    "factors3": 20,
    "factors4": 20,
    "factors5": 20,
    "aajamp": ["x12", "x23", "x34", "x45", "x51"],
    "coeff_prop_4l": ["z", "d"],
}
FIELDS = [
    "case",
    "repeat",
    "engine",
    "mode",
    "status",
    "setup_s",
    "work_s",
    "points",
    "primes",
    "sha256",
    "cpu",
]


def paths(case, work):
    variables = CASES[case]
    if isinstance(variables, int):
        names = [f"x{i + 1}" for i in range(variables)]
        modes = ["shift", "shift-factor"] if case.startswith("factors") else ["shift"]
        return work / "firefly" / "benchmarks" / (case + ".m"), names, modes
    return work / "scaling-rec" / "data" / case, variables, ["none", "factor"]


def configurations(engines, factor_modes, repeat):
    offset = (repeat - 1) % len(engines)
    ordered = engines[offset:] + engines[:offset]
    for stage in ("eval", "reconstruct"):
        for engine in ordered:
            binary, _, suffix = engine.partition("-x")
            modes = factor_modes if binary == "firefly" else ["automatic"]
            for mode in ["eval"] if stage == "eval" else modes:
                yield stage, engine, binary, mode + suffix


def measure(cmd, dest, timeout, stage, count, checks):
    with (dest / "run.log").open("w") as log:
        subprocess.run(
            cmd,
            cwd=dest,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=timeout,
        )
    lines = (dest / "run.log").read_text().splitlines()
    (result,) = (line.split() for line in lines if line.startswith("RESULT "))
    _, setup, work, probes, primes = result
    values = (dest / "values.txt").read_bytes().splitlines(keepends=True)
    if len(values) != count:
        raise ValueError("wrong number of residues")
    # Every run shares the first 16 points. Evaluator runs also share the full stream.
    for key, sample in [("check", values[:16]), (stage, values)]:
        if checks.setdefault(key, sample) != sample:
            raise ValueError(f"residues differ from previous {key} result")
    return {
        "setup_s": setup,
        "work_s": work,
        "points": probes,
        "primes": primes,
        "sha256": hashlib.sha256(b"".join(values)).hexdigest(),
    }


def run_case(case, args, writer, out):
    src, names, firefly_modes = paths(case, args.work)
    folder = args.output / case
    folder.mkdir()
    rng = random.Random(1717)
    n = 1024 if case in ("aajamp", "coeff_prop_4l") else 16384
    rows = [
        " ".join(str(rng.randrange(1, PRIME)) for _ in names) + "\n" for _ in range(n)
    ]
    for mode, points in (("eval", rows), ("check", rows[:16])):
        (folder / f"{mode}.txt").write_text("".join(points))
    checks = {}
    failures = set()
    for repeat in range(1, args.repeat + 1):
        for stage, engine, binary, mode in configurations(
            args.engines, firefly_modes, repeat
        ):
            if (engine, mode) in failures:
                continue
            dest = folder / f"{repeat}-{engine}-{mode}"
            dest.mkdir()
            samples = folder / ("eval.txt" if stage == "eval" else "check.txt")
            cmd = [args.work / f"{binary}-driver", mode, src, samples, *names]
            row = {
                "case": case,
                "repeat": repeat,
                "engine": engine,
                "mode": mode,
                "status": "ok",
                "cpu": args.cpu,
            }
            try:
                row.update(
                    measure(
                        cmd,
                        dest,
                        args.timeout,
                        stage,
                        n if stage == "eval" else 16,
                        checks,
                    )
                )
            except subprocess.TimeoutExpired:
                row["status"] = f"timeout-{args.timeout:g}s"
            except (ValueError, OSError, subprocess.CalledProcessError) as error:
                row["status"] = f"error: {error}"
            if row["status"] != "ok":
                failures.add((engine, mode))
            writer.writerow(row)
            out.flush()
            print(
                case,
                repeat,
                engine,
                mode,
                row["status"],
                row.get("work_s", ""),
                flush=True,
            )
    return not failures


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--work", required=True, type=Path, help="build and source directory"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="new results directory"
    )
    parser.add_argument(
        "--engine",
        dest="engines",
        action="append",
        choices=["symbolica", "firefly", "symbolica-x4", "firefly-x4", "symbolica-x8"],
        help="select one or more engines (default all five)",
    )
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--timeout",
        type=float,
        default=600,
        help="seconds per process, including validation",
    )
    parser.add_argument(
        "--cpu", type=int, help="pin the driver and its children to this CPU (Linux)"
    )
    parser.add_argument("cases", nargs="*", help="case names, default all")
    args = parser.parse_args()
    args.engines = args.engines or [
        "symbolica",
        "firefly",
        "symbolica-x4",
        "firefly-x4",
        "symbolica-x8",
    ]
    args.cases = args.cases or list(CASES)
    if args.repeat < 1 or args.timeout <= 0 or set(args.cases) - CASES.keys():
        parser.error("invalid repeat, timeout, or case name")
    args.work, args.output = args.work.resolve(), args.output.resolve()
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    args.output.mkdir(parents=True, exist_ok=False)
    ok = True
    with (args.output / "runs.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, FIELDS, lineterminator="\n")
        writer.writeheader()
        for case in args.cases:
            ok = run_case(case, args, writer, out) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
