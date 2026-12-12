"""Fetch pinned inputs and build both benchmark drivers without a system install."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPOS = {
    "firefly": (
        "https://gitlab.com/firefly-library/firefly.git",
        "a352e0abe70a7df3c0fa85b35603a670de19ad8b",
    ),
    "scaling-rec": (
        "https://github.com/a-maier/scaling-rec.git",
        "e79e8886f9a50a577029f7fe98dc538ab5b6e0f3",
    ),
}


def run(*cmd, **kwargs):
    return subprocess.run(cmd, check=True, text=True, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    for name, (url, commit) in REPOS.items():
        src = work / name
        if not src.exists():
            run("git", "init", "-q", src)
            run("git", "-C", src, "fetch", "--depth=1", url, commit)
            run("git", "-C", src, "checkout", "-q", "--detach", commit)
        rev = run(
            "git", "-C", src, "rev-parse", "HEAD", capture_output=True
        ).stdout.strip()
        if rev != commit:
            raise SystemExit(f"{src} is at {rev}, expected {commit}")
    src, build = work / "firefly", work / "firefly-build"
    run(
        "cmake",
        "-S",
        src,
        "-B",
        build,
        "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DWITH_FLINT=true",
        "-DCMAKE_CXX_FLAGS=-march=native",
    )
    run("cmake", "--build", build, "--target", "FireFly_static", "-j", str(args.jobs))
    run(
        os.environ.get("CXX", "c++"),
        "-O3",
        "-march=native",
        "-DNDEBUG",
        "-std=c++17",
        "-I",
        build / "include",
        "-I",
        src / "source/include",
        HERE / "firefly.cpp",
        build / "libfirefly.a",
        "-lgmpxx",
        "-lgmp",
        "-lflint",
        "-lz",
        "-pthread",
        "-o",
        work / "firefly-driver",
    )
    env = dict(os.environ)
    env.setdefault("RUSTFLAGS", "-C target-cpu=native")
    output = run(
        "cargo",
        "build",
        "--profile",
        "bench",
        "--features",
        "symbolica_benchmarks",
        "--bench",
        "reconstruction_comparison",
        "--message-format=json-render-diagnostics",
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
    )
    for msg in map(json.loads, output.stdout.splitlines()):
        if msg.get("target", {}).get("name") == "reconstruction_comparison" and msg.get(
            "executable"
        ):
            shutil.copy2(msg["executable"], work / "symbolica-driver")
            return
    raise RuntimeError("Cargo did not report a benchmark executable")


if __name__ == "__main__":
    main()
