"""Print the reconstruction and evaluator tables for a benchmark CSV."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

from run import CASES

ENGINES = {
    "symbolica": "Symbolica",
    "firefly": "FireFly",
    "symbolica-x4": "Symbolica `Zp64x4`",
    "firefly-x4": "FireFly ×4",
    "symbolica-x8": "Symbolica `Zp64x8`",
}


def tables(rows):
    cases = set()
    samples = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["status"] != "ok":
            raise ValueError(
                f"incomplete run for {row['case']} {row['engine']} {row['mode']}: {row['status']}"
            )
        cases.add(row["case"])
        samples[row["case"], row["engine"]][row["mode"]].append(row)

    engines = [e for e in ENGINES if any(engine == e for _, engine in samples)]
    scalar = [e for e in engines if "-x" not in e]

    def header(labels):
        return [
            "| " + " | ".join(["Input", *labels]) + " |",
            "|---|" + "---:|" * len(labels),
        ]

    reconstruction = header(
        [f"{ENGINES[e]} (s)" for e in engines]
        + [f"{ENGINES[e]} probes" for e in scalar]
    )
    evaluation = header([f"{ENGINES[e]} (ns/point)" for e in engines])
    for case in CASES:
        if case not in cases:
            continue
        times, probes, costs = [], [], []
        for engine in engines:
            modes = samples[case, engine]
            rec = {
                name: runs
                for name, runs in modes.items()
                if not name.startswith("eval")
            }
            if rec:
                fastest = min(
                    median(float(r["setup_s"]) + float(r["work_s"]) for r in runs)
                    for runs in rec.values()
                )
                fewest = min(
                    median(int(r["points"]) for r in runs) for runs in rec.values()
                )
                times.append(f"{fastest:.4g}")
                if engine in scalar:
                    probes.append(f"{fewest:,.0f}")
            else:
                times.append("—")
                if engine in scalar:
                    probes.append("—")
            ev = modes.get("eval" + engine.partition("-x")[2], [])
            costs.append(
                f"{median(float(r['work_s']) * 1e9 / int(r['points']) for r in ev):,.1f}"
                if ev
                else "—"
            )
        reconstruction.append("| " + " | ".join([f"`{case}`", *times, *probes]) + " |")
        evaluation.append("| " + " | ".join([f"`{case}`", *costs]) + " |")
    return "\n".join(reconstruction) + "\n\n" + "\n".join(evaluation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    with args.csv.open(newline="") as f:
        print(tables(csv.DictReader(f)))
