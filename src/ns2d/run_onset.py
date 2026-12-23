#!/usr/bin/env -S uv run --with numpy --with scipy python3
"""
Does local time stepping move the 2D buffet onset angle? Regenerates results.csv from nothing.

For each grid and Mach number this converges a steady flow a little below onset, raises the angle of
attack in one step, and marches on two ways from that same flow: with local time steps, and in true
time. It runs only the two angles either side of each onset: the last that settles and the first that
keeps oscillating.

Needs g++ and takes about 40 minutes on 4 cores. Files go to build/ (ignored by git).
"""

import csv
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import grid

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
FLAGS = (
    "-O3 -march=native -fopenmp-simd -fno-math-errno -fno-trapping-math "
    "-fassociative-math -fno-signed-zeros -freciprocal-math"
).split()

STEADY = "w=1 cfl=3.5 cfls=1.8 kc=.25"
DUAL = "w=1 cfl=5 cfls=1.8 kc=.25 mode=dual dt=.25 inner=30"

# name, Mach, grid, angles converged on the way up, angles for local time stepping, angles for true time
CASES = [
    ("fine at trailing edge", 0.725, "g_te", (4.5, 4.9), (4.95, 5.0), (4.95, 5.0)),
    ("fine near shock", 0.725, "g_shock", (4.5,), (4.6, 4.7), (4.6, 4.7)),
    ("even spacing", 0.725, "g_uni", (4.5,), (4.7, 4.8), (4.8, 4.9)),
    ("coarse at trailing edge", 0.725, "g_tec", (4.5,), (4.6, 4.7), (4.7, 4.8)),
    ("fine at trailing edge", 0.80, "g_te", (1.4, 2.5), (2.6, 2.7), (2.8, 2.9)),
]


def solve(out, mach, mesh, alpha, options, init=None):
    args = [f"M={mach}", f"grid={mesh}", f"alpha={alpha}", f"out={out}", *options.split()]
    if init:
        args.append(f"init={init}.sav")
    subprocess.run([str(BUILD / "ns2d"), *args], cwd=BUILD, check=True, capture_output=True)
    return out


def swing(cl, start, stop):
    """Half the peak-to-peak lift over a fraction of the run."""
    part = cl[int(len(cl) * start) : int(len(cl) * stop)]
    return float(np.ptp(part) / 2)


def main():
    BUILD.mkdir(exist_ok=True)
    subprocess.run(["g++", *FLAGS, "-o", str(BUILD / "ns2d"), str(HERE / "ns2d.cpp")], check=True)
    os.chdir(BUILD)
    for name, mode in (("g_te", "te"), ("g_uni", "uni"), ("g_shock", "shock"), ("g_tec", "tecoarse")):
        grid.make(name, mode=mode)

    def base(case):
        _, mach, mesh, chain, _, _ = case
        last = None
        for alpha in chain:
            options = f"{STEADY} n=3500" + ("" if last else " warm=400")
            last = solve(f"base_{mesh}_{mach}_{alpha}", mach, mesh, alpha, options, last)
        return last

    def march(job):
        case, start, method, alpha = job
        name, mach, mesh, *_ = case
        options = f"{STEADY} n=5000" if method == "local" else f"{DUAL} n=1100"
        out = solve(f"{method}_{mesh}_{mach}_{alpha}", mach, mesh, alpha, options, start)
        cl = np.loadtxt(BUILD / f"{out}.log")[:, 2]
        row = [mach, name, method, alpha, f"{cl[-len(cl) // 4:].mean():.4f}"]
        row += [f"{swing(cl, a, b):.5f}" for a, b in ((0.25, 0.5), (0.5, 0.75), (0.75, 1.0))]
        print(*row, sep="  ", flush=True)
        return row

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        starts = list(pool.map(base, CASES))
        jobs = [(c, s, "local", a) for c, s in zip(CASES, starts) for a in c[4]]
        jobs += [(c, s, "true", a) for c, s in zip(CASES, starts) for a in c[5]]
        rows = list(pool.map(march, jobs))

    with open(HERE / "results.csv", "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow("mach grid time_stepping alpha_deg mean_cl swing_q2 swing_q3 swing_q4".split())
        out.writerows(rows)


if __name__ == "__main__":
    main()
