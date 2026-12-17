"""Sensitivity study for ALL 13 algorithms (Supplementary S9.6 / Table S19).

Cells per problem: budget 1000xD at base population, budget 5000xD at base
population, budget 1000xD at population 100 (population methods only; SA is
single-solution and CMA-ES uses lambda = 4+floor(3 ln D), so pop=100 is n/a).
8 runs per cell. Seeds: SeedSequence(20250101).spawn(13*5*3*8) indexed by
(algo, problem, cell, run). One cell per process; a crash writes nan.
Writes sensitivity_all.csv and tables_sensitivity.tex next to this script.
Run from project root: python sensitivity_all.py
"""
import os, sys, csv, time, subprocess
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from problems import PROBLEMS, evaluate_unit
from algorithms import ALGORITHMS

RUNS = 8
CELLS = [("1000", 1000, "base"), ("5000", 5000, "base"), ("1000", 1000, "100")]
CHILDREN = np.random.SeedSequence(20250101).spawn(len(ALGORITHMS) * 5 * len(CELLS) * RUNS)
PID = ["E1", "E2", "E3", "E4", "E5"]


def run_cell(pid, ai, ci):
    name, _lg, func, _pr = ALGORITHMS[ai]
    D = len(PROBLEMS[pid]["names"])
    bmax, bud, popmode = CELLS[ci]
    max_fes = bud * D
    fn = lambda u: evaluate_unit(pid, u)[0]
    vals, times = [], []
    for r in range(RUNS):
        seed = CHILDREN[((ai * 5 + int(pid[1]) - 1) * len(CELLS) + ci) * RUNS + r]
        rng = np.random.default_rng(seed)
        kw = {}
        if popmode == "100":
            kw["pop"] = 100
        t0 = time.perf_counter()
        try:
            best, bx, _c = func(fn, rng, D, max_fes, **kw)
        except TypeError:
            best, bx, _c = func(fn, rng, D, max_fes)
        times.append(time.perf_counter() - t0)
        vals.append(float(best))
    return pid, name, bmax, ("100" if popmode == "100" else "base"), float(np.median(vals)), float(np.mean(times))


def cell_line(task):
    pid, ai, ci = task
    try:
        r = run_cell(pid, ai, ci)
        return f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]:.6f},{r[5]:.3f}"
    except Exception as e:
        name = ALGORITHMS[ai][0]
        print(f"cell {pid} {name} {CELLS[ci][0]} failed: {e}", flush=True)
        return f"{pid},{name},{CELLS[ci][0]},{'100' if CELLS[ci][2]=='100' else 'base'},nan,nan"


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    if len(sys.argv) > 1 and sys.argv[1] == "--cell":
        pid, ai, ci = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        print(cell_line((pid, ai, ci)), flush=True)
        sys.exit(0)
    tasks = []
    for pid in PID:
        for ai, (name, *_r) in enumerate(ALGORITHMS):
            for ci in range(len(CELLS)):
                if CELLS[ci][2] == "100" and name in ("SA", "CMA-ES"):
                    continue
                tasks.append((pid, ai, ci))
    print(f"{len(tasks)} cells", flush=True)
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def launch(task):
        pid, ai, ci = task
        p = subprocess.run([sys.executable, "-u", os.path.abspath(__file__), "--cell", pid, str(ai), str(ci)],
                           capture_output=True, text=True, cwd=here)
        line = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
        if "," not in line or "nan" in line:
            return cell_line(task)
        return line

    rows = []
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        futs = {ex.submit(launch, t): t for t in tasks}
        for f in as_completed(futs):
            try:
                rows.append(f.result())
            except Exception as e:
                print("launch failed", e, flush=True)
    rows = sorted(rows)
    _dat = os.path.join(here, "..", "data")
    _dat = _dat if os.path.isdir(_dat) else here
    with open(os.path.join(_dat, "sensitivity_all.csv"), "w") as fh:
        fh.write("problem,algorithm,budget_per_dim,population,median,mean_time_s\n")
        for r in rows:
            fh.write(r + "\n")
    _tab = os.path.join(here, "..", "tables")
    _tab = _tab if os.path.isdir(_tab) else here
    with open(os.path.join(_tab, "tables_sensitivity.tex"), "w") as fh:
        fh.write("\\begin{longtable}{@{}lllccc@{}}\n\\toprule\n")
        fh.write("\\textbf{Problem} & \\textbf{Algorithm} & \\textbf{Budget ($\\times D$)} & \\textbf{Pop.} & \\textbf{Median} & \\textbf{Time/run (s)} \\\\\n\\midrule\n\\endfirsthead\n\\toprule\n\\textbf{Problem} & \\textbf{Algorithm} & \\textbf{Budget ($\\times D$)} & \\textbf{Pop.} & \\textbf{Median} & \\textbf{Time/run (s)} \\\\\n\\midrule\n\\endhead\n\\bottomrule\n\\endfoot\n")
        cur = None
        for r in rows:
            f = r.split(",")
            if cur is not None and f[0] != cur:
                fh.write("\\midrule\n")
            cur = f[0]
            med = float(f[4]); tm = float(f[5])
            fh.write(f"{f[0]} & {f[1]} & {f[2]} & {f[3]} & {med:.4f} & {tm:.1f} \\\\\n")
        fh.write("\\end{longtable}\n")
    print(f"done {len(rows)} rows", flush=True)
