"""Run 13 algorithms x 5 problems x 30 runs. Budget = 1000 x D evaluations.

Seed rule (identical to the manuscript): child = SeedSequence(20240901)
.spawn(13*5*30)[(algo_idx-1)*150+(prob_idx-1)*30+(run_idx-1)],
run_idx in 1..30, algo_idx in 1..13, prob_idx in 1..5, via
numpy default_rng(child).

Parallelised over (problem, algorithm) pairs with multiprocessing.
"""
import argparse, os, pickle, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from problems import PROBLEMS, evaluate_unit
from algorithms import ALGORITHMS

RUNS = 30
MAXFES_PER_DIM = 1000
CHILDREN = np.random.SeedSequence(20240901).spawn(13*5*30)


def child_for(ai, pi, r):
    return CHILDREN[(ai)*150 + (pi)*30 + (r-1)]


def run_block(args):
    pid, ai = args
    name, _league, func, _params = ALGORITHMS[ai]
    D = len(PROBLEMS[pid]["names"]); max_fes = MAXFES_PER_DIM*D
    fn = lambda u: evaluate_unit(pid, u)[0]
    out = []
    for r in range(1, RUNS+1):
        seed = child_for(ai, int(pid[1])-1, r)
        rng = np.random.default_rng(seed)
        t0 = time.perf_counter()
        best, bx, curve = func(fn, rng, D, max_fes)
        dt = time.perf_counter()-t0
        cost, viol, _m = evaluate_unit(pid, bx)
        out.append(dict(best=float(best), feas=float(np.max(viol)) if len(viol) else 0.0,
                        x=np.asarray(bx, float), curve=np.asarray(curve, float), time=dt))
    print(f"{pid} {name}: median best = {np.median([o['best'] for o in out]):.4g}", flush=True)
    return pid, ai, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None); a = ap.parse_args()
    if a.quick:
        MAXFES_PER_DIM = 100
    tasks = [(pid, ai) for pid in ["E1", "E2", "E3", "E4", "E5"] for ai in range(len(ALGORITHMS))]
    if a.quick:
        tasks = tasks[:3]
    t0 = time.time()
    try:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
            results = list(ex.map(run_block, tasks))
    except Exception as e:  # pragma: no cover
        print("pool failed, serial:", e); results = [run_block(t) for t in tasks]
    _OUT_D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    if not os.path.isdir(_OUT_D):
        _OUT_D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "raw")
    dest = a.out or os.path.join(_OUT_D, "raw_results.pkl")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "wb") as fh:
        pickle.dump(dict(results=results, runs=RUNS, maxfes_per_dim=MAXFES_PER_DIM), fh)
    print(f"done in {time.time()-t0:.1f}s -> {dest}")
