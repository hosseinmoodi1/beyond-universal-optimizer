"""Analysis of raw_results.pkl: statistics, tables (LaTeX), figures.

All numbers in the revised manuscript are generated here from a single raw
file.  Definitions (identical everywhere):

- best/mean/std/median/worst: over the 30 final fitness values of each
  (problem, algorithm), fitness = f_nom + 1000 * sum(v_j^2).
- Per-problem rank: by MEDIAN final fitness, with a relative-tolerance
  tie rule: two medians whose relative difference is below 1e-4 share
  the average rank of their group (group = all medians within 1e-4
  relative to the group minimum). This choice is stated explicitly in
  the text; mean instead of median would let a few failed runs dominate.
- Friedman chi2 from the mean ranks above (k=13, N=5);
  Nemenyi CD = q_{0.05} * sqrt(k(k+1)/(6N)) with q from the studentized
  range table.  Pair separates iff |R_i - R_j| > CD in the CD diagram
  and in the text.
- Wilcoxon rank-sum (Mann-Whitney U) per problem between all pairs; only
  p-values passing Holm correction at 0.05 are reported as significant
  in the text, the full matrix is in the supplementary.
- A12(X,Y) = P(X < Y) + 0.5 P(X == Y) on the 30 final fitness values
  (lower is better).  Computed directly by pairwise comparison, so
  A12(X,Y) = 1 - A12(Y,X) by construction.
- AUC of convergence: trapezoidal integral of the median best-so-far
  curve over normalised budget u in [0,1], reported after normalisation
  per problem (divide by the value of the slowest algorithm) AND as the
  raw integral in the data file.
- Feasibility: a run is successful (tolerance) iff max violation
  <= 1e-3; a run is strictly feasible iff max violation == 0
  (<= 1e-12). Both success rates are reported (Table S2). Table S17
  designs use the strict rule v_j == 0.
- League summary: median of the per-algorithm medians inside each league
  for each problem (robust to a few failed runs, e.g. CMA-ES on E1/E5,
  which would dominate a league mean).
"""
import os, sys, pickle, csv
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from problems import PROBLEMS, evaluate_unit, unit_to_physical
from algorithms import ALGORITHMS

PID = ["E1", "E2", "E3", "E4", "E5"]
NAMES = [a[0] for a in ALGORITHMS]
LEAGUE = {a[0]: a[1] for a in ALGORITHMS}
VTOL = 1e-3
VTOL_STRICT = 1e-12

_RAW_CAND = [os.path.join(HERE, "..", "data", "raw_results.pkl"),
             os.path.join(HERE, "..", "results", "raw", "raw_results.pkl")]
_RAW_PATH = next(q for q in _RAW_CAND if os.path.exists(q))
with open(_RAW_PATH, "rb") as fh:
    RAW = pickle.load(fh)
res = {(pid, ai): out for pid, ai, out in RAW["results"]}

# per (problem, algorithm): array of 30 best, feasibility, time, curves
BEST, FEAS, FEAS_STRICT, TIME, CURVE = {}, {}, {}, {}, {}
for pid in PID:
    for ai, name in enumerate(NAMES):
        out = res[(pid, ai)]
        BEST[(pid, name)] = np.array([o["best"] for o in out])
        FEAS[(pid, name)] = np.array([o["feas"] <= VTOL for o in out])
        FEAS_STRICT[(pid, name)] = np.array([o["feas"] <= VTOL_STRICT for o in out])
        TIME[(pid, name)] = np.array([o["time"] for o in out])
        CURVE[(pid, name)] = np.array([o["curve"] for o in out])   # (30, 200)

def stats_row(a):
    return dict(best=a.min(), mean=a.mean(), std=a.std(ddof=1), median=np.median(a), worst=a.max())

# ------------------------------------------------------------------ ranks
def rank_with_tolerance(vals, rel=1e-4):
    """Rank 1 = smallest. Medians within relative tolerance `rel` of the
    group minimum share the average rank of the group."""
    vals = np.asarray(vals, float); order = np.argsort(vals); r = np.empty(len(vals))
    i = 0
    while i < len(vals):
        j = i
        base = vals[order[i]]
        denom = abs(base) if base != 0 else 1.0
        while j + 1 < len(vals) and abs(vals[order[j + 1]] - base) / denom <= rel:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r

MED = {(p, n): float(np.median(BEST[(p, n)])) for p in PID for n in NAMES}
RANK = {n: {} for n in NAMES}
for p in PID:
    r = rank_with_tolerance([MED[(p, n)] for n in NAMES])
    for n, v in zip(NAMES, r):
        RANK[n][p] = float(v)
MEANRANK = {n: float(np.mean([RANK[n][p] for p in PID])) for n in NAMES}

# ------------------------------------------------------------------ Friedman / Nemenyi
k, N = len(NAMES), len(PID)
R = np.array([MEANRANK[n] for n in NAMES])
chi2 = (12 * N / (k * (k + 1))) * float(np.sum(R**2)) - 3 * N * (k + 1)
p_chi = float(stats.chi2.sf(chi2, k - 1))
# Studentized range critical values q_alpha (infinite df), Demsar (2006) Table:
Q05 = {2:1.960,3:2.343,4:2.569,5:2.728,6:2.850,7:2.949,8:3.031,9:3.102,10:3.164,
       11:3.219,12:3.268,13:3.313,14:3.354,15:3.391,16:3.424,17:3.455,18:3.483,
       19:3.510,20:3.535}
CD = Q05[k] * np.sqrt(k * (k + 1) / (6 * N))

# ------------------------------------------------------------------ pairwise
def a12(x, y):
    c = 0.0
    for a in x:
        c += float(np.sum(a < y)) + 0.5 * float(np.sum(a == y))
    return c / (len(x) * len(y))

def holm(pvals):
    p = np.asarray(pvals, float); m = len(p); o = np.argsort(p); adj = np.empty(m)
    run = 0.0
    for i, idx in enumerate(o):
        run = max(run, (m - i) * p[idx]); adj[idx] = min(run, 1.0)
    return adj

PAIR = {}
for p in PID:
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    ps = [stats.mannwhitneyu(BEST[(p, NAMES[i])], BEST[(p, NAMES[j])],
                             alternative="two-sided").pvalue for i, j in pairs]
    adj = holm(ps)
    for (i, j), pv, av in zip(pairs, ps, adj):
        PAIR[(p, NAMES[i], NAMES[j])] = dict(p=float(pv), padj=float(av),
                                             a12=a12(BEST[(p, NAMES[i])], BEST[(p, NAMES[j])]))

# ------------------------------------------------------------------ AUC
def auc_med(pid, name):
    cur = np.median(CURVE[(pid, name)], axis=0)
    return float(np.trapezoid(cur, dx=1.0 / (len(cur) - 1)))

AUC = {(p, n): auc_med(p, n) for p in PID for n in NAMES}
AUC_N = {}
for p in PID:
    mx = max(AUC[(p, n)] for n in NAMES)
    for n in NAMES:
        AUC_N[(p, n)] = AUC[(p, n)] / mx if mx > 0 else 0.0

# ------------------------------------------------------------------ best designs
BESTDESIGN = {}
for p in PID:
    for n in NAMES:
        out = res[(p, NAMES.index(n))]
        bi = int(np.argmin([o["best"] for o in out]))
        u = out[bi]["x"]; x = unit_to_physical(PROBLEMS[p], u)
        c, v, m = evaluate_unit(p, u)
        BESTDESIGN[(p, n)] = dict(run=bi + 1, fit=float(c), feas=bool(np.max(v) <= VTOL_STRICT),
                                  x=x, metrics=m)

_TAB = os.path.join(HERE, "..", "tables")
OUT = _TAB if os.path.isdir(_TAB) else os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)
os.makedirs(os.path.join(HERE, "..", "figures"), exist_ok=True)
FIG = os.path.join(HERE, "..", "figures")
_DAT = os.path.join(HERE, "..", "data")
OUTD = _DAT if os.path.isdir(_DAT) else OUT

def fmt(v):
    if abs(v) >= 100:
        return f"{v:.4g}"
    return f"{v:.4f}"

summary = dict(names=NAMES, league=LEAGUE, meanrank=MEANRANK, rank=RANK, chi2=chi2,
               p=p_chi, CD=float(CD), k=k, N=N,
               median=MED, auc=AUC, auc_norm=AUC_N)
with open(os.path.join(OUTD, "summary_stats.pkl"), "wb") as fh:
    pickle.dump(summary, fh)

# ------------------------------------------------------------------ CSVs (Tables S2-S6 data)
with open(os.path.join(OUTD, "table_S2_S6.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["problem", "algorithm", "league", "best", "mean", "std", "median", "worst",
                "success_rate", "success_rate_strict", "mean_time_s"])
    for p in PID:
        for n in NAMES:
            s = stats_row(BEST[(p, n)])
            w.writerow([p, n, LEAGUE[n], s["best"], s["mean"], s["std"], s["median"], s["worst"],
                        float(np.mean(FEAS[(p, n)])), float(np.mean(FEAS_STRICT[(p, n)])), float(np.mean(TIME[(p, n)]))])

# ------------------------------------------------------------------ LaTeX fragments
def esc(s):
    return s.replace("%", r"\%").replace("_", r"\_")

lines = []
lines.append("% === auto-generated by analysis.py; do not edit ===")
lines.append(f"\\newcommand{{\\FriedmanChi}}{{{chi2:.2f}}}")
lines.append(f"\\newcommand{{\\FriedmanP}}{{{p_chi:.3g}}}")
lines.append(f"\\newcommand{{\\NemenyiCD}}{{{CD:.3f}}}")
for n in NAMES:
    lines.append(f"\\newcommand{{\\MeanRank{esc(n).replace('-','')}}}{{{MEANRANK[n]:.2f}}}")
with open(os.path.join(OUT, "macros.tex"), "w") as fh:
    fh.write("\n".join(lines) + "\n")

with open(os.path.join(OUT, "tables_ranking.tex"), "w") as fh:
    fh.write("\\begin{tabular}{lccccc c}\n\\toprule\n\\textbf{Algorithm} & $E_1$ & $E_2$ & $E_3$ & $E_4$ & $E_5$ & \\textbf{Avg rank}\\\\\n\\midrule\n")
    for n in sorted(NAMES, key=lambda x: MEANRANK[x]):
        fh.write(f"{esc(n)} & " + " & ".join(f"{RANK[n][p]:.1f}" for p in PID) +
                 f" & \\best{{{MEANRANK[n]:.2f}}}\\\\\n" if n == min(NAMES, key=lambda x: MEANRANK[x]) else
                 f"{esc(n)} & " + " & ".join(f"{RANK[n][p]:.1f}" for p in PID) +
                 f" & {MEANRANK[n]:.2f}\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

with open(os.path.join(OUT, "tables_main_results.tex"), "w") as fh:
    fh.write("\\begin{longtable}{@{}llccccccc@{}}\n\\toprule\n\\textbf{Problem} & \\textbf{Algorithm} & \\textbf{Best} & \\textbf{Mean} & \\textbf{Std} & \\textbf{Median} & \\textbf{Worst} & \\textbf{Succ. (tol)} & \\textbf{Succ. (strict)} \\\\\n\\midrule\n\\endfirsthead\n\\toprule\n\\textbf{Problem} & \\textbf{Algorithm} & \\textbf{Best} & \\textbf{Mean} & \\textbf{Std} & \\textbf{Median} & \\textbf{Worst} & \\textbf{Succ. (tol)} & \\textbf{Succ. (strict)} \\\\\n\\midrule\n\\endhead\n\\bottomrule\n\\endfoot\n")
    for p in PID:
        rows = sorted(NAMES, key=lambda n: MED[(p, n)])
        for idx, n in enumerate(rows):
            s = stats_row(BEST[(p, n)])
            b = (lambda v: f"\\best{{{v}}}") if idx == 0 else (lambda v: v)
            fh.write(f"{p if idx == 0 else ''} & {esc(n)} & {b(fmt(s['best']))} & {fmt(s['mean'])} & {fmt(s['std'])} & {fmt(s['median'])} & {fmt(s['worst'])} & {np.mean(FEAS[(p, n)]):.2f} & {np.mean(FEAS_STRICT[(p, n)]):.2f}\\\\\n")
        fh.write("\\midrule\n")
    fh.write("\\end{longtable}\n")

with open(os.path.join(OUT, "tables_auc.tex"), "w") as fh:
    fh.write("\\begin{tabular}{lccccc}\n\\toprule\n\\textbf{Algorithm} & $E_1$ & $E_2$ & $E_3$ & $E_4$ & $E_5$\\\\\n\\midrule\n")
    for n in NAMES:
        fh.write(f"{esc(n)} & " + " & ".join(f"{AUC_N[(p, n)]:.3f}" for p in PID) + "\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

with open(os.path.join(OUT, "tables_league.tex"), "w") as fh:
    fh.write("\\small\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n\\textbf{League} & $E_1$ & $E_2$ & $E_3$ & $E_4$ & $E_5$\\\\\n\\midrule\n")
    for lg in ["Metaphor-based", "Math-based", "Classic"]:
        cells = []
        for p in PID:
            ms = [np.median(BEST[(p, n)]) for n in NAMES if LEAGUE[n] == lg]
            cells.append(fmt(float(np.median(ms))))
        fh.write(f"{lg} (median of medians) & " + " & ".join(cells) + "\\\\\n")
    fh.write("\\midrule\n\\textbf{Best league} & ")
    cells = []
    for p in PID:
        vals = {lg: float(np.median([np.median(BEST[(p, n)]) for n in NAMES if LEAGUE[n] == lg]))
                for lg in ["Metaphor-based", "Math-based", "Classic"]}
        cells.append(min(vals, key=vals.get).replace("-based", ""))
    fh.write(" & ".join(cells) + "\\\\\n\\bottomrule\n\\end{tabular}\n")

# best-design tables (Table S17 successor): best FEASIBLE, finite design per problem
UNITS = {
    "E1": ["um", "um", "um", "um", "um", "um", "um", "um",
           "nm", "nm", "nm", "nm", "nm", "nm", "nm", "nm", "uA", "pF", "V", "V"],
    "E2": ["nm", "nm", "nm", "nm", "nm", "nm"],
    "E3": ["um", "um", "nH", "uA", "fF", "fF", "Ohm", "--"],
    "E4": ["fin", "fin", "fin", "nm", "nm", "nm"],
    "E5": ["um", "um", "nH", "nH", "nH", "pF", "pF", "kOhm", "mA", "V", "pF", "Ohm", "nH", "fF"],
}
SCALE = {
    "E1": [1e6]*8 + [1e9]*8 + [1e6, 1e12, 1, 1],
    "E2": [1e9]*6,
    "E3": [1e6, 1e6, 1e9, 1e6, 1e15, 1e15, 1, 1],
    "E4": [1, 1, 1, 1e9, 1e9, 1e9],
    "E5": [1e6, 1e6, 1e9, 1e9, 1e9, 1e12, 1e12, 1e-3, 1e3, 1, 1e12, 1, 1e9, 1e15],
}


def disp(pid, name, val, scale):
    return (esc(name), val * scale)


with open(os.path.join(OUT, "tables_best_designs.tex"), "w") as fh:
    for p in PID:
        prob = PROBLEMS[p]
        # search all runs of all algorithms: feasible (max viol <= VTOL) and finite x
        best_cand = None
        for n_ in NAMES:
            out_ = res[(p, NAMES.index(n_))]
            for ri, o_ in enumerate(out_):
                if o_["feas"] <= VTOL_STRICT and np.all(np.isfinite(o_["x"])):
                    if best_cand is None or o_["best"] < best_cand[0]["best"]:
                        best_cand = (o_, n_, ri + 1)
        if best_cand is None:
            fh.write(f"\\textbf{{{p} ({prob['title']})}} --- no feasible design found in 390 runs.\\\\\n\n")
            continue
        o_, cand, run_ = best_cand
        u_ = o_["x"]; x_ = unit_to_physical(prob, u_)
        c_, v_, m_ = evaluate_unit(p, u_)
        bd = dict(run=run_, fit=float(c_), feas=bool(np.max(v_) <= VTOL_STRICT), x=x_, metrics=m_)
        title_line = "\\textbf{" + p + " (" + prob["title"] + ")} --- best feasible: " + esc(cand) \
            + (" (run %d, fitness %.4f, feasible: %s)." % (bd["run"], bd["fit"], str(bd["feas"]).lower()))
        fh.write(title_line + "\\\\\n")
        fh.write("\\begin{longtable}{@{}lll@{}}\n\\toprule\n\\textbf{Variable} & \\textbf{Range} & \\textbf{Best value}\\\\\n\\midrule\n\\endfirsthead\n\\toprule\n\\textbf{Variable} & \\textbf{Range} & \\textbf{Best value}\\\\\n\\midrule\n\\endhead\n\\bottomrule\n\\endfoot\n")
        for vi, (nm_, val_) in enumerate(zip(prob["names"], bd["x"])):
            if p == "E4" and vi < 3:
                val_ = float(np.clip(np.round(val_), 1, 10))  # model rounds fins to integers
            lb, ub, sc, un = prob["lb"][vi], prob["ub"][vi], SCALE[p][vi], UNITS[p][vi]
            fh.write(f"{esc(nm_)} & [{lb*sc:.3g}, {ub*sc:.3g}] {un} & {val_*sc:.4g} {un} \\\\\n")
        fh.write("\\midrule\n\\multicolumn{3}{@{}p{15cm}@{}}{\\textbf{Fixed conditions:} ")
        fh.write(", ".join(f"{esc(k)} $= {v:g}$" for k, v in prob["fixed"].items()))
        fh.write("}\\\\\n\\midrule\n\\multicolumn{3}{@{}p{15cm}@{}}{\\textbf{Metrics:} ")
        fh.write(", ".join(f"{esc(k)} $= {v:.3g}$" for k, v in bd["metrics"].items()))
        fh.write("}\\\\\n\\end{longtable}\n\n")

# AUC of excess over best-known value (S8c)
BESTKNOWN = {p: float(np.min([BEST[(p, n)].min() for n in NAMES])) for p in PID}
AUC_EXCESS = {}
for p in PID:
    for n in NAMES:
        cur = np.median(CURVE[(p, n)], axis=0) - BESTKNOWN[p]
        AUC_EXCESS[(p, n)] = float(np.trapezoid(np.maximum(cur, 0.0), dx=1.0 / (len(cur) - 1)))
with open(os.path.join(OUT, "tables_auc_excess.tex"), "w") as fh:
    fh.write("\\begin{tabular}{lccccc}\n\\toprule\n\\textbf{Algorithm} & $E_1$ & $E_2$ & $E_3$ & $E_4$ & $E_5$\\\\\n\\midrule\n")
    for n in NAMES:
        fh.write(f"{esc(n)} & " + " & ".join(f"{AUC_EXCESS[(p, n)]:.4f}" for p in PID) + "\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

# AUC raw + normalised tables (S8 / S8b)
with open(os.path.join(OUT, "tables_auc_raw.tex"), "w") as fh:
    fh.write("\\begin{tabular}{lccccc}\n\\toprule\n\\textbf{Algorithm} & $E_1$ & $E_2$ & $E_3$ & $E_4$ & $E_5$\\\\\n\\midrule\n")
    for n in NAMES:
        fh.write(f"{esc(n)} & " + " & ".join(f"{AUC[(p, n)]:.3f}" for p in PID) + "\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
TABNO = {"E1": "S10", "E2": "S11", "E3": "S12", "E4": "S13", "E5": "S14"}
with open(os.path.join(OUT, "tables_a12.tex"), "w", encoding="utf-8") as fh:
    for p in PID:
        fh.write("\\begin{table}[H]\n\\centering\n")
        fh.write("\\caption{\\textbf{Supplementary Table " + TABNO[p] + ":} Vargha--Delaney $A_{12}$ effect-size matrix for " + p + ". Entry $(X,Y)$ is $A_{12}(X,Y)=P(X\\text{ beats }Y)$ on the 30 final fitness values (lower fitness wins). Effect-size thresholds (S7 legend): large $>0.71$, medium $>0.64$, small $>0.56$.}\n")
        fh.write("\\label{tab:" + TABNO[p] + "_a12_" + p + "}\n\\small\\setlength{\\tabcolsep}{2.5pt}\n")
        fh.write("\\begin{tabular}{l" + "c" * k + "}\n\\toprule\n & " + " & ".join(esc(n) for n in NAMES) + "\\\\\n\\midrule\n")
        for i, n1 in enumerate(NAMES):
            cells = []
            for j, n2 in enumerate(NAMES):
                if i == j:
                    cells.append("--")
                else:
                    a, b = (n1, n2) if i < j else (n2, n1)
                    v = PAIR[(p, a, b)]["a12"] if n1 == a else 1.0 - PAIR[(p, a, b)]["a12"]
                    cells.append(f"{v:.2f}")
            fh.write(f"{esc(n1)} & " + " & ".join(cells) + "\\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")

# Holm-adjusted p-value matrices (Tables S10b-S14b)
with open(os.path.join(OUT, "tables_holm.tex"), "w", encoding="utf-8") as fh:
    for p in PID:
        fh.write("\\begin{table}[H]\n\\centering\n")
        fh.write("\\caption{\\textbf{Supplementary Table " + TABNO[p] + "b:} Holm-adjusted Wilcoxon rank-sum $p$-values for " + p + " (78 pairs per problem; bold $p<0.05$).}\n")
        fh.write("\\label{tab:" + TABNO[p] + "b_holm_" + p + "}\n\\footnotesize\\setlength{\\tabcolsep}{2pt}\n")
        fh.write("\\begin{tabular}{l" + "c" * k + "}\n\\toprule\n & " + " & ".join(esc(n) for n in NAMES) + "\\\\\n\\midrule\n")
        for i, n1 in enumerate(NAMES):
            cells = []
            for j, n2 in enumerate(NAMES):
                if i == j:
                    cells.append("1.00")
                else:
                    a, b = (n1, n2) if i < j else (n2, n1)
                    v = PAIR[(p, a, b)]["padj"]
                    s = f"{v:.3f}" if v >= 0.001 else "<.001"
                    cells.append(f"\\best{{{s}}}" if v < 0.05 else s)
            fh.write(f"{esc(n1)} & " + " & ".join(cells) + "\\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")

# Wilcoxon significant pairs (Holm) per problem - text file for manuscript wording
with open(os.path.join(OUTD, "wilcoxon_significant.txt"), "w") as fh:
    for p in PID:
        sig = [(a, b, d["padj"]) for (pp, a, b), d in PAIR.items() if pp == p and d["padj"] < 0.05]
        fh.write(f"{p}: {len(sig)} of {k*(k-1)//2} pairs significant after Holm\n")
        for a, b, pv in sorted(sig, key=lambda t: t[2]):
            fh.write(f"   {a} vs {b}: p_Holm={pv:.3g} A12({a},{b})={PAIR[(p,a,b)]['a12']:.2f}\n")

# ------------------------------------------------------------------ figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LEAGUE_COLOR = {"Metaphor-based": "#c0392b", "Math-based": "#2471a3", "Classic": "#229954"}
order_rank = sorted(NAMES, key=lambda n: MEANRANK[n])

# CD diagram
fig, ax = plt.subplots(figsize=(8.5, 3.4))
y = np.arange(k)[::-1]
for yi, n in zip(y, order_rank):
    ax.errorbar(MEANRANK[n], yi, xerr=CD, fmt="o", capsize=4,
                color=LEAGUE_COLOR[LEAGUE[n]], ecolor="#888888", markersize=7)
    ax.text(MEANRANK[n] + 0.15, yi + 0.22, f"{n} ({MEANRANK[n]:.2f})", fontsize=8)
ax.set_yticks([])
ax.set_xlabel("Average rank across E1-E5 (lower = better); whiskers span $\\pm$CD (Nemenyi, $\\alpha$=0.05)")
ax.set_title(f"CD diagram (k={k}, N={N}, CD={CD:.3f}) --- overlap with the best means 'not significantly different'")
ax.set_xlim(0.5, k + 1.0)
ax.grid(axis="x", alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "CD_Diagram.png"), dpi=200); plt.close(fig)

# radar: league-mean normalised criteria (accuracy = median fitness rank, reliability =
# success rate, stability = 1/(1+CV), convergence = 1 - AUCn, overall = mean rank inverted)
crit = {}
for lg in ["Metaphor-based", "Math-based", "Classic"]:
    ns = [n for n in NAMES if LEAGUE[n] == lg]
    acc = np.mean([1 - (MEANRANK[n] - 1) / (k - 1) for n in ns])
    rel = np.mean([np.mean(FEAS[(p, n)]) for p in PID for n in ns])
    stab = np.mean([1 / (1 + np.std(BEST[(p, n)], ddof=1) / max(abs(np.mean(BEST[(p, n)])), 1e-12))
                    for p in PID for n in ns])
    conv = np.mean([1 - AUC_N[(p, n)] for p in PID for n in ns])
    crit[lg] = [acc, rel, stab, conv, acc]
labels = ["Accuracy\n(mean-rank based)", "Reliability\n(success rate)", "Stability\n(1/(1+CV))",
          "Conv. speed\n(1-AUCn)", "Overall\n(mean-rank based)"]
ang = np.linspace(0, 2 * np.pi, 5, endpoint=False)
fig, ax = plt.subplots(figsize=(6.2, 6.2), subplot_kw=dict(polar=True))
for lg, vals in crit.items():
    v = vals + vals[:1]
    ax.plot(np.append(ang, ang[0]), v, label=lg, color=LEAGUE_COLOR[lg])
    ax.fill(np.append(ang, ang[0]), v, alpha=0.15, color=LEAGUE_COLOR[lg])
ax.set_xticks(ang); ax.set_xticklabels(labels, fontsize=11)
ax.tick_params(axis="y", labelsize=8)
ax.set_title("League profiles across five criteria", fontsize=12, pad=16)
ax.legend(loc="upper right", bbox_to_anchor=(1.30, 1.12), fontsize=9); ax.set_ylim(0, 1.02)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "Radar_Chart.png"), dpi=220); plt.close(fig)

# convergence + boxplot per problem (combined panels)
for idx, p in enumerate(PID, 1):
    D = len(PROBLEMS[p]["names"]); maxfes = 1000 * D
    xs = np.linspace(0, maxfes, 200)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for n in NAMES:
        cur = CURVE[(p, n)]
        med = np.median(cur, axis=0)
        axes[0].plot(xs, med, color=LEAGUE_COLOR[LEAGUE[n]], alpha=0.85, lw=1.4, label=n)
        axes[0].fill_between(xs, np.percentile(cur, 25, axis=0), np.percentile(cur, 75, axis=0),
                             color=LEAGUE_COLOR[LEAGUE[n]], alpha=0.12)
    axes[0].set_yscale("log"); axes[0].set_xlabel("Function evaluations")
    axes[0].set_ylabel("Best-so-far fitness (median over 30 runs)")
    axes[0].set_title(f"{p}: convergence (IQR shading)"); axes[0].legend(fontsize=7, ncol=2)
    axes[0].grid(alpha=0.3, which="both")
    data = [BEST[(p, n)] for n in NAMES]
    bp = axes[1].boxplot(data, patch_artist=True, tick_labels=NAMES, vert=False)
    for patch, n in zip(bp["boxes"], NAMES):
        patch.set_facecolor(LEAGUE_COLOR[LEAGUE[n]]); patch.set_alpha(0.55)
    axes[1].set_xlabel("Final fitness over 30 runs (log scale)")
    axes[1].set_xscale("log"); axes[1].set_title(f"{p}: final-fitness distribution")
    axes[1].grid(alpha=0.3, which="both", axis="x")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"Convergence_Box_P{idx}.png"), dpi=200); plt.close(fig)

# AUC + ranking heatmaps
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
M = np.array([[AUC_N[(p, n)] for p in PID] for n in NAMES])
im = axes[0].imshow(M, cmap="viridis_r", vmin=0, vmax=1, aspect="auto")
axes[0].set_xticks(range(5)); axes[0].set_xticklabels(PID)
axes[0].set_yticks(range(k)); axes[0].set_yticklabels(NAMES, fontsize=8)
axes[0].set_title("Normalised AUC of convergence (0 = fastest)")
for i in range(k):
    for j in range(5):
        axes[0].text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                     color="white" if M[i, j] > 0.5 else "black")
fig.colorbar(im, ax=axes[0], shrink=0.85)
M2 = np.array([[RANK[n][p] for p in PID] for n in order_rank]) \
    if False else np.array([[RANK[n][p] for p in PID] for n in NAMES])
im2 = axes[1].imshow(M2, cmap="RdYlGn_r", vmin=1, vmax=k, aspect="auto")
axes[1].set_xticks(range(5)); axes[1].set_xticklabels(PID)
axes[1].set_yticks(range(k)); axes[1].set_yticklabels(NAMES, fontsize=8)
axes[1].set_title("Rank by median fitness (1 = best)")
for i in range(k):
    for j in range(5):
        axes[1].text(j, i, f"{M2[i, j]:.0f}", ha="center", va="center", fontsize=8)
fig.colorbar(im2, ax=axes[1], shrink=0.85)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "Heatmaps.png"), dpi=200); plt.close(fig)

# performance profile: P(ratio <= tau) on median fitness per problem
fig, ax = plt.subplots(figsize=(7.5, 4.5))
taus = np.linspace(1.0, 3.0, 200)
for n in order_rank:
    ratios = []
    for p in PID:
        bestmed = min(MED[(p, m)] for m in NAMES)
        ratios.append(MED[(p, n)] / bestmed if bestmed > 0 else 1.0)
    perf = [np.mean(np.array(ratios) <= t) for t in taus]
    ax.plot(taus, perf, label=f"{n} ({MEANRANK[n]:.2f})", color=LEAGUE_COLOR[LEAGUE[n]])
ax.set_xlabel("Performance ratio $\\tau$ (median fitness / best median fitness, per problem)")
ax.set_ylabel("Fraction of problems (of 5)")
ax.set_title("Performance profiles (Dolan-More, on per-problem medians)")
ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "Performance_Profiles.png"), dpi=200); plt.close(fig)

print(f"chi2={chi2:.3f} p={p_chi:.4g} CD={CD:.4f} k={k} N={N} max possible chi2={N*(k-1)}")
for n in order_rank:
    print(f"  {n:8s} {LEAGUE[n]:15s} meanrank={MEANRANK[n]:.2f} ranks={[RANK[n][p] for p in PID]}")
for p in PID:
    top = min(NAMES, key=lambda n: MED[(p, n)])
    print(f"{p}: best median {top}={MED[(p, top)]:.4g}; success rates:",
          {n: round(float(np.mean(FEAS[(p, n)])), 2) for n in NAMES})
print("figures ->", FIG)
print("tables/macros ->", OUT)
