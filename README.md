# Beyond the Universal Optimizer

Code, data and documents for:

**Beyond the Universal Optimizer: Does the Search Mechanism Matter More
Than the League Label in Electronic Design Automation Benchmarks?**

Hossein Moodi, Seyyed Mohammad Razavi, Esmaeil Hadavandi

## What is in this repository

| Path | Contents |
| --- | --- |
| `code/` | Python code: `run_experiments.py` runs the main experiments; `analysis.py` regenerates the main tables, macros and figures from `data/raw_results.pkl`; `sensitivity_all.py` runs the budget/population sensitivity study and writes `data/sensitivity_all.csv` and `tables/tables_sensitivity.tex` |
| `data/raw_results.pkl` | Raw results of all 1950 runs (13 algorithms x 5 problems x 30 runs) |
| `data/*.csv` | Machine-readable summaries and the sensitivity study |
| `figures/` | All figures used in the manuscript |
| `tables/` | LaTeX table fragments used by the supplementary material |
| `REVISED_Main.tex` / `.pdf` | Revised main manuscript (English) |
| `REVISED_Supplementary.tex` / `.pdf` | Supplementary material |
| `Response_to_Reviewer_A.tex` / `.pdf` | Point-by-point response to Reviewer A |
| `Editor_Cover_Letter.tex` / `.pdf` | Cover letter to the editor summarizing the changes |
| `README.md` | This file |

## Companion repository

The Karma-Dharma Optimizer (KDO) is a related project from the same group:

- Paper: *A memory-adaptive Karma-Dharma optimizer for global optimization and
  VLSI design*, Scientific Reports **16**, 35014 (2026),
  https://doi.org/10.1038/s41598-026-74031-3
- MATLAB code: https://github.com/hosseinmoodi1/KDO-Optimizer

This repository is the EDA benchmark study. It uses the KDO paper as a reference
for the optimizer family and the VLSI case studies. The two repositories are
separate: this one holds the benchmark results, the analysis code, the revised
manuscript and the response to the reviewer; KDO-Optimizer holds the optimizer
implementation and its own benchmarks.

## Method in one paragraph

Thirteen metaheuristic algorithms in three leagues (Metaphor-based, Math-based,
Classic) are benchmarked on five analog and mixed-signal circuit sizing problems.
All models are closed-form analytical models at fixed operating conditions; no
circuit simulator is run. Each algorithm runs 30 times per problem with a budget
of 1000 x D function evaluations and a single penalty coefficient of 1000. The
main result is an observational association in this testbed: the search
mechanism tracks performance more closely than the league label. DE and L-SHADE
tie for the best mean rank (2.20), followed by PSO (2.50), while CMA-ES and MPA
are separated from the leaders by the Nemenyi test. A sensitivity study finds
DE, L-SHADE and PSO leading at both budgets at the base population, while some
mid-table algorithms catch up at a larger budget; at population 100, L-SHADE
and PSO remain at the optimum and DE is only slightly behind on E1
(0.2922 vs 0.2911). The ranking at 1000 x D is therefore partly a
convergence-speed effect.

## Key results

- Friedman chi-square = 47.20 (p ~ 4.3e-6); Iman-Davenport F = 14.75 with (12, 48) df (p ~ 3.0e-12).
- Nemenyi CD = 8.160; exactly seven pairs are separated: CMA-ES vs DE, L-SHADE, PSO, and AOA; and MPA vs DE, L-SHADE, and PSO. WOA is not separated from any leader.
- Mean ranks: DE 2.20, L-SHADE 2.20, PSO 2.50, AOA 4.50, SA 5.70, SMA 6.10, HHO 7.60, GWO 8.80, GBO 8.80, GA 9.20, WOA 9.60, MPA 11.00, CMA-ES 12.80.
- Strictly feasible best designs exist for every problem (see Table S17 in the supplement).

## How to reproduce

Requirements: Python 3.14, NumPy 2.4, SciPy 1.18.

1. Run the experiments (writes `data/raw_results.pkl`; about 20 minutes in parallel):

   ```
   python code/run_experiments.py
   ```

2. Regenerate the main tables, macros and figures from the raw data:

   ```
   python code/analysis.py
   ```

3. Run the budget/population sensitivity study (writes `data/sensitivity_all.csv` and `tables/tables_sensitivity.tex`):

   ```
   python code/sensitivity_all.py
   ```

Seeds: the main runs use `SeedSequence(20240901).spawn(1950)`; the sensitivity
study uses `SeedSequence(20250101).spawn(1560)` (13 algorithms x 5 problems x 3 cells x 8 runs). The budget is
`MaxFEs = 1000 x D`, the penalty coefficient is 1000, and there are 30 runs per problem.

## Notes and limitations

- All models are closed-form analytical models; no circuit simulator is used in this work, and runtimes are pure evaluation time.
- Several best designs sit on the variable bounds, and all algorithms clip to the unit cube. A shifted-range or reflection control was not run, so part of the mechanism association could be a bound-handling effect. This is stated as a limitation in the paper.
- E5 is a stress test, not a validated hardware design case; its metrics are not validated against measurements.
- The paper uses medians rather than means because a few failed runs would otherwise dominate the mean. Ties use a 1e-4 relative tolerance.

## License

MIT License.
