# Beyond the Universal Optimizer

**Beyond the Universal Optimizer: Search Mechanism, Not League, Predicts Performance in Electronic Design Automation Benchmarks**

This repository contains the full source, data, code, and compiled PDFs for the revised manuscript and its supplementary material.

Author and maintainer: Hossein Moodi (GitHub: `hosseinmoodi1`).

## What is in this repository

| Path | Contents |
| --- | --- |
| `REVISED_Main.tex` / `.pdf` | Main manuscript (LaTeX source and compiled PDF, 22 pages) |
| `REVISED_Supplementary.tex` / `.pdf` | Supplementary material (LaTeX source and compiled PDF, 28 pages) |
| `REVISED_Main_FA.tex` / `.pdf` | Persian (Farsi) translation of the main manuscript |
| `Response_to_Reviewer_A.tex` / `.pdf` | Point-by-point response to Reviewer A |
| `tables/` | LaTeX table fragments included by the supplement |
| `code/` | Python code that regenerates every table and figure |
| `data/raw_results.pkl` | Raw results of all 1950 runs (13 algorithms x 5 problems x 30 runs) |
| `data/*.csv` | Machine-readable summaries and the sensitivity study |
| `figures/` | All figures used in the manuscript |
| `Supplementary_Package.zip` | Bundled copy of code, data, figures, tables, and both sources |

## Method in one paragraph

Thirteen metaheuristic algorithms in three leagues (Metaphor-based, Math-based, Classic) are benchmarked on five analog and mixed-signal circuit sizing problems. All models are closed-form analytical models at fixed operating conditions; no SPICE simulation is run. Each algorithm runs 30 times per problem with a budget of 1000 x D function evaluations and a single penalty coefficient of 1000. The main result is that, in this testbed, the search mechanism predicts performance more closely than the league label: DE and L-SHADE tie for the best mean rank (2.20), followed by PSO (2.50), while CMA-ES and MPA are separated from the leaders by the Nemenyi test. A sensitivity study shows the leading group is stable in composition across budget and population changes, and that the ranking at 1000 x D is largely a convergence-speed effect.

## Key results

- Friedman chi-square = 47.20 (p ~ 4.3e-6); Iman-Davenport F = 14.75 with (12, 48) df (p ~ 1.0e-12).
- Nemenyi CD = 8.160; exactly seven pairs are separated: CMA-ES vs DE, L-SHADE, PSO, and AOA; and MPA vs DE, L-SHADE, and PSO. WOA is not separated from any leader.
- Mean ranks: DE 2.20, L-SHADE 2.20, PSO 2.50, AOA 4.50, SA 5.70, SMA 6.10, HHO 7.60, GWO 8.80, GBO 8.80, GA 9.20, WOA 9.60, MPA 11.00, CMA-ES 12.80.
- Strictly feasible best designs exist for every problem (see Table S17 in the supplement).

## How to reproduce

Requirements: Python 3.14, NumPy 2.4, SciPy 1.18.

1. Run the experiments (writes `data/raw_results.pkl`; about 20 minutes in parallel):

   ```
   python code/run_experiments.py
   ```

2. Regenerate all tables, macros, and figures from the raw data:

   ```
   python code/analysis.py
   ```

3. Run the budget/population sensitivity study (writes `data/sensitivity_all.csv`):

   ```
   python code/sensitivity_all.py
   ```

Seeds: the main runs use `SeedSequence(20240901).spawn(1950)`; the sensitivity study uses `SeedSequence(20250101).spawn(1950)`. The budget is `MaxFEs = 1000 x D`, the penalty coefficient is 1000, and there are 30 runs per problem.

## Compiling the LaTeX

From the repository root:

```
xelatex REVISED_Main.tex
xelatex REVISED_Supplementary.tex
xelatex REVISED_Main_FA.tex
```

Run each twice so references and the table of contents settle. The supplementary includes the table fragments from `tables/`.

## Notes and limitations

- All models are closed-form analytical models; there is no SPICE or ngspice simulation in this work, and runtimes are pure evaluation time.
- Several best designs sit on the variable bounds, and all algorithms clip to the unit cube. A shifted-range or reflection control was not run, so part of the mechanism association could be a bound-handling effect. This is stated as a limitation in the paper.
- E5 is a stress test, not a validated hardware design case; its metrics are not validated against measurements.
- The paper uses medians rather than means because a few failed runs would otherwise dominate the mean. Ties use a 1e-4 relative tolerance.
- The Persian translation is a translation, not a sentence-by-sentence mirror of the English; a few phrasings differ.

## License

MIT License, matching the license used in the author's other repositories.
