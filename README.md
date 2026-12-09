**Replication package**

# The Choice of Probability Distance in Benchmark Portfolio Optimization

Dominic Owusu Abeyie [![ORCID](https://info.orcid.org/wp-content/uploads/2019/11/orcid_16x16.png)](https://orcid.org/0009-0007-9335-4543),
Gabriel Asare Okyere [![ORCID](https://info.orcid.org/wp-content/uploads/2019/11/orcid_16x16.png)](https://orcid.org/0000-0001-6945-667X),
Collins Abaitey [![ORCID](https://info.orcid.org/wp-content/uploads/2019/11/orcid_16x16.png)](https://orcid.org/0009-0003-1346-6790),
and Lawrence Ebow Koomson [![ORCID](https://info.orcid.org/wp-content/uploads/2019/11/orcid_16x16.png)](https://orcid.org/0009-0008-2131-4590)

This repository contains the Python implementation, data access instructions, numerical results, and figure scripts for the manuscript and its Online Appendix. The analysis compares the Wasserstein distances W2 and W3, weighted W2, and the adaptive distance.

## Requirements

The package was tested with Python 3.13.5. Install the dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

In VS Code, select the environment as the Python interpreter before running the commands below.

## Replication

To regenerate the numerical tables and figures from the archived results:

```bash
python reproduce.py
```

To rerun the numerical experiments from the model parameters and historical data, then regenerate the tables and figures:

```bash
python reproduce.py --mode recompute
```

The first command uses the archived numerical results and performs the analytical table calculations. The second executes the analytical checks, one-factor experiments, SIR–CEV simulations, robustness checks, and rolling historical analysis. The saved-results mode requires no data download. The recomputation mode requires the historical inputs described in `data/README.md`. Outputs are written to `output/saved/` or `output/recomputed/`, respectively. Each contains `tables/` and `figures/plots/`. The archived results in `results/` are not overwritten.

Individual tasks can also be run, for example:

```bash
python reproduce.py --task figures
python reproduce.py --task tables
python reproduce.py --mode recompute --task one-factor
python reproduce.py --mode recompute --task sir-cev
python reproduce.py --mode recompute --task historical
```

For a complete fresh replication, use `--mode recompute` without a task. The `robustness` task requires the completed `sir-cev` task, and recomputed tables and figures require the relevant numerical outputs. The historical analysis and full simulations take longer than regeneration from saved results.

## Repository structure

| Directory or file | Contents |
|---|---|
| `code/analytical/` | Analytical examples, numerical certificates, and convergence checks |
| `code/one_factor/` | One-factor market experiments and sensitivity analysis |
| `code/sir_cev/` | SIR–CEV simulation, distance optimization, and robustness analysis |
| `code/historical/` | Rolling historical portfolio optimization and diagnostics |
| `code/figures/` | Plotting scripts, named by the final manuscript figure numbers |
| `data/` | Input sources, vintage and SHA-256 checksums |
| `results/` | Archived numerical outputs, figure inputs, and final manuscript figure PDFs |
| `reproduce.py` | Replication entry point |
| `code_support.py` | Table assembly and figure-input construction |

## Correspondence with the paper

| Analysis | Main paper | Online Appendix |
|---|---|---|
| Distance geometry and analytical verification | Sections 3–4, Figure 1 | Appendix C, Tables C.1–C.2, Figures C.1–C.4 |
| One-factor market | Section 5.1, Table 1, Figure 2 | Appendix D.1, Tables D.1–D.4, Figures D.1–D.2 |
| SIR–CEV market | Section 5.2, Table 2, Figure 3 | Appendix D.2, Tables D.5–D.6, Figures D.3–D.7 |
| Historical US portfolios | Section 5.3, Tables 3–4, Figure 4 | Appendix D.3, Tables D.7–D.8, Figures D.8–D.9 |

Figure D.7 compares the one-factor and SIR–CEV markets. The analytical geometry figures illustrate the specified perturbation slices. Appendices A and B contain proofs and theoretical examples; Table E.1 summarizes financial guidance and is not a numerical output.

## Data

Historical monthly returns are from the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). The inputs are:

- [Fama/French 3 Factors](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip)
- [10 Industry Portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/10_Industry_Portfolios_CSV.zip)
- [6 Portfolios Formed on Size and Book-to-Market](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/6_Portfolios_2x3_CSV.zip)

The original snapshots contain 1,203 monthly observations from July 1926 to September 2026. The evaluation covers January 2000 to September 2026, with 120-month and 60-month estimation windows. Exact input checksums are recorded in `data/checksums.sha256`. The source library may revise its historical data, so newly downloaded files need not reproduce the frozen sample exactly. The raw ZIP files and monthly backtest files containing the source benchmark return series are not redistributed. Download the inputs from the source library and place them in `data/` as described in `data/README.md`. The recomputation checks the input hashes before running. If the original vintage is unavailable, `--allow-revised-data` permits an explicitly identified replication using updated inputs, restricted to the original study period.

## Simulation and numerical precision

The SIR–CEV simulation uses 50,000 paths, 300 time steps, and seed 20261109. Alternate-seed diagnostics use 40,000 paths. The historical analysis uses quarterly rebalancing. Model parameters and optimization settings are recorded in the corresponding scripts and archived metadata.

The SIR–CEV implementation reproduces selected results from Pesenti and Jaimungal (2023) and extends their market model to the additional distances. This is an independent implementation, not a copy of their replication code.

The archived figure PDFs are the final paper artwork. Regenerated figures use the same numerical inputs and final filenames, although typography and PDF rendering can vary with the local plotting environment. SciencePlots is optional; the scripts provide a fallback style. 

## License

The MIT license applies to the authors’ original Python source and its associated software documentation. It does not apply to third-party data, third-party publications, archived numerical outputs or figure artwork. The historical inputs remain subject to their original rights and terms. Cite the paper when using the implementation.
