# Historical input data

The historical analysis uses three monthly CSV ZIP files from the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html):

- [F-F_Research_Data_Factors_CSV.zip](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip)
- [10_Industry_Portfolios_CSV.zip](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/10_Industry_Portfolios_CSV.zip)
- [6_Portfolios_2x3_CSV.zip](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/6_Portfolios_2x3_CSV.zip)

Download the files from the source and save them here without extracting or renaming them. The original files identify the September 2026 CRSP database and cover July 1926–September 2026. `checksums.sha256` records the SHA-256 hashes of those original ZIP files. The Data Library revises historical returns and does not necessarily retain every monthly vintage. Exact recomputation requires the matching vintage. If needed, contact the source for access to it; the authors retain their original local snapshots.

From the repository root:

```bash
python reproduce.py --mode recompute --task historical
```

If only newer source files are available, `python reproduce.py --mode recompute --task historical --allow-revised-data` performs a replication with the revised data and the original sample end date. The resulting metadata records the input hashes. It may not match the published results exactly.

Copyright in the Data Library is identified by its provider as belonging to Eugene F. Fama and Kenneth R. French. The source files also identify CRSP, Ibbotson Associates and ICE BofA as underlying sources. No redistribution license for the original files was verified. The original inputs and exact monthly benchmark series are therefore excluded from this repository and from the software license. The public repository retains aggregated research results and figure artwork. Do not commit downloaded inputs or local backtest outputs.
