# Aging clock revision code (Aging manuscript 020995)

Code for the revision of "CpG Methylation Signatures Across Aging Clocks and Epigenetically Dysregulated Conditions: A Cross-Referencing Study with Anti-Aging Compound Targets".

## Files

- `run_revision_analysis.py` (Supplementary File 1): trains elastic net age models on GSE40279 (n = 656) and tests them on GSE87571 (n = 729), scores the Horvath and Hannum clocks on the same test set, runs the site ablation, and makes Figures 1, 2 and 4.
- `np_enet.py` (Supplementary File 2): NumPy elastic net with the same algorithm and defaults as scikit-learn's ElasticNetCV.
- `clock_coefficients/`: published coefficients for the Horvath, Hannum, PhenoAge and GrimAge clocks, read by the script.

## Run it

```
pip install numpy pandas matplotlib
python run_revision_analysis.py
```

The script streams the GEO series matrices and the GSE87571 supplementary beta files (about 2 GB, not saved). Results go in `revision_output/`, including `results.json` and the figure PNGs.
