# Structure-Based Demulsifier Selection: an ML framework (code and data)

Reproducibility repository for the paper *"A Machine-Learning Framework for Structure-Based Demulsifier Selection: Reducing Bottle Testing in Crude Oil Emulsion Treatment"* (`manuscript.md`).

## What's here

```
manuscript.md              The paper.
code/
  scale_experiment.py      Main pipeline: 3 datasets, descriptors + Morgan
                           fingerprints, 4 models, 5-fold CV, scaffold split,
                           GP uncertainty calibration, ablations, active learning.
  experiment.py            Original single-dataset (CMC-202) run.
  make_scale_figures.py    Renders the figures from results/.
  check_overlap.py         Reproduces the Brozos-overlap claim in §7.
  download_data.py         Fetches the two datasets not redistributed here.
  data/                    ESOL + Lipophilicity (MIT, bundled). The CMC and
                           Brozos sets are fetched by download_data.py, they
                           are not re-hosted here (see DATA.md for why).
results/                   Computed metrics (JSON) and figures (PNG).
DATA.md                    Dataset provenance and licensing.
requirements.txt           Pinned environment (Python 3.10).
```

## Reproduce

```bash
python -m pip install -r requirements.txt
cd code
python download_data.py         # fetches CMC + Brozos data (ESOL/Lipo ship in-repo)
python scale_experiment.py      # writes ../results/scale_results.json (~9 min)
python make_scale_figures.py    # writes ../results/fig3,4,5 .png
python check_overlap.py         # verifies the dataset-overlap caveat in §7
```

Everything is fixed-seed (`SEED = 42`); `scale_experiment.py` reproduces the
published numbers exactly. `download_data.py` verifies the fetched files against
the exact data used (row count + known SDS value for CMC; MD5 for Brozos), so a
reproduction gets identical inputs or a clear error. DATA.md lists all sources.

## Headline results (real, from `results/scale_results.json`)

| Dataset (n) | Best R² (5-fold CV) | RMSE | Scaffold-split R² | GP calibration (ECE) |
|---|---|---|---|---|
| CMC-202 (202) | 0.79 | 0.53 | 0.04-0.36 | 0.055 |
| ESOL (1,128) | 0.89 | 0.69 | 0.56-0.79 | 0.032 |
| Lipophilicity (4,200) | 0.49 | 0.85 | 0.31-0.35 | 0.037 |

- Descriptor models match or beat MoleculeNet RF/graph-conv baselines on ESOL and
  Lipophilicity.
- The random-vs-scaffold generalization gap is real on every dataset and largest
  where data are scarcest, the paper's central caution, quantified.
- Compact descriptors beat 2048-bit fingerprints in the small-data regime;
  fingerprints overtake them only on the largest set.
- Uncertainty is well calibrated, which is what licenses the active-learning loop
  (≈25% fewer queries than random to find a top-5% surfactant on CMC-202).

## Citation

If you use this code or its results, please cite:

Nnaji, C.G. "A Machine-Learning Framework for Structure-Based Demulsifier
Selection: Reducing Bottle Testing in Crude Oil Emulsion Treatment." 2026.
https://github.com/chinedunnaji-bit/demulsifier-ml-framework

A permanent DOI is issued via Zenodo on each tagged release.

## License

Code: MIT (`LICENSE`). Datasets retain their original licenses (`DATA.md`).
