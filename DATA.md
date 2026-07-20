# Data provenance and licensing

Every dataset here is public and was obtained from its canonical source. None of
it is demulsification-outcome data, that is proprietary and does not exist
openly. The CMC and MoleculeNet sets are explicit **proxies** for demonstrating
the pipeline, as stated throughout `manuscript.md`. Each dataset retains its
original license, and the code (not the data) is released under the repo LICENSE.

**What ships in this repo vs. what is fetched.** ESOL and Lipophilicity are
MIT-licensed (DeepChem) and are included under `code/data/`. The CMC set
(Qin et al. 2021, zavalab/ML) and the Brozos test set are **not redistributed
here**, their source repositories carry no license (all rights reserved), so
`code/download_data.py` fetches them from their original sources at run time and
verifies their integrity. Run it once before the experiments.

| File | Rows | Property | Source | Retrieval |
|------|------|----------|--------|-----------|
| `code/data/cmc_202.csv` | 202 | log critical micelle concentration, log₁₀(CMC/μM). SMILES,value (no header). | Zavala Lab `zavalab/ML` surfactant CMC compilation. | From the Zavala Lab public repository. **Cite the associated publication in the paper, currently a TODO.** |
| `code/data/esol.csv` | 1,128 | aqueous solubility, log mol/L (`measured log solubility...` column). | MoleculeNet / Delaney (2004). | `https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/delaney-processed.csv` |
| `code/data/lipo.csv` | 4,200 | octanol-water distribution, logD at pH 7.4 (`exp` column). | MoleculeNet (ChEMBL curation). | `https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/Lipophilicity.csv` (the raw GitHub path 404s) |
| `code/data/brozos_test.xlsx` | 65 (CMC) | log(CMC/μM); also a Γm sheet | Brozos et al. surfactant multi-property repo (open test set only). | `https://raw.githubusercontent.com/brozosc/Graph-Neural-Networks-for-Surfactant-Multi-Property-Prediction/main/Data/Test%20set.xlsx` |

## On `brozos_test.xlsx`, why it is not used as an independent benchmark

The file has three sheets. `MTL` and `CMC_SL` are CMC data (header
"Experimental log(CMC) (μM)"), ~65-66 molecules; `SEC_SL` is a surface-excess
(Γm) table for a *different* property (24 molecules). Reading `SEC_SL` by mistake
makes the file look like a tiny non-CMC table, it is not.

Using the CMC sheets, **27 of ~65 molecules (~42%) overlap the `cmc_202` set, and
25 are at identical measured values.** So training on `cmc_202` and testing on
this set would leak, not generalize. This is why the paper relies on the scaffold
split rather than a cross-dataset surfactant test. Reproduce with:

```
cd code && python check_overlap.py
```

## Licensing notes

- **MoleculeNet (ESOL, Lipophilicity):** distributed via DeepChem under the MIT
  License; redistribution with attribution is permitted, so these ship in-repo.
- **Zavala CMC set / Brozos test set:** source repositories carry no license
  (all rights reserved). This repo therefore does **not** redistribute them; it
  cites the source publications and fetches the files via `download_data.py`.
  If you need them re-hosted, obtain written permission from the authors first.
