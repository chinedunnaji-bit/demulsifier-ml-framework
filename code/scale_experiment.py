"""
Scale-up experiment: molecular-property prediction across THREE public datasets.

Extends experiment.py from a single 202-surfactant CMC set to a multi-dataset
study that stress-tests the same pipeline at 5x-20x the data on independent,
standard benchmarks with published baselines.

Datasets (all real, all public, all downloaded from their canonical sources):
  - CMC-202  : surfactant log critical micelle concentration, log10(CMC/uM).
               Source: Zavala Lab `zavalab/ML`. On-topic proxy for demulsifiers.
  - ESOL     : aqueous solubility, log10(mol/L). MoleculeNet (Delaney 2004).
  - Lipophilicity : octanol/water logD at pH 7.4. MoleculeNet (ChEMBL curation).

Why these: ESOL and Lipophilicity are the standard small-molecule regression
benchmarks with published baselines, so our numbers can be checked against the
literature. They are genuinely independent of the CMC set (no molecule overlap
by construction of the task), which the Brozos surfactant "test set" is NOT
(42% of it is byte-identical to CMC-202) -- so an honest cross-dataset
surfactant test is not available from open data, and we do not fake one. The
rigorous "unseen chemistry" test here is the scaffold split, now run at scale.

Everything below is computed from real data. Nothing is fabricated. The CMC set
is an explicit interfacial-property PROXY for demulsification, labelled as such.

Reproducible: fixed seeds, saved metrics/figures, sanity-check assertions.
"""
import json, warnings, time, sys
import numpy as np
warnings.filterwarnings("ignore")
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")
from scipy.stats import spearmanr, norm
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

SEED = 42
DATA = "data"

DESC_FUNCS = [
    ("MolWt", Descriptors.MolWt), ("MolLogP", Descriptors.MolLogP),
    ("TPSA", Descriptors.TPSA), ("NumHDonors", Descriptors.NumHDonors),
    ("NumHAcceptors", Descriptors.NumHAcceptors),
    ("NumRotatableBonds", Descriptors.NumRotatableBonds),
    ("RingCount", Descriptors.RingCount), ("FractionCSP3", Descriptors.FractionCSP3),
    ("NumAromaticRings", Descriptors.NumAromaticRings),
    ("HeavyAtomCount", Descriptors.HeavyAtomCount),
    ("NumSaturatedRings", Descriptors.NumSaturatedRings),
    ("LabuteASA", Descriptors.LabuteASA), ("Chi0", Descriptors.Chi0),
    ("Kappa1", Descriptors.Kappa1), ("MolMR", Descriptors.MolMR),
]

# ----------------------------------------------------------------------------- loaders
def _parse(smiles_raw, y_raw):
    """Featurizable (canonical SMILES, float y) or None."""
    try:
        v = float(y_raw)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(v):
        return None
    m = Chem.MolFromSmiles(str(smiles_raw))
    if m is None:
        return None
    return str(smiles_raw), v

def load_cmc(path=f"{DATA}/cmc_202.csv"):
    """No header, [SMILES, ..., logCMC]. Target = last column."""
    S, Y = [], []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        parts = line.split(",")
        r = _parse(parts[0].strip(), parts[-1].strip())
        if r:
            S.append(r[0]); Y.append(r[1])
    return S, np.array(Y)

def _load_csv_cols(path, smiles_col, y_col):
    import csv
    S, Y = [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            r = _parse(row[smiles_col], row[y_col])
            if r:
                S.append(r[0]); Y.append(r[1])
    return S, np.array(Y)

def load_esol(path=f"{DATA}/esol.csv"):
    return _load_csv_cols(path, "smiles",
                          "measured log solubility in mols per litre")

def load_lipo(path=f"{DATA}/lipo.csv"):
    return _load_csv_cols(path, "smiles", "exp")

DATASETS = {
    "CMC-202 (log CMC, surfactants)":       (load_cmc,  "proxy"),
    "ESOL (log solubility)":                 (load_esol, "benchmark"),
    "Lipophilicity (logD)":                  (load_lipo, "benchmark"),
}

# ----------------------------------------------------------------------------- features
def descriptors(smiles):
    X = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        X.append([f(m) for _, f in DESC_FUNCS])
    X = np.array(X, dtype=float)
    # impute non-finite descriptor cells with column median (train+test agnostic,
    # descriptors are deterministic functions of structure; rare NaNs e.g. FractionCSP3)
    col_med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
    bad = ~np.isfinite(X)
    X[bad] = np.take(col_med, np.where(bad)[1])
    return X

def morgan(smiles, n=2048, r=2):
    X = np.zeros((len(smiles), n))
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(m, r, nBits=n)
        for b in fp.GetOnBits():
            X[i, b] = 1
    return X

# ----------------------------------------------------------------------------- splits/metrics
def scaffold_split(smiles, frac_train=0.8):
    groups = {}
    for i, s in enumerate(smiles):
        try:
            sc = MurckoScaffold.MurckoScaffoldSmiles(smiles=s, includeChirality=False)
        except Exception:
            sc = ""
        groups.setdefault(sc, []).append(i)
    ordered = sorted(groups.values(), key=len, reverse=True)
    n = len(smiles); train, test = [], []
    for grp in ordered:
        if len(train) + len(grp) <= frac_train * n:
            train += grp
        else:
            test += grp
    if not test:  # degenerate: one giant scaffold group -> fall back to a tail slice
        cut = int(frac_train * n)
        train, test = list(range(cut)), list(range(cut, n))
    return np.array(train), np.array(test)

def metrics(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {"RMSE": round(rmse, 3),
            "MAE": round(float(mean_absolute_error(y_true, y_pred)), 3),
            "R2": round(float(r2_score(y_true, y_pred)), 3),
            "Spearman": round(float(spearmanr(y_true, y_pred).correlation), 3)}

def gp_kernel():
    return ConstantKernel(1.0) * RBF(length_scale=5.0) + WhiteKernel(0.1)

def make_models(n_train):
    # Freeze GP hyperparameters on large sets so exact-GP hyperopt stays tractable
    # (Cholesky per L-BFGS step is O(n^3)); features are standardized so length_scale~5
    # is a reasonable fixed prior. Small sets optimize normally.
    gp_restarts = 2 if n_train <= 1200 else 0
    return {
        "Ridge (baseline)": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(n_estimators=400, random_state=SEED, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(random_state=SEED),
        "GaussianProcess": GaussianProcessRegressor(
            kernel=gp_kernel(), normalize_y=True, alpha=1e-6,
            n_restarts_optimizer=gp_restarts, random_state=SEED),
    }

def eval_cv(X, y, k=5):
    kf = KFold(n_splits=k, shuffle=True, random_state=SEED)
    names = list(make_models(1).keys())
    out = {name: {"RMSE": [], "MAE": [], "R2": [], "Spearman": []} for name in names}
    for tr, te in kf.split(X):
        sc = StandardScaler().fit(X[tr])
        Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        for name, mdl in make_models(len(tr)).items():
            mdl.fit(Xtr, y[tr]); p = mdl.predict(Xte)
            for kk, vv in metrics(y[te], p).items():
                out[name][kk].append(vv)
    return {name: {kk: round(float(np.mean(v)), 3) for kk, v in d.items()}
            for name, d in out.items()}

def eval_split(X, y, tr, te):
    sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
    res = {}
    for name, mdl in make_models(len(tr)).items():
        mdl.fit(Xtr, y[tr]); p = mdl.predict(Xte); res[name] = metrics(y[te], p)
    return res

# ----------------------------------------------------------------------------- calibration
def gp_oof_predictions(X, y, k=5):
    """Out-of-fold GP mean+std for every point (honest held-out uncertainty)."""
    kf = KFold(n_splits=k, shuffle=True, random_state=SEED)
    mu = np.zeros(len(y)); sd = np.zeros(len(y))
    for tr, te in kf.split(X):
        sc = StandardScaler().fit(X[tr])
        gp = GaussianProcessRegressor(kernel=gp_kernel(), normalize_y=True, alpha=1e-6,
                                      n_restarts_optimizer=(2 if len(tr) <= 1200 else 0),
                                      random_state=SEED)
        gp.fit(sc.transform(X[tr]), y[tr])
        m, s = gp.predict(sc.transform(X[te]), return_std=True)
        mu[te] = m; sd[te] = s
    return mu, sd

def calibration(y, mu, sd):
    """Reliability of GP credible intervals + coverage at 1/2 sigma + ECE."""
    z = (y - mu) / np.maximum(sd, 1e-9)
    quantiles = np.linspace(0.05, 0.95, 19)
    obs = []
    for q in quantiles:
        half = norm.ppf(0.5 + q / 2)          # central q interval half-width in sigmas
        obs.append(float(np.mean(np.abs(z) <= half)))
    obs = np.array(obs)
    ece = float(np.mean(np.abs(obs - quantiles)))   # expected calibration error (regression)
    return {
        "coverage_1sigma": round(float(np.mean(np.abs(z) <= 1)), 3),   # ideal 0.683
        "coverage_2sigma": round(float(np.mean(np.abs(z) <= 2)), 3),   # ideal 0.954
        "expected_calibration_error": round(ece, 3),
        "mean_predicted_std": round(float(np.mean(sd)), 3),
        "rms_error": round(float(np.sqrt(np.mean((y - mu) ** 2))), 3),
        "_curve": {"expected": quantiles.round(3).tolist(), "observed": obs.round(3).tolist()},
    }

# ----------------------------------------------------------------------------- ablation
def ablation_feature_sets(smiles, y, k=5):
    """Same model family (RandomForest, handles high-dim) across feature sets."""
    Xd = descriptors(smiles); Xm = morgan(smiles)
    Xboth = np.hstack([Xd, Xm])
    sets = {"descriptors(15)": Xd, "morgan(2048)": Xm, "both": Xboth}
    kf = KFold(n_splits=k, shuffle=True, random_state=SEED)
    res = {}
    for name, X in sets.items():
        acc = {"RMSE": [], "R2": [], "Spearman": []}
        for tr, te in kf.split(X):
            rf = RandomForestRegressor(n_estimators=400, random_state=SEED, n_jobs=-1)
            rf.fit(X[tr], y[tr]); p = rf.predict(X[te])
            m = metrics(y[te], p)
            for kk in acc:
                acc[kk].append(m[kk])
        res[name] = {kk: round(float(np.mean(v)), 3) for kk, v in acc.items()}
    return res

def ablation_descriptor_count(smiles, y, k=5):
    """GP R2 vs number of descriptors, ordered by RF importance (data-driven)."""
    Xd = descriptors(smiles)
    rf = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1).fit(
        StandardScaler().fit_transform(Xd), y)
    order = np.argsort(rf.feature_importances_)[::-1]
    kf = KFold(n_splits=k, shuffle=True, random_state=SEED)
    out = {}
    for kfeat in [3, 5, 10, 15]:
        cols = order[:kfeat]
        r2s = []
        for tr, te in kf.split(Xd):
            sc = StandardScaler().fit(Xd[tr][:, cols])
            gp = GaussianProcessRegressor(kernel=gp_kernel(), normalize_y=True, alpha=1e-6,
                                          n_restarts_optimizer=(2 if len(tr) <= 1200 else 0),
                                          random_state=SEED)
            gp.fit(sc.transform(Xd[tr][:, cols]), y[tr])
            r2s.append(r2_score(y[te], gp.predict(sc.transform(Xd[te][:, cols]))))
        out[str(kfeat)] = round(float(np.mean(r2s)), 3)
    top = [DESC_FUNCS[i][0] for i in order[:5]]
    return {"r2_by_n_descriptors": out, "top5_descriptors": top}

# Published baselines for context (LITERATURE VALUES, not computed by us).
# Test-set RMSE, random/scaffold splits as reported. Cited in the manuscript.
PUBLISHED_BASELINES = {
    "ESOL (log solubility)": {
        "unit": "log10 mol/L, test RMSE",
        "MoleculeNet RF (Wu et al. 2018)": 1.07,
        "MoleculeNet GC graph-conv (Wu et al. 2018)": 0.97,
        "note": "Wu et al., Chem. Sci. 2018, MoleculeNet; random split test RMSE.",
    },
    "Lipophilicity (logD)": {
        "unit": "log D, test RMSE",
        "MoleculeNet RF (Wu et al. 2018)": 0.88,
        "MoleculeNet GC graph-conv (Wu et al. 2018)": 0.66,
        "note": "Wu et al., Chem. Sci. 2018, MoleculeNet; random split test RMSE.",
    },
}

# ----------------------------------------------------------------------------- active learning (CMC only)
def active_learning(X, y, n_seeds=25, seed0=10, target_frac=0.05):
    n = len(y); k = max(1, int(np.ceil(target_frac * n)))
    target = set(np.argsort(y)[:k].tolist())
    sc = StandardScaler().fit(X); Xs = sc.transform(X)
    strategies = ["random", "uncertainty", "greedy_exploit"]
    queries = {s: [] for s in strategies}
    for si in range(n_seeds):
        r = np.random.default_rng(seed0 + si)
        for strat in strategies:
            seedn = 8
            labeled = list(r.choice(n, size=seedn, replace=False))
            pool = [i for i in range(n) if i not in labeled]
            found = any(i in target for i in labeled)
            q = seedn
            while not found and pool:
                if strat == "random":
                    nxt = r.choice(pool)
                else:
                    gp = GaussianProcessRegressor(kernel=gp_kernel(), normalize_y=True,
                                                  alpha=1e-6, random_state=SEED)
                    gp.fit(Xs[labeled], y[labeled])
                    mu, std = gp.predict(Xs[pool], return_std=True)
                    idx = int(np.argmax(std)) if strat == "uncertainty" else int(np.argmin(mu))
                    nxt = pool[idx]
                labeled.append(int(nxt)); pool = [i for i in pool if i != nxt]; q += 1
                if nxt in target:
                    found = True
            queries[strat].append(q)
    out = {s: {"median_queries": round(float(np.median(v)), 1),
               "mean_queries": round(float(np.mean(v)), 1)} for s, v in queries.items()}
    base = out["random"]["median_queries"]
    best = min(out["uncertainty"]["median_queries"], out["greedy_exploit"]["median_queries"])
    reduction = round(100 * (base - best) / base, 1) if base > 0 else None
    return {"target_top_k": k, "n": n, "strategies": out, "reduction_vs_random_pct": reduction}

# ----------------------------------------------------------------------------- driver
def run():
    t0 = time.time()
    results = {"seed": SEED, "datasets": {}, "published_baselines": PUBLISHED_BASELINES}
    oof_store = {}  # for figures
    for label, (loader, kind) in DATASETS.items():
        t = time.time()
        smiles, y = loader()
        assert len(smiles) == len(y) and len(y) > 50, f"{label}: too few rows"
        print(f"\n=== {label}  (n={len(smiles)}, kind={kind}, "
              f"y range {y.min():.2f}..{y.max():.2f}) ===", flush=True)
        Xd = descriptors(smiles)
        assert np.isfinite(Xd).all(), f"{label}: non-finite descriptors after imputation"

        d = {"n": len(smiles), "kind": kind,
             "y_range": [round(float(y.min()), 2), round(float(y.max()), 2)]}

        print("  [1] 5-fold CV (descriptors)...", flush=True)
        d["cv_descriptors"] = eval_cv(Xd, y)
        for m, mm in d["cv_descriptors"].items():
            print(f"      {m:20s} {mm}", flush=True)

        print("  [2] scaffold split...", flush=True)
        tr, te = scaffold_split(smiles)
        d["scaffold_split"] = {"n_train": int(len(tr)), "n_test": int(len(te)),
                               "results": eval_split(Xd, y, tr, te)}
        for m, mm in d["scaffold_split"]["results"].items():
            print(f"      {m:20s} {mm}", flush=True)

        print("  [3] GP calibration (out-of-fold)...", flush=True)
        mu, sd = gp_oof_predictions(Xd, y)
        cal = calibration(y, mu, sd)
        oof_store[label] = {"y": y, "mu": mu, "sd": sd, "curve": cal.pop("_curve")}
        d["gp_calibration"] = cal
        print(f"      coverage 1s={cal['coverage_1sigma']} (ideal .683) "
              f"2s={cal['coverage_2sigma']} (ideal .954) ECE={cal['expected_calibration_error']}",
              flush=True)

        print("  [4] ablation: feature sets...", flush=True)
        d["ablation_feature_sets"] = ablation_feature_sets(smiles, y)
        for fs, mm in d["ablation_feature_sets"].items():
            print(f"      {fs:16s} {mm}", flush=True)

        print("  [5] ablation: descriptor count...", flush=True)
        d["ablation_descriptor_count"] = ablation_descriptor_count(smiles, y)
        print(f"      {d['ablation_descriptor_count']}", flush=True)

        if kind == "proxy":  # active learning only on the on-topic CMC set
            print("  [6] active learning (queries to a top-5% surfactant)...", flush=True)
            d["active_learning"] = active_learning(Xd, y)
            print(f"      {d['active_learning']['strategies']} "
                  f"-> -{d['active_learning']['reduction_vs_random_pct']}% vs random", flush=True)

        results["datasets"][label] = d
        print(f"  (dataset done in {time.time()-t:.0f}s)", flush=True)

    results["runtime_seconds"] = round(time.time() - t0, 1)
    json.dump(results, open("../results/scale_results.json", "w"), indent=2)
    np.savez("../results/oof_predictions.npz",
             **{f"{k}|{f}": v for k, dd in oof_store.items()
                for f, v in dd.items() if f in ("y", "mu", "sd")})
    print(f"\nSaved -> results/scale_results.json  (total {results['runtime_seconds']}s)")
    return results, oof_store

if __name__ == "__main__":
    run()
