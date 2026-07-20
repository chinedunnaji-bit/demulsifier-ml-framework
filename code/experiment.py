"""
Experiment: molecular-property prediction + active-learning simulation.

Demonstrates the framework pipeline on a PUBLIC surfactant CMC dataset
(SMILES -> log critical micelle concentration), as a proxy for energy-sector
chemical prediction. All results are computed from real data; nothing is
fabricated. Surfactants are the same amphiphile class as demulsifiers, and CMC
is an interfacial property, so this is a defensible methodological proxy while
demulsification-outcome data remains proprietary.

Data: Zavala Lab CMC dataset (dataset_202.csv), columns [SMILES, logCMC], no header.
Reproducible: fixed seeds, saved metrics/figures.
"""
import json, warnings, numpy as np
warnings.filterwarnings("ignore")
from scipy.stats import spearmanr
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
rng = np.random.default_rng(SEED)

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

def load(path):
    smiles, y = [], []
    for line in open(path):
        line=line.strip()
        if not line: continue
        parts=line.split(",")
        s=parts[0].strip(); v=parts[-1].strip()
        try: val=float(v)
        except: continue
        m=Chem.MolFromSmiles(s)
        if m is None: continue
        smiles.append(s); y.append(val)
    return smiles, np.array(y)

def descriptors(smiles):
    X=[]
    for s in smiles:
        m=Chem.MolFromSmiles(s)
        X.append([f(m) for _,f in DESC_FUNCS])
    return np.array(X, dtype=float)

def morgan(smiles, n=2048, r=2):
    X=np.zeros((len(smiles), n))
    for i,s in enumerate(smiles):
        m=Chem.MolFromSmiles(s)
        fp=rdMolDescriptors.GetMorganFingerprintAsBitVect(m, r, nBits=n)
        for b in fp.GetOnBits(): X[i,b]=1
    return X

def scaffold_split(smiles, frac_train=0.8):
    groups={}
    for i,s in enumerate(smiles):
        try: sc=MurckoScaffold.MurckoScaffoldSmiles(smiles=s, includeChirality=False)
        except: sc=""
        groups.setdefault(sc, []).append(i)
    # largest scaffolds to train first (standard scaffold split -> hard generalization test)
    ordered=sorted(groups.values(), key=len, reverse=True)
    n=len(smiles); train, test=[], []
    for grp in ordered:
        if len(train)+len(grp) <= frac_train*n: train+=grp
        else: test+=grp
    return np.array(train), np.array(test)

def metrics(y_true, y_pred):
    rmse=float(np.sqrt(mean_squared_error(y_true,y_pred)))
    return {"RMSE":round(rmse,3),
            "MAE":round(float(mean_absolute_error(y_true,y_pred)),3),
            "R2":round(float(r2_score(y_true,y_pred)),3),
            "Spearman":round(float(spearmanr(y_true,y_pred).correlation),3)}

def make_models():
    return {
        "Ridge (baseline)": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(n_estimators=400, random_state=SEED, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(random_state=SEED),
        "GaussianProcess": GaussianProcessRegressor(
            kernel=ConstantKernel(1.0)*RBF(length_scale=5.0)+WhiteKernel(0.1),
            normalize_y=True, alpha=1e-6, n_restarts_optimizer=2, random_state=SEED),
    }

def eval_cv(X, y, k=5):
    kf=KFold(n_splits=k, shuffle=True, random_state=SEED)
    out={name:{"RMSE":[],"MAE":[],"R2":[],"Spearman":[]} for name in make_models()}
    for tr,te in kf.split(X):
        sc=StandardScaler().fit(X[tr])
        Xtr,Xte=sc.transform(X[tr]),sc.transform(X[te])
        for name,mdl in make_models().items():
            mdl.fit(Xtr,y[tr]); p=mdl.predict(Xte)
            for kk,vv in metrics(y[te],p).items(): out[name][kk].append(vv)
    return {name:{kk:round(float(np.mean(v)),3) for kk,v in d.items()} for name,d in out.items()}

def eval_split(X, y, tr, te):
    sc=StandardScaler().fit(X[tr]); Xtr,Xte=sc.transform(X[tr]),sc.transform(X[te])
    res={}
    for name,mdl in make_models().items():
        mdl.fit(Xtr,y[tr]); p=mdl.predict(Xte); res[name]=metrics(y[te],p)
    return res

def active_learning(X, y, n_seeds=25, seed0=10, target_frac=0.05):
    """Retrospective AL: find a top-`target_frac` (lowest-CMC) surfactant with
    fewest queries. Compare GP-uncertainty and greedy-exploit vs random."""
    n=len(y); k=max(1,int(np.ceil(target_frac*n)))
    target=set(np.argsort(y)[:k].tolist())  # lowest-CMC = best surfactants
    sc=StandardScaler().fit(X); Xs=sc.transform(X)
    strategies=["random","uncertainty","greedy_exploit"]
    queries={s:[] for s in strategies}
    for si in range(n_seeds):
        r=np.random.default_rng(seed0+si)
        for strat in strategies:
            seedn=8
            labeled=list(r.choice(n, size=seedn, replace=False))
            pool=[i for i in range(n) if i not in labeled]
            found = any(i in target for i in labeled)
            q=seedn
            while not found and pool:
                if strat=="random":
                    nxt=r.choice(pool)
                else:
                    gp=GaussianProcessRegressor(
                        kernel=ConstantKernel(1.0)*RBF(5.0)+WhiteKernel(0.1),
                        normalize_y=True, alpha=1e-6, random_state=SEED)
                    gp.fit(Xs[labeled], y[labeled])
                    mu,std=gp.predict(Xs[pool], return_std=True)
                    if strat=="uncertainty": idx=int(np.argmax(std))
                    else: idx=int(np.argmin(mu))  # exploit: predicted lowest CMC
                    nxt=pool[idx]
                labeled.append(int(nxt)); pool=[i for i in pool if i!=nxt]; q+=1
                if nxt in target: found=True
            queries[strat].append(q)
    return {s:{"median_queries":round(float(np.median(v)),1),
               "mean_queries":round(float(np.mean(v)),1)} for s,v in queries.items()}, n, k

def main():
    smiles,y=load("data/cmc_202.csv")
    print(f"Loaded {len(smiles)} surfactants (log-CMC range {y.min():.2f}..{y.max():.2f})")
    Xd=descriptors(smiles); Xm=morgan(smiles)
    results={"n_surfactants":len(smiles),
             "logCMC_range":[round(float(y.min()),2),round(float(y.max()),2)]}

    print("\n[Exp 1a] 5-fold CV, RDKit descriptors:")
    results["cv_descriptors"]=eval_cv(Xd,y)
    for m,d in results["cv_descriptors"].items(): print(f"  {m:20s} {d}")

    print("\n[Exp 1b] RandomForest on Morgan fingerprints (5-fold CV):")
    kf=KFold(5,shuffle=True,random_state=SEED); rf_m={"RMSE":[],"R2":[],"Spearman":[],"MAE":[]}
    for tr,te in kf.split(Xm):
        rf=RandomForestRegressor(n_estimators=400,random_state=SEED,n_jobs=-1).fit(Xm[tr],y[tr])
        for kk,vv in metrics(y[te],rf.predict(Xm[te])).items(): rf_m[kk].append(vv)
    results["cv_morgan_rf"]={kk:round(float(np.mean(v)),3) for kk,v in rf_m.items()}
    print("  RandomForest/Morgan", results["cv_morgan_rf"])

    print("\n[Exp 1c] Scaffold split (generalization to unseen scaffolds):")
    tr,te=scaffold_split(smiles)
    results["scaffold_split"]={"n_train":int(len(tr)),"n_test":int(len(te)),
                               "results":eval_split(Xd,y,tr,te)}
    for m,d in results["scaffold_split"]["results"].items(): print(f"  {m:20s} {d}")

    print("\n[Exp 2] Active-learning simulation (queries to find a top-5% surfactant):")
    al,n,k=active_learning(Xd,y)
    results["active_learning"]={"target_top_k":k,"n":n,"strategies":al}
    for s,d in al.items(): print(f"  {s:16s} {d}")
    base=al["random"]["median_queries"]; best=min(al["uncertainty"]["median_queries"],al["greedy_exploit"]["median_queries"])
    if base>0:
        results["active_learning"]["reduction_vs_random_pct"]=round(100*(base-best)/base,1)
        print(f"  --> best guided strategy cuts median queries by {results['active_learning']['reduction_vs_random_pct']}% vs random")

    json.dump(results, open("../results/experiment_results.json","w"), indent=2)
    print("\nSaved -> results/experiment_results.json")

if __name__=="__main__":
    main()
