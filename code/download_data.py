"""
Fetch the datasets that this repository does not redistribute.

ESOL and Lipophilicity are MIT-licensed (DeepChem) and ship with the repo. The
surfactant CMC set (Qin et al. 2021, zavalab/ML) and the Brozos surfactant test
set are NOT redistributed here because their source repositories carry no license
(all rights reserved). This script downloads them from their original sources
into code/data/ so the experiments are reproducible without re-hosting the data.

Run from code/:  python download_data.py

Integrity: the CMC set is checked by row count and the known SDS value; the
Brozos file is checked by MD5, so you get the exact data used to produce the
published results, or a clear error if upstream has changed.
"""
import hashlib
import os
import ssl
import sys
import urllib.request

try:
    import certifi
    _SSL = ssl.create_default_context(cafile=certifi.where())
except ImportError:  # certifi is in requirements.txt; fall back to system trust store
    _SSL = ssl.create_default_context()

DATA = "data"

RESTRICTED = [
    {
        "name": "cmc_202.csv",
        "url": "https://raw.githubusercontent.com/zavalab/ML/master/CMC_GCN/data/dataset_202.csv",
        "kind": "cmc",
        "source": "Qin et al. 2021, J. Phys. Chem. B; github.com/zavalab/ML (no license)",
    },
    {
        "name": "brozos_test.xlsx",
        "url": "https://raw.githubusercontent.com/brozosc/Graph-Neural-Networks-for-Surfactant-Multi-Property-Prediction/main/Data/Test%20set.xlsx",
        "kind": "brozos",
        "md5": "bd7de27fdb3b160a86f993f2c5b55ee5",
        "source": "Brozos et al. surfactant repo (open test set, no license)",
    },
]

# ESOL/Lipophilicity ship with the repo (MIT); re-fetch only if missing.
MIT_DATA = [
    ("esol.csv", "https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/delaney-processed.csv"),
    ("lipo.csv", "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/Lipophilicity.csv"),
]


def fetch(url, dest):
    print(f"  downloading {dest} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "demulsifier-ml-framework/1.0"})
    with urllib.request.urlopen(req, context=_SSL) as r, open(dest, "wb") as f:
        f.write(r.read())


def verify_cmc(path):
    lines = [l for l in open(path).read().splitlines() if l.strip()]
    n = len(lines)
    assert n == 202, f"{path}: expected 202 rows, got {n}"
    sds = [l for l in lines if l.startswith("CCCCCCCCCCCCOS(=O)(=O)[O-].[Na+]")]
    assert sds and abs(float(sds[0].split(",")[-1]) - 3.9138) < 0.01, \
        f"{path}: SDS value check failed (data may have changed upstream)"
    print(f"  ok: {path} ({n} surfactants, SDS logCMC verified)")


def verify_md5(path, expected):
    got = hashlib.md5(open(path, "rb").read()).hexdigest()
    assert got == expected, f"{path}: MD5 {got} != expected {expected} (upstream changed)"
    print(f"  ok: {path} (MD5 verified)")


def main():
    os.makedirs(DATA, exist_ok=True)
    for item in RESTRICTED:
        dest = os.path.join(DATA, item["name"])
        fetch(item["url"], dest)
        if item["kind"] == "cmc":
            verify_cmc(dest)
        elif "md5" in item:
            verify_md5(dest, item["md5"])
    for name, url in MIT_DATA:
        dest = os.path.join(DATA, name)
        if os.path.exists(dest):
            print(f"  present: {dest} (bundled, MIT)")
        else:
            fetch(url, dest)
    print("\nAll datasets present in code/data/. You can now run scale_experiment.py.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        sys.exit(1)
