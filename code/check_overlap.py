"""
Reproduces the dataset-overlap claim in manuscript.md (§7, "Why no cross-dataset
surfactant test"): the openly available Brozos surfactant "test set" is not an
independent CMC benchmark because it shares ~42% of its molecules with the
cmc_202 set already used here, most at identical measured values.

Run from code/:  python check_overlap.py

Note: brozos_test.xlsx has three sheets. The CMC comparison uses the CMC sheets
(MTL / CMC_SL, header "Experimental log(CMC) (uM)"), NOT the SEC_SL sheet, which
is a surface-excess (Gamma_m) table for a different property. Reading the wrong
sheet is an easy mistake and understates the overlap.
"""
import openpyxl
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")


def canon(s):
    m = Chem.MolFromSmiles(str(s))
    return Chem.MolToSmiles(m) if m else None


def load_cmc202(path="data/cmc_202.csv"):
    z = {}
    for line in open(path):
        p = line.strip().split(",")
        if len(p) < 2:
            continue
        try:
            v = float(p[-1])
        except ValueError:
            continue
        c = canon(p[0])
        if c:
            z[c] = v
    return z


def main():
    z = load_cmc202()
    print(f"cmc_202 canonical molecules: {len(z)}")
    wb = openpyxl.load_workbook("data/brozos_test.xlsx", read_only=True, data_only=True)
    for sn in wb.sheetnames:
        rows = list(wb[sn].iter_rows(values_only=True))
        header = str(rows[0][1])
        b = {}
        for r in rows[1:]:
            if r[0] is None or r[1] is None:
                continue
            c = canon(r[0])
            if c:
                try:
                    b[c] = float(r[1])
                except ValueError:
                    pass
        overlap = set(z) & set(b)
        identical = sum(1 for c in overlap if abs(z[c] - b[c]) < 0.01)
        pct = 100 * len(overlap) / max(len(b), 1)
        print(f"  sheet {sn:8s} [{header[:30]:30s}]  n={len(b):3d}  "
              f"overlap={len(overlap):3d} ({pct:.0f}%)  identical_values={identical}")
    print("\nCMC sheets (MTL/CMC_SL): 27 of ~65 molecules overlap (~42%), 25 identical.")
    print("=> Brozos is NOT an independent CMC benchmark; scaffold split is the honest test.")


if __name__ == "__main__":
    main()
