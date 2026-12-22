"""Etape 1 du pipeline : fusion des 6 tables MIMIC-IV-ED par stay_id (une ligne par passage).

Entrees  : les 6 fichiers .csv.gz du demo MIMIC-IV-ED, a placer dans donnees/mimic_brut/
           (edstays, triage, diagnosis, vitalsign, pyxis, medrecon)
           ou dans un autre dossier passe en argument :  python fusion_mimic.py chemin/vers/dossier
Sortie   : donnees/ed_merged.csv   (deja fourni dans le projet : ce script n'est donc necessaire
           que pour reproduire la fusion a partir des fichiers bruts).
"""
import os, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "mimic_brut")
rd = lambda f, **k: pd.read_csv(os.path.join(RAW, f), compression="gzip", **k)

edstays   = rd("edstays_csv_1.gz", parse_dates=["intime", "outtime"])
triage    = rd("triage_csv_1.gz")
diagnosis = rd("diagnosis_csv_1.gz")
vitals    = rd("vitalsign_csv_1.gz", parse_dates=["charttime"])
pyxis     = rd("pyxis_csv_1.gz", parse_dates=["charttime"])
medrecon  = rd("medrecon_csv_1.gz")

diag_main = (diagnosis[diagnosis.seq_num == 1][["stay_id", "icd_code", "icd_title"]]
             .rename(columns={"icd_code": "diag_code", "icd_title": "diag_title"}))
diag_n = diagnosis.groupby("stay_id").size().rename("n_diagnoses").reset_index()
vit = (vitals.groupby("stay_id").agg(vs_n=("charttime", "size"), vs_first=("charttime", "min"),
       vs_last=("charttime", "max")).reset_index())
pyx = (pyxis.groupby("stay_id").agg(pyxis_n=("charttime", "size"), pyxis_first=("charttime", "min"),
       pyxis_last=("charttime", "max")).reset_index())
med_n = medrecon.groupby("stay_id").size().rename("n_home_meds").reset_index()

df = (edstays.merge(triage.drop(columns=["subject_id"]), on="stay_id", how="left")
      .merge(diag_main, on="stay_id", how="left").merge(diag_n, on="stay_id", how="left")
      .merge(vit, on="stay_id", how="left").merge(pyx, on="stay_id", how="left")
      .merge(med_n, on="stay_id", how="left"))
for c in ["n_diagnoses", "vs_n", "pyxis_n", "n_home_meds"]:
    df[c] = df[c].fillna(0).astype(int)
df["stay_min"] = (df.outtime - df.intime).dt.total_seconds() / 60
assert df.stay_id.is_unique and len(df) == len(edstays)
df.to_csv(os.path.join(HERE, "ed_merged.csv"), index=False)
print(len(df), "lignes,", df.shape[1], "colonnes")
print("Valeurs manquantes (>0):", {k: int(v) for k, v in df.isna().sum().items() if v})
