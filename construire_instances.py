"""Etape 2 du pipeline : de ed_merged.csv aux instances du probleme.
Lit UNIQUEMENT ed_merged.csv (produit par fusion_mimic.py). Aucun autre fichier d'entree.
Produit : postes.csv, disponibilite_Akt.csv, patients_corrige.csv,
          instance_60_reel.csv, instance_60_equilibree.csv,
          eik_instance_60_reel.csv, eik_instance_60_equilibree.csv
"""
import numpy as np, pandas as pd
import os
OUT = os.path.dirname(os.path.abspath(__file__)) + os.sep   # dossier du script (ed_merged.csv doit s'y trouver)
SEED, N_INST = 42, 60
PERIOD_MIN, H = 5, 360                  # periode de 5 min ; horizon 360 periodes = 30 h
PER_H, PER_DAY = 12, 288
BASE_D = {1: 12, 2: 9, 3: 9, 4: 6, 5: 6}           # 4/3/3/2/2 visites x 15 min (Prabhu et al. 2025)
ALPHA  = {1: 16, 2: 8, 3: 4, 4: 2, 5: 1}
TARGET = {1: .03, 2: .25, 3: .50, 4: .19, 5: .03}  # Prabhu 2025 : ESI3~50%, ESI2~25%, ESI4~20%, ESI1 et ESI5 2-3%
STAY_MIN_OK = (15, 1440)                           # durees de sejour jugees plausibles (min)

# ---------------- postes : heures de debut = celles de la politique actuelle (Table 4, Prabhu 2025) ;
# aucun debut a minuit/21h (interdits dans l'article). Postes 2 et 6 = pods sans equipement pour ESI 1-2 (hypothese).
POSTES = pd.DataFrame({
    "k": range(1, 11),
    "debut_h": [7, 8, 9, 10, 12, 15, 16, 17, 22, 23],
    "accepte_ESI_1_2": [1, 0, 1, 1, 1, 0, 1, 1, 1, 1]})
POSTES["fin_h"] = (POSTES.debut_h + 8) % 24
POSTES = POSTES[["k", "debut_h", "fin_h", "accepte_ESI_1_2"]]
POSTES.to_csv(OUT + "postes.csv", index=False)

# Akt : poste de 8 h repete chaque jour (jour precedent, courant, suivant) et tronque a l'horizon
A = pd.DataFrame(0, index=POSTES.k, columns=range(1, H + 1))
for _, r in POSTES.iterrows():
    for day in (-1, 0, 1):
        s = r.debut_h * PER_H + 1 + day * PER_DAY
        for t in range(max(1, s), min(H, s + 8 * PER_H - 1) + 1):
            A.loc[r.k, t] = 1
A.index.name = "k"; A.to_csv(OUT + "disponibilite_Akt.csv")

# ---------------- patients a partir de la table fusionnee ----------------
M = pd.read_csv(OUT + "ed_merged.csv", parse_dates=["intime", "outtime"])
n0 = len(M)
P = M[M.acuity.notna() & M.stay_min.between(*STAY_MIN_OK)].copy()
P["acuity"] = P.acuity.astype(int)
P["a_i"] = (P.intime.dt.hour * 60 + P.intime.dt.minute) // PERIOD_MIN + 1
P["alpha_i"] = P.acuity.map(ALPHA)
P["los_min"] = P.stay_min.round(1)

med = P.groupby("acuity").los_min.median(); med_all = P.los_min.median()
def clip_d(esi, d):
    b = BASE_D[esi]; return int(min(max(round(d), max(3, round(b / 2))), 2 * b))
def d_reel(r):
    m = med[r.acuity] if (P.acuity == r.acuity).sum() >= 10 else med_all
    return clip_d(r.acuity, BASE_D[r.acuity] * np.clip(r.los_min / m, .25, 4.) ** .5)
P["d_i"] = P.apply(d_reel, axis=1)
P = P.sort_values(["a_i", "stay_id"]).reset_index(drop=True); P.insert(0, "i", np.arange(1, len(P) + 1))
COLS = ["i", "stay_id", "subject_id", "intime", "a_i", "acuity", "alpha_i", "d_i", "los_min",
        "chiefcomplaint", "disposition", "arrival_transport"]
P[COLS].to_csv(OUT + "patients_corrige.csv", index=False)

# ---------------- instance reelle de 60 patients ----------------
rng = np.random.default_rng(SEED)
R = P.loc[np.sort(rng.choice(len(P), N_INST, replace=False))].sort_values(["a_i", "stay_id"]).reset_index(drop=True)
R["i"] = np.arange(1, N_INST + 1); R["acuity_source"] = "mimic"
R[COLS + ["acuity_source"]].to_csv(OUT + "instance_60_reel.csv", index=False)

# ---------------- scenario equilibre (gravites tirees selon le PDF) ----------------
quota = {k: int(round(v * N_INST)) for k, v in TARGET.items()}; quota[3] += N_INST - sum(quota.values())
lab = np.concatenate([[k] * q for k, q in quota.items()]); rng.shuffle(lab)
E = R.copy(); E["acuity_mimic"] = R.acuity; E["acuity"] = lab; E["alpha_i"] = E.acuity.map(ALPHA)
E["d_i"] = [clip_d(a, BASE_D[a] * rng.lognormal(0, .3)) for a in E.acuity]
E["acuity_source"] = "synthetique_Prabhu2025"
E[COLS + ["acuity_source", "acuity_mimic"]].to_csv(OUT + "instance_60_equilibree.csv", index=False)

# ---------------- compatibilite e_ik ----------------
def eik(df):
    M_ = pd.DataFrame({int(k): [1 if (a > 2 or ok) else 0 for a in df.acuity]
                       for k, ok in zip(POSTES.k, POSTES.accepte_ESI_1_2)}, index=df.i); M_.index.name = "i"; return M_
eik(R).to_csv(OUT + "eik_instance_60_reel.csv"); eik(E).to_csv(OUT + "eik_instance_60_equilibree.csv")

# ---------------- controles ----------------
print(f"Passages fusionnes: {n0} | retenus: {len(P)} | exclus: {n0-len(P)} (acuity manquante ou sejour hors {STAY_MIN_OK} min)")
print("ESI (%) reel      :", (R.acuity.value_counts(normalize=True).sort_index()*100).round(0).to_dict())
print("ESI (%) equilibre :", (E.acuity.value_counts(normalize=True).sort_index()*100).round(0).to_dict())
for nom, df in [("reel", R), ("equilibre", E)]:
    cap = int(A.loc[:, df.a_i.min():].values.sum())
    print(f"{nom}: charge={df.d_i.sum()} capacite={cap} utilisation={df.d_i.sum()/cap:.0%} | a_i {df.a_i.min()}-{df.a_i.max()} | d_i {df.d_i.min()}-{df.d_i.max()}")
print("Postes actifs par periode: min", A.sum().min(), "max", A.sum().max())
