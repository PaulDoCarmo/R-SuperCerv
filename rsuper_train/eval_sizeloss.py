#!/usr/bin/env python3
"""Evalue les stage-2 supervision-rapports vs baselines stage-1 : Dice ICH/IVH/PHE sur
test RSNA + scans CHUM HELD-OUT (splits/reports_baseline0_test_ids.csv, ~10 scans).
Les modeles-rapports ont vu les scans CHUM du split train : ils ne sont jamais evalues dessus.
Baselines evaluees sur les memes scans, pour une comparaison a cas identiques.
But : la supervision-rapports (ancre + size-loss, ICH seul) ameliore/degrade/laisse neutre
l'ICH ? (IVH/PHE = temoins non supervises.)

Usage : python eval_sizeloss.py [PATTERN] [OUT_CSV]
  PATTERN : glob des dossiers exp/ich_ufo a evaluer (defaut 'rexp_*').
  Inclut toujours les baselines stage-1 (X5/X10/X25) pour comparaison.
  Checkpoint : fold_0_latest.pth de preference (val OFF), sinon fold_0_best.pth."""
import os, glob, sys, pandas as pd
from eval_ich3_gen import eval_model, D


def heldout_chum_ids():
    """IDs CHUM _0 du split test ; stop si le fichier manque ou si un ID est aussi dans le train."""
    test_f = f"{D}/splits/reports_baseline0_test_ids.csv"
    train_f = f"{D}/splits/reports_all_train_ids.csv"
    for f in (test_f, train_f):
        if not os.path.exists(f):
            sys.exit(f"Split file not found: {f} (see dataset_conversion/make_reports_split.py)")
    test, train = (set(pd.read_csv(f, dtype=str).BDMAP_ID) for f in (test_f, train_f))
    if test & train:
        sys.exit(f"{len(test & train)} CHUM test ids are also in the report training split ({train_f})")
    return test


def ckpt(dirp):
    for name in ("fold_0_latest.pth", "fold_0_best.pth"):
        p = os.path.join(dirp, name)
        if os.path.exists(p):
            return p
    return None


def main():
    pattern = sys.argv[1] if len(sys.argv) > 1 else "rexp_*"
    out = sys.argv[2] if len(sys.argv) > 2 else f"{D}/eval/reports_exp_eval.csv"
    chum_ids = heldout_chum_ids()

    models = {}
    for b in ("X5", "X10", "X25"):                     # baselines stage-1 (avant rapports)
        p = ckpt(f"{D}/exp/ich/ich3_stage1_{b}")
        if p:
            models[f"base_{b}"] = p
    for d in sorted(glob.glob(f"{D}/exp/ich_ufo/{pattern}")):   # experiences rapports
        p = ckpt(d)
        if p:
            models[os.path.basename(d)] = p

    rows = []
    for name, ck in models.items():
        print(f"=== eval {name}  ({os.path.basename(ck)}) ===", flush=True)
        rows += eval_model(name, ck, chum_ids=chum_ids)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)

    piv = df.groupby(["model", "cls", "domain"]).dice.median().reset_index()
    print("\n===== DICE MEDIAN (ICH = cible ; IVH/PHE = temoins non supervises ; CHUM = held-out) =====")
    for cl in ["ICH", "IVH", "PHE"]:
        print(f"\n--- {cl} ---")
        for name in models:
            r = piv[(piv.model == name) & (piv.cls == cl)]
            rsna = r[r.domain == "RSNA_test"].dice.values
            chum = r[r.domain == "CHUM_report"].dice.values
            if len(rsna) and len(chum):
                print(f"  {name:26s} RSNA={rsna[0]:.3f}  CHUM held-out={chum[0]:.3f}")
    print(f"\n-> {out}")
    print("Lecture : comparer chaque modele-rapports a sa baseline (base_X5/X10/X25). "
          "ICH en hausse = gain de la supervision-rapports ; ~egal = neutre ; en baisse = degrade.")


if __name__ == "__main__":
    os.makedirs(f"{D}/eval", exist_ok=True)
    main()
