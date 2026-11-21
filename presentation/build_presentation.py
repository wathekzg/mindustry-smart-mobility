"""
Construit presentation.html (un seul fichier, autonome) à partir des résultats.

À lancer APRÈS les trois scripts (simulation, ia_amazon, validation_solomon) :
    python presentation/build_presentation.py

Les chiffres des slides sont lus dans resultats/*.json et *.csv : si vous relancez une
simulation, il suffit de reconstruire la présentation pour la mettre à jour.
"""

import base64
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "resultats"
TEMPLATE = Path(__file__).resolve().parent / "template.html"
OUTPUT = ROOT / "presentation.html"


def fr(x, dec=0):
    """Nombre au format français : espace pour les milliers, virgule décimale."""
    s = f"{x:,.{dec}f}".replace(",", " ").replace(".", ",")
    return s


def pct(new, old):
    return f"{(new - old) / old * 100:+.0f} %".replace("-", "−") if old else "—"


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    V = {}
    # --- Simulation ---
    sim = json.load(open(RES / "synthese.json", encoding="utf-8"))
    S, O, A = (sim["summary"][k] for k in ("Sans IA", "Optimisation seule", "Avec IA"))
    decs = {"km": 0, "fuel": 1, "trips": 1, "stockouts": 1, "vehicles": 1, "late": 1, "cost": 0}
    for k, d in decs.items():
        V[f"S_{k}"], V[f"O_{k}"], V[f"A_{k}"] = fr(S[k], d), fr(O[k], d), fr(A[k], d)
        V[f"G_{k}"] = pct(A[k], S[k])
    imp = sim["impact_annuel"]
    V["I_tnd"] = fr(round(imp["economie_TND_par_an"], -2))
    V["I_fuel"] = fr(round(imp["carburant_L_par_an"], -2))
    V["I_km"] = fr(round(imp["km_par_an"], -3))
    V["I_co2"] = fr(imp["co2_tonnes_par_an"], 1)
    V["SIM_days"] = str(sim["jours_simules"])
    dm, tm = sim["demand_metrics"], sim["traffic_metrics"]
    V["D_naive"], V["D_ia"] = fr(dm["mae_naive"]), fr(dm["mae_ia"])
    V["T_naive"], V["T_ia"] = fr(tm["mape_naive"]) + " %", fr(tm["mape_ia"]) + " %"

    # --- Amazon ---
    amz_path = RES / "amazon_synthese.json"
    if amz_path.exists():
        amz = json.load(open(amz_path, encoding="utf-8"))
        r = amz["resultats"]
        V["AMZ_rows"] = fr(amz["nettoyage"]["lignes_utilisees"])
        V["AMZ_test"] = fr(amz["n_test"])
        V["AMZ_mae_lin"] = fr(r["Méthode classique (distance)"]["mae_min"])
        V["AMZ_mae_ia"] = fr(r["IA (gradient boosting)"]["mae_min"])
        V["AMZ_gain"] = "−" + fr(amz["reduction_erreur_ia_vs_classique_pct"]) + " %"
        V["AMZ_r2"] = fr(r["IA (gradient boosting)"]["r2"], 2)
        V["AMZ_jam"] = fr(amz["facteur_bouchons_vs_fluide"], 2)

    # --- Solomon ---
    sol_path = RES / "solomon_resultats.csv"
    if sol_path.exists():
        sol = pd.read_csv(sol_path)
        V["SOL_n"] = str(len(sol))
        same = sol[sol["vehicules_en_plus"] == 0]
        V["SOL_gap"] = f"{same['ecart_distance_pct'].mean():+.1f} %".replace(".", ",")
        V["SOL_samev"] = f"{len(same)} / {len(sol)}"
        V["SOL_opt"] = f"{(same['ecart_distance_pct'] < 0.1).sum()} / {len(sol)}"
        V["SOL_vehplus"] = fr(sol.loc[sol["vehicules_en_plus"] > 0, "vehicules_en_plus"].mean(), 1)
        V["SOL_tl"] = fr(sol["temps_s"].median())

    # --- Animation ---
    anim = json.load(open(RES / "animation_journee.json", encoding="utf-8"))
    V["ANIM_date"] = anim["date"]

    html = TEMPLATE.read_text(encoding="utf-8")
    for img in sorted(set(p.split("}}")[0] for p in html.split("{{IMG:")[1:])):
        f = RES / img
        if f.exists():
            data = "data:image/png;base64," + base64.b64encode(f.read_bytes()).decode()
        else:
            print(f"  ! image manquante : {img}")
            data = ""
        html = html.replace("{{IMG:" + img + "}}", data)
    html = html.replace("{{VALUES}}", json.dumps(V, ensure_ascii=False))
    html = html.replace("{{ANIM}}", json.dumps(anim, ensure_ascii=False, separators=(",", ":")))
    OUTPUT.write_text(html, encoding="utf-8")
    print(f"Présentation créée : {OUTPUT}  ({OUTPUT.stat().st_size / 1e6:.1f} Mo, {len(V)} valeurs)")


if __name__ == "__main__":
    main()
