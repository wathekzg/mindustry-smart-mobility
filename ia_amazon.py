"""
MINDUSTRY 2.0 - Smart Mobility
IA de prédiction du temps de livraison sur données RÉELLES (Amazon Delivery Dataset)
==================================================================================

Source : https://www.kaggle.com/datasets/sujalsuthar/amazon-delivery-dataset (licence MIT)
43 739 livraisons dernier kilomètre en Inde (février - avril 2022).

Question : peut-on prévoir la durée d'une livraison AVANT le départ ?
On compare trois méthodes, évaluées sur les 2 dernières semaines (jamais vues) :
  1. Moyenne globale           : on annonce toujours la même durée
  2. Méthode classique          : durée = a + b x distance (vitesse moyenne)
  3. IA (gradient boosting)     : distance + heure + météo + trafic + véhicule + zone...

Lancement : python ia_amazon.py
Données   : data/amazon/amazon_delivery.csv
Résultats : resultats/amazon_*.png et resultats/amazon_synthese.json
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "amazon" / "amazon_delivery.csv"
OUT = HERE / "resultats"
TEST_FROM = "2022-03-24"  # évaluation sur les 2 dernières semaines

CATS = ["Weather", "Traffic", "Vehicle", "Area", "Category"]
NUMS = ["distance_km", "order_hour", "pickup_wait_min", "weekday", "Agent_Age", "Agent_Rating"]
FR = {"distance_km": "Distance", "order_hour": "Heure de commande", "pickup_wait_min": "Attente avant enlèvement",
      "weekday": "Jour de la semaine", "Agent_Age": "Âge du livreur", "Agent_Rating": "Note du livreur",
      "Weather": "Météo", "Traffic": "Trafic", "Vehicle": "Véhicule", "Area": "Zone", "Category": "Catégorie"}
COLORS = ["#9aa5b1", "#c0504d", "#2e7d5b"]


def haversine(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def load_and_clean():
    df = pd.read_csv(DATA)
    n0 = len(df)
    for c in CATS:
        df[c] = df[c].astype(str).str.strip()
    log = {"lignes_brutes": n0}
    bad_gps = (df["Store_Latitude"] < 1) | (df["Store_Longitude"] < 1)
    log["supprimees_gps_invalide"] = int(bad_gps.sum())
    df = df[~bad_gps]
    bad_cat = df["Weather"].isin(["nan", "NaN"]) | df["Traffic"].isin(["nan", "NaN"])
    log["supprimees_meteo_trafic_manquant"] = int(bad_cat.sum())
    df = df[~bad_cat].copy()

    df["distance_km"] = haversine(df["Store_Latitude"], df["Store_Longitude"],
                                  df["Drop_Latitude"], df["Drop_Longitude"])
    df["date"] = pd.to_datetime(df["Order_Date"])
    df["weekday"] = df["date"].dt.weekday
    order = pd.to_datetime(df["Order_Time"], format="%H:%M:%S", errors="coerce")
    pick = pd.to_datetime(df["Pickup_Time"], format="%H:%M:%S", errors="coerce")
    df["order_hour"] = order.dt.hour + order.dt.minute / 60
    df["pickup_wait_min"] = ((pick - order).dt.total_seconds() / 60) % 1440
    df["Agent_Rating"] = df["Agent_Rating"].fillna(df["Agent_Rating"].median())
    log["lignes_utilisees"] = len(df)
    return df, log


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    if not DATA.exists():
        sys.exit(f"Fichier introuvable : {DATA}\nTéléchargez le dataset sur Kaggle (voir README).")
    OUT.mkdir(exist_ok=True)
    df, log = load_and_clean()
    print(f"Données : {log['lignes_brutes']} lignes, {log['lignes_utilisees']} gardées "
          f"({log['supprimees_gps_invalide']} GPS invalides, "
          f"{log['supprimees_meteo_trafic_manquant']} sans météo/trafic)")

    train, test = df[df["date"] < TEST_FROM], df[df["date"] >= TEST_FROM]
    y_tr, y_te = train["Delivery_Time"], test["Delivery_Time"]

    # 1. Moyenne globale
    p_mean = np.full(len(test), y_tr.mean())
    # 2. Méthode classique : durée proportionnelle à la distance
    lin = LinearRegression().fit(train[["distance_km"]], y_tr)
    p_lin = lin.predict(test[["distance_km"]])
    # 3. IA
    X_tr = train[NUMS + CATS].copy()
    X_te = test[NUMS + CATS].copy()
    for c in CATS:
        cat = pd.CategoricalDtype(sorted(df[c].unique()))
        X_tr[c] = X_tr[c].astype(cat)
        X_te[c] = X_te[c].astype(cat)
    model = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05,
                                          categorical_features="from_dtype", random_state=0)
    model.fit(X_tr, y_tr)
    p_ia = model.predict(X_te)

    def metrics(p):
        err = np.abs(p - y_te.values)
        return {"mae_min": float(err.mean()), "r2": float(r2_score(y_te, p)),
                "pct_moins_20min": float((err <= 20).mean() * 100)}

    res = {"Moyenne globale": metrics(p_mean), "Méthode classique (distance)": metrics(p_lin),
           "IA (gradient boosting)": metrics(p_ia)}
    print(f"\nTest : {len(test)} livraisons du {TEST_FROM} au {test['date'].max():%Y-%m-%d}")
    print(f"{'Méthode':<32}{'Erreur moy.':>12}{'R²':>8}{'±20 min':>10}")
    for k, m in res.items():
        print(f"{k:<32}{m['mae_min']:>9.1f} min{m['r2']:>8.2f}{m['pct_moins_20min']:>9.0f}%")

    imp = permutation_importance(model, X_te, y_te, n_repeats=3, random_state=0,
                                 scoring="neg_mean_absolute_error")
    importance = pd.Series(imp.importances_mean, index=[FR[c] for c in NUMS + CATS]).sort_values()

    # Facteurs appris : durée moyenne relative selon trafic / météo (diagnostic)
    traffic = df.groupby("Traffic")["Delivery_Time"].mean().reindex(["Low", "Medium", "High", "Jam"])
    weather = df.groupby("Weather")["Delivery_Time"].mean().sort_values()

    # ---------- Graphiques ----------
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    ax = axes[0]
    names = ["Moyenne\nglobale", "Méthode classique\n(distance)", "IA"]
    vals = [m["mae_min"] for m in res.values()]
    bars = ax.bar(names, vals, color=COLORS)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f} min", ha="center", va="bottom", fontsize=11)
    ax.set_title("Erreur moyenne de prévision\n(livraisons jamais vues)", fontweight="bold")
    ax.set_ylabel("minutes"); ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    idx = np.random.default_rng(0).choice(len(test), 1500, replace=False)
    ax.scatter(y_te.values[idx], p_lin[idx], s=8, alpha=0.35, color=COLORS[1], label="Méthode classique")
    ax.scatter(y_te.values[idx], p_ia[idx], s=8, alpha=0.35, color=COLORS[2], label="IA")
    ax.plot([0, 270], [0, 270], "k-", lw=1)
    ax.set_xlim(0, 270); ax.set_ylim(0, 270)
    ax.set_xlabel("Durée réelle (min)"); ax.set_ylabel("Durée prévue (min)")
    ax.set_title("Prévu vs réel", fontweight="bold"); ax.legend(); ax.grid(alpha=0.2)

    ax = axes[2]
    ax.barh(importance.index, importance.values, color=COLORS[2])
    ax.set_title("Ce qui influence la durée\n(importance pour l'IA)", fontweight="bold")
    ax.set_xlabel("hausse de l'erreur si on retire la variable (min)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("IA n°2 entraînée sur 43 000 livraisons réelles (Amazon, Inde 2022)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "amazon_ia_prediction.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    labels_tr = {"Low": "Fluide", "Medium": "Moyen", "High": "Dense", "Jam": "Bouchons"}
    axes[0].bar([labels_tr[i] for i in traffic.index], traffic.values,
                color=["#2e7d5b", "#9aa5b1", "#e0a050", "#c0504d"])
    axes[0].set_title("Durée moyenne selon le trafic", fontweight="bold")
    labels_w = {"Sunny": "Soleil", "Windy": "Vent", "Stormy": "Orage", "Sandstorms": "Tempête de sable",
                "Fog": "Brouillard", "Cloudy": "Nuageux"}
    axes[1].bar([labels_w.get(i, i) for i in weather.index], weather.values, color="#4a78a8")
    axes[1].set_title("Durée moyenne selon la météo", fontweight="bold")
    for ax in axes:
        ax.set_ylabel("minutes"); ax.spines[["top", "right"]].set_visible(False)
        for p in ax.patches:
            ax.text(p.get_x() + p.get_width() / 2, p.get_height(), f"{p.get_height():.0f}",
                    ha="center", va="bottom")
    fig.suptitle("Diagnostic : causes des livraisons lentes (données Amazon)", fontsize=13, fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "amazon_causes.png", dpi=150); plt.close(fig)

    gain = (1 - res["IA (gradient boosting)"]["mae_min"] / res["Méthode classique (distance)"]["mae_min"]) * 100
    synth = {"nettoyage": log, "periode_test": [TEST_FROM, f"{test['date'].max():%Y-%m-%d}"],
             "n_test": len(test), "resultats": res, "reduction_erreur_ia_vs_classique_pct": gain,
             "importance_min": importance.sort_values(ascending=False).round(2).to_dict(),
             "duree_moyenne_par_trafic": traffic.round(1).to_dict(),
             "duree_moyenne_par_meteo": weather.round(1).to_dict(),
             "facteur_bouchons_vs_fluide": float(traffic["Jam"] / traffic["Low"])}
    json.dump(synth, open(OUT / "amazon_synthese.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nL'IA réduit l'erreur de {gain:.0f} % par rapport à la méthode classique.")
    print(f"Bouchons : livraisons {synth['facteur_bouchons_vs_fluide']:.2f}x plus longues qu'en trafic fluide.")
    print(f"Graphiques : {OUT / 'amazon_ia_prediction.png'} et {OUT / 'amazon_causes.png'}")


if __name__ == "__main__":
    main()
