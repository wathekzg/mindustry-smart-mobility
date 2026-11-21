"""
MINDUSTRY 2.0 - Smart Mobility
Validation d'OR-Tools sur le benchmark de référence Solomon (VRPTW, 100 clients)
==============================================================================

Source des instances : https://www.kaggle.com/datasets/masud7866/solomon-vrptw-benchmark
Meilleures solutions connues : SINTEF, https://www.sintef.no/projectweb/top/vrptw/100-customers/

Question : les tournées calculées par OR-Tools sont-elles proches des meilleures
solutions jamais trouvées par la recherche ?

Comme dans la littérature, l'objectif est hiérarchique : d'abord le minimum de
véhicules, puis la distance minimale (distances euclidiennes, vitesse 1).

Lancement : python validation_solomon.py                (56 instances, ~10 s chacune)
            python validation_solomon.py --time-limit 3 --instances C101 R101 RC101
Données   : data/solomon_dataset/<classe>/<instance>.csv
Résultats : resultats/solomon_resultats.csv et resultats/solomon_ecarts.png
"""

import argparse
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "solomon_dataset"
OUT = HERE / "resultats"
SCALE = 100  # OR-Tools travaille en entiers : distances x 100
N_VEHICLES = 25
CAPACITY = {"C1": 200, "C2": 700, "R1": 200, "R2": 1000, "RC1": 200, "RC2": 1000}

# Meilleures solutions connues (SINTEF) : véhicules, distance
BKS = {
    "C101": (10, 828.94), "C102": (10, 828.94), "C103": (10, 828.06), "C104": (10, 824.78),
    "C105": (10, 828.94), "C106": (10, 828.94), "C107": (10, 828.94), "C108": (10, 828.94),
    "C109": (10, 828.94),
    "C201": (3, 591.56), "C202": (3, 591.56), "C203": (3, 591.17), "C204": (3, 590.60),
    "C205": (3, 588.88), "C206": (3, 588.49), "C207": (3, 588.29), "C208": (3, 588.32),
    "R101": (19, 1650.80), "R102": (17, 1486.12), "R103": (13, 1292.68), "R104": (9, 1007.31),
    "R105": (14, 1377.11), "R106": (12, 1252.03), "R107": (10, 1104.66), "R108": (9, 960.88),
    "R109": (11, 1194.73), "R110": (10, 1118.84), "R111": (10, 1096.73), "R112": (9, 982.14),
    "R201": (4, 1252.37), "R202": (3, 1191.70), "R203": (3, 939.50), "R204": (2, 825.52),
    "R205": (3, 994.43), "R206": (3, 906.14), "R207": (2, 890.61), "R208": (2, 726.82),
    "R209": (3, 909.16), "R210": (3, 939.37), "R211": (2, 885.71),
    "RC101": (14, 1696.95), "RC102": (12, 1554.75), "RC103": (11, 1261.67), "RC104": (10, 1135.48),
    "RC105": (13, 1629.44), "RC106": (11, 1424.73), "RC107": (11, 1230.48), "RC108": (10, 1139.82),
    "RC201": (4, 1406.94), "RC202": (3, 1365.65), "RC203": (3, 1049.62), "RC204": (3, 798.46),
    "RC205": (4, 1297.65), "RC206": (3, 1146.32), "RC207": (3, 1061.14), "RC208": (3, 828.14),
}


def load(path):
    df = pd.read_csv(path, dtype=str)
    df.columns = ["id", "x", "y", "demand", "ready", "due", "service"]
    cols = list(df.columns)
    for k, c in enumerate(cols):
        for i in df.index:
            tokens = str(df.at[i, c]).split()
            if len(tokens) > 1 and k + 1 < len(cols):
                # Cellule corrompue dans la copie Kaggle, ex. C104 : "0.00 1" | "110"
                # = début du nombre suivant décalé -> ready 0, due 1110 (fichier original).
                nxt = cols[k + 1]
                fixed = "".join(tokens[1:]) + str(df.at[i, nxt]).strip()
                print(f"  ! {path.stem} client {df.at[i, 'id']} : cellule corrompue "
                      f"'{df.at[i, c]}' | '{df.at[i, nxt]}' -> {c}={tokens[0]}, {nxt}={fixed}")
                df.at[i, c], df.at[i, nxt] = tokens[0], fixed
    return df.apply(pd.to_numeric)


def solve(df, capacity, time_limit):
    n = len(df)
    xy = df[["x", "y"]].to_numpy(float)
    dist = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
    D = np.rint(dist * SCALE).astype(int)
    svc = (df["service"].to_numpy() * SCALE).astype(int)
    dem = df["demand"].astype(int).tolist()
    ready = (df["ready"].to_numpy() * SCALE).astype(int)
    due = (df["due"].to_numpy() * SCALE).astype(int)

    manager = pywrapcp.RoutingIndexManager(n, N_VEHICLES, 0)
    routing = pywrapcp.RoutingModel(manager)
    d_idx = routing.RegisterTransitCallback(
        lambda a, b: int(D[manager.IndexToNode(a), manager.IndexToNode(b)]))
    t_idx = routing.RegisterTransitCallback(
        lambda a, b: int(D[manager.IndexToNode(a), manager.IndexToNode(b)] + svc[manager.IndexToNode(a)]))
    q_idx = routing.RegisterUnaryTransitCallback(lambda a: dem[manager.IndexToNode(a)])

    routing.SetArcCostEvaluatorOfAllVehicles(d_idx)
    # Coût fixe très élevé : on minimise d'abord le nombre de véhicules
    routing.SetFixedCostOfAllVehicles(int(10_000 * SCALE))
    routing.AddDimensionWithVehicleCapacity(q_idx, 0, [capacity] * N_VEHICLES, True, "Capacity")
    routing.AddDimension(t_idx, int(due[0]), int(due[0]), False, "Time")
    tdim = routing.GetDimensionOrDie("Time")
    for node in range(1, n):
        tdim.CumulVar(manager.NodeToIndex(node)).SetRange(int(ready[node]), int(due[node]))
    for v in range(N_VEHICLES):
        tdim.CumulVar(routing.Start(v)).SetRange(int(ready[0]), int(due[0]))
        tdim.CumulVar(routing.End(v)).SetRange(int(ready[0]), int(due[0]))

    sol = None
    for strategy in (routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC,
                     routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION):
        params = pywrapcp.DefaultRoutingSearchParameters()
        params.first_solution_strategy = strategy
        params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        params.time_limit.FromMilliseconds(int(time_limit * 1000))
        sol = routing.SolveWithParameters(params)
        if sol is not None:
            break
    if sol is None:
        return None
    routes = []
    for v in range(N_VEHICLES):
        idx, r = routing.Start(v), []
        while not routing.IsEnd(idx):
            node = manager.IndexToNode(idx)
            if node:
                r.append(node)
            idx = sol.Value(routing.NextVar(idx))
        if r:
            routes.append(r)
    total = sum(dist[0, r[0]] + sum(dist[a, b] for a, b in zip(r, r[1:])) + dist[r[-1], 0] for r in routes)
    return len(routes), float(total), routes


def plot(res, time_limit):
    """Écart de distance PAR CLASSE, calculé seulement à nombre de véhicules égal au record
    (sinon on compare des solutions qui n'ont pas le même nombre de camions)."""
    same = res[res["vehicules_en_plus"] == 0]
    classes = sorted(res["classe"].unique())
    gap = same.groupby("classe")["ecart_distance_pct"].mean().reindex(classes)
    n_same = same.groupby("classe").size().reindex(classes, fill_value=0)
    n_all = res.groupby("classe").size().reindex(classes)
    veh = res.groupby("classe")["vehicules_en_plus"].mean().reindex(classes)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    vals = gap.fillna(0).values
    colors = ["#2e7d5b" if g <= 2 else "#e0a050" if g <= 5 else "#c0504d" for g in vals]
    bars = ax.bar(range(len(classes)), vals, color=colors)
    for b, c, g in zip(bars, classes, gap.values):
        txt = (f"{g:+.1f} %" if not np.isnan(g) else "—") + f"\n{n_same[c]}/{n_all[c]} à véh. égal"
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), txt, ha="center", va="bottom", fontsize=9.5)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("écart de distance vs record (%)")
    ax.set_title(f"OR-Tools vs meilleures solutions connues – Solomon, {len(res)} instances, "
                 f"{time_limit:.0f} s chacune\nÀ nombre de véhicules égal ({len(same)} instances) : "
                 f"écart moyen {same['ecart_distance_pct'].mean():+.1f} %", fontweight="bold")
    ax.set_ylim(min(0, np.nanmin(vals)) - 0.5, np.nanmax(vals) * 1.4 + 1)
    ax.spines[["top", "right"]].set_visible(False)
    labels = [f"{c}\n(+{v:.1f} véh. en moy.)" if v > 0 else c for c, v in zip(classes, veh.values)]
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(labels, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / "solomon_ecarts.png", dpi=150)
    plt.close(fig)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-limit", type=float, default=10.0, help="secondes par instance")
    ap.add_argument("--instances", nargs="*", help="ex. C101 R101 (défaut : toutes)")
    ap.add_argument("--plot-only", action="store_true", help="refaire le graphique depuis le CSV")
    args = ap.parse_args()
    if args.plot_only:
        plot(pd.read_csv(OUT / "solomon_resultats.csv"), 10)
        return
    if not DATA.exists():
        sys.exit(f"Dossier introuvable : {DATA}\nTéléchargez le benchmark sur Kaggle (voir README).")
    OUT.mkdir(exist_ok=True)

    files = sorted(DATA.glob("*/*.csv"))
    if args.instances:
        wanted = {i.upper() for i in args.instances}
        files = [f for f in files if f.stem.upper() in wanted]
    rows = []
    print(f"{'Instance':<8}{'Véh.':>6}{'Distance':>11}  |{'Véh. ref':>9}{'Dist. ref':>11}  |{'Écart':>8}")
    for f in files:
        name, cls = f.stem.upper(), f.parent.name
        t0 = time.time()
        res = solve(load(f), CAPACITY[cls], args.time_limit)
        bv, bd = BKS[name]
        if res is None:
            print(f"{name:<8} pas de solution trouvée")
            continue
        v, d, _ = res
        gap = (d - bd) / bd * 100
        rows.append({"instance": name, "classe": cls, "vehicules": v, "distance": round(d, 2),
                     "vehicules_ref": bv, "distance_ref": bd, "ecart_distance_pct": round(gap, 2),
                     "vehicules_en_plus": v - bv, "temps_s": round(time.time() - t0, 1)})
        print(f"{name:<8}{v:>6}{d:>11.2f}  |{bv:>9}{bd:>11.2f}  |{gap:>+7.1f}%")

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "solomon_resultats.csv", index=False, encoding="utf-8-sig")
    by_cls = res.groupby("classe").agg(ecart=("ecart_distance_pct", "mean"),
                                       veh_plus=("vehicules_en_plus", "mean"), n=("instance", "size"))
    same_v = res[res["vehicules_en_plus"] == 0]
    print("\nPar classe :")
    print(by_cls.round(2).to_string())
    print(f"\nÉcart moyen sur la distance : {res['ecart_distance_pct'].mean():+.1f} %")
    print(f"Instances avec le même nombre de véhicules que la référence : {len(same_v)}/{len(res)}")
    if len(same_v):
        print(f"  -> écart moyen sur ces instances : {same_v['ecart_distance_pct'].mean():+.1f} %")

    plot(res, args.time_limit)
    print(f"\nRésultats : {OUT / 'solomon_resultats.csv'} et {OUT / 'solomon_ecarts.png'}")


if __name__ == "__main__":
    main()
