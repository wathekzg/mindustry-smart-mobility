"""
MINDUSTRY 2.0 - Sujet 2 : Smart Mobility
=========================================
Simulation de tournées de livraison : SANS IA  vs  AVEC IA.

Cas étudié (fictif mais réaliste) : un distributeur de boissons basé dans la
zone industrielle sud du Grand Tunis livre chaque jour 60 points de vente
(supermarchés, cafés, épiceries) avec une flotte de fourgons de 1,5 t.

Trois scénarios sont comparés sur les MÊMES jours, avec la MÊME demande réelle
et le MÊME trafic réel :

  A. Sans IA (pratique actuelle)
     - demande prévue = moyenne des 4 derniers mêmes jours de la semaine
     - temps de trajet = vitesse moyenne constante (35 km/h)
     - tournées construites "au plus proche voisin" par le planificateur

  B. Optimisation seule (sans IA)  -> sert à isoler l'apport de l'IA
     - mêmes prévisions naïves que A
     - tournées optimisées par OR-Tools (VRP capacité + fenêtres horaires)

  C. Avec IA
     - IA n°1 : prévision de la demande (gradient boosting) à partir de la
       météo prévue, des promotions, du jour, de la fin de mois, de l'historique
     - IA n°2 : prédiction des temps de trajet heure par heure (gradient
       boosting entraîné sur l'historique GPS) -> heures de pointe, pluie, zones
     - tournées optimisées par OR-Tools avec ces prédictions, en tenant compte
       de l'heure de passage (itérations "time-dependent")

Lancement :   python mindustry_smart_mobility.py
Options   :   --days 10  --time-limit 2
Résultats :   dossier ./resultats (CSV, JSON, graphiques PNG)
"""

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ortools.constraint_solver import pywrapcp, routing_enums_pb2
from sklearn.ensemble import HistGradientBoostingRegressor

# ---------------------------------------------------------------------------
# 1. PARAMÈTRES (hypothèses à présenter au jury)
# ---------------------------------------------------------------------------
SEED = 42
N_CLIENTS = 60
Q = 1500                # capacité d'un fourgon (kg)
LOAD_MARGIN = 1.10      # le fourgon est chargé avec 110 % de la demande prévue
N_VEHICLES = 10         # véhicules disponibles
START = 6 * 60 + 30     # départ du dépôt 06:30 (minutes depuis minuit)
END_DAY = 16 * 60 + 30  # fin de journée 16:30
RELOAD_TIME = 25        # temps de rechargement au dépôt (min)
ROAD_FACTOR = 1.3       # distance routière = 1,3 x distance à vol d'oiseau
FREE_SPEED = 55.0       # vitesse fluide (km/h)
NAIVE_SPEED = 35.0      # vitesse moyenne utilisée sans IA (km/h)
FUEL_PRICE = 2.205      # prix du gasoil (TND/L)
DRIVER_WAGE = 8.0       # coût chauffeur chargé (TND/h)
VEHICLE_DAY_COST = 70.0 # coût fixe d'un fourgon par jour (TND)
CO2_PER_L = 2.68        # kg de CO2 par litre de gasoil
LATE_PENALTY = 2.0      # pénalité de planification (TND par minute de retard)
LATE_DELIVERY_COST = 15.0  # coût d'une livraison en retard (vente perdue, pénalité client)

HIST_START, HIST_END = "2025-01-01", "2026-05-31"   # historique (entraînement)
TEST_START, TEST_END = "2026-06-01", "2026-06-30"   # mois simulé

ZONE_NAMES = ["Centre", "Couronne", "Périphérie"]
CONG = np.array([1.0, 0.6, 0.3])  # niveau de congestion par zone
TYPES = ["Supermarché", "Café/Resto", "Épicerie"]
TYPE_BASE = np.array([320.0, 70.0, 110.0])      # demande moyenne (kg/jour)
TYPE_TEMP = np.array([0.025, 0.050, 0.035])     # sensibilité à la chaleur
TYPE_TW = [(6 * 60 + 30, 9 * 60), (7 * 60, 9 * 60 + 30), (7 * 60 + 30, 12 * 60)]
WEEKDAY_FACTOR = {0: 0.95, 1: 0.90, 2: 0.95, 3: 1.00, 4: 1.10, 5: 1.25}

OUT = Path(__file__).resolve().parent / "resultats"


def service_time(kg):
    """Temps de service chez un client (min) : 8 min + déchargement."""
    return 8.0 + 0.03 * kg


def fuel_per_km(load, speed):
    """Conso (L/km) : 10 L/100 km à vide, 15 à pleine charge, +bouchons."""
    base = 0.10 + 0.05 * (load / Q)
    congestion = 1.0 + 0.5 * max(0.0, (35.0 - speed) / 35.0)
    return base * congestion


def true_speed(hour, zi, zj, rain, weekday):
    """Vitesse réelle (km/h) selon l'heure, les zones, la pluie et le jour."""
    c = (CONG[zi] + CONG[zj]) / 2
    peak = (np.exp(-((hour - 8.0) / 1.1) ** 2)
            + 0.8 * np.exp(-((hour - 17.5) / 1.2) ** 2)
            + 0.35 * np.exp(-((hour - 13.0) / 1.0) ** 2))
    v = FREE_SPEED * (1 - 0.62 * c * np.minimum(peak, 1.0))
    v = v * np.where(rain, 0.82, 1.0) * np.where(weekday == 5, 1.05, 1.0)
    return v


# ---------------------------------------------------------------------------
# 2. DONNÉES : géographie, météo, demande, historique GPS
# ---------------------------------------------------------------------------
def make_geography(rng):
    depot = np.array([3.0, -9.0])  # zone industrielle sud
    types = rng.choice(3, size=N_CLIENTS, p=[0.15, 0.30, 0.55])
    near = rng.random(N_CLIENTS) < 0.5
    r = np.where(near, rng.uniform(0, 5, N_CLIENTS), rng.uniform(4, 15, N_CLIENTS))
    th = rng.uniform(0, 2 * np.pi, N_CLIENTS)
    pts = np.vstack([depot, np.c_[r * np.cos(th), r * np.sin(th)]])
    radius = np.linalg.norm(pts, axis=1)
    zone = np.where(radius < 4, 0, np.where(radius < 9, 1, 2))
    diff = pts[:, None, :] - pts[None, :, :]
    dist = ROAD_FACTOR * np.linalg.norm(diff, axis=2)
    base = TYPE_BASE[types] * rng.lognormal(0, 0.3, N_CLIENTS)
    tw = np.array([TYPE_TW[t] for t in types], dtype=float)
    return dict(pts=pts, zone=zone, dist=dist, types=types, base=base, tw=tw)


def make_calendar(rng):
    days = pd.date_range(HIST_START, TEST_END, freq="D")
    days = days[days.weekday != 6]  # pas de livraison le dimanche
    doy = days.dayofyear.values
    temp = 19 + 9 * np.sin(2 * np.pi * (doy - 110) / 365) + rng.normal(0, 2.5, len(days))
    p_rain = 0.25 * (1 + np.cos(2 * np.pi * (doy - 15) / 365)) / 2 + 0.02
    rain = rng.random(len(days)) < p_rain
    cal = pd.DataFrame({
        "date": days, "weekday": days.weekday, "doy": doy,
        "temp": temp, "rain": rain,
        # météo PRÉVUE la veille (ce que l'IA connaît au moment de planifier)
        "temp_fc": temp + rng.normal(0, 1.5, len(days)),
        "rain_fc": np.where(rng.random(len(days)) < 0.85, rain, ~rain),
        "eom": (days.day >= 25) | (days.day <= 3),
    })
    return cal


def make_demand(geo, cal, rng):
    n_d = len(cal)
    rows = []
    for c in range(N_CLIENTS):
        t = geo["types"][c]
        promo = rng.random(n_d) < 0.08
        wf = cal["weekday"].map(WEEKDAY_FACTOR).values
        heat = np.maximum(0.4, 1 + TYPE_TEMP[t] * (cal["temp"].values - 22))
        d = (geo["base"][c] * wf * heat
             * np.where(promo, 1.45, 1.0)
             * np.where(cal["eom"].values, 1.10, 1.0)
             * np.where(cal["rain"].values, 0.90, 1.0)
             * rng.lognormal(0, 0.15, n_d))
        rows.append(pd.DataFrame({
            "date": cal["date"].values, "client": c, "type": t,
            "weekday": cal["weekday"].values, "doy": cal["doy"].values,
            "temp_fc": cal["temp_fc"].values, "rain_fc": cal["rain_fc"].values.astype(int),
            "eom": cal["eom"].values.astype(int), "promo": promo.astype(int),
            "demand": np.round(d),
        }))
    df = pd.concat(rows, ignore_index=True).sort_values(["client", "date"])
    g = df.groupby(["client", "weekday"])["demand"]
    df["lag_wd4"] = g.transform(lambda s: s.shift(1).rolling(4, min_periods=4).mean())
    gc = df.groupby("client")["demand"]
    df["lag1"] = gc.shift(1)
    df["roll6"] = gc.transform(lambda s: s.shift(1).rolling(6, min_periods=6).mean())
    df["doy_sin"] = np.sin(2 * np.pi * df["doy"] / 365)
    df["doy_cos"] = np.cos(2 * np.pi * df["doy"] / 365)
    return df.reset_index(drop=True)


def make_gps_history(geo, cal, rng, n_trips=40000):
    hist = cal[cal["date"] < TEST_START].reset_index(drop=True)
    n1 = N_CLIENTS + 1
    k = rng.integers(0, len(hist), n_trips)
    i = rng.integers(0, n1, n_trips)
    j = (i + rng.integers(1, n1, n_trips)) % n1
    hour = rng.uniform(6, 18, n_trips)
    rain = hist["rain"].values[k]
    wd = hist["weekday"].values[k]
    v = true_speed(hour, geo["zone"][i], geo["zone"][j], rain, wd) * rng.lognormal(0, 0.12, n_trips)
    return pd.DataFrame({
        "dist": geo["dist"][i, j], "zone_i": geo["zone"][i], "zone_j": geo["zone"][j],
        "hour": hour, "weekday": wd, "rain": hist["rain_fc"].values[k].astype(int),
        "speed": v,
    })


# ---------------------------------------------------------------------------
# 3. MODÈLES D'IA
# ---------------------------------------------------------------------------
DEMAND_FEATURES = ["client", "type", "weekday", "temp_fc", "rain_fc", "promo", "eom",
                   "doy_sin", "doy_cos", "lag_wd4", "lag1", "roll6"]
TRAFFIC_FEATURES = ["dist", "zone_i", "zone_j", "hour", "weekday", "rain"]


def train_demand_model(df):
    train = df[(df["date"] < TEST_START)].dropna(subset=["lag_wd4", "roll6", "lag1"])
    model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                          categorical_features=[0, 1], random_state=SEED)
    model.fit(train[DEMAND_FEATURES], train["demand"])
    return model


def train_traffic_model(gps, rng):
    idx = rng.permutation(len(gps))
    cut = int(0.8 * len(gps))
    tr, te = gps.iloc[idx[:cut]], gps.iloc[idx[cut:]]
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=SEED)
    model.fit(tr[TRAFFIC_FEATURES], tr["speed"])
    t_true = te["dist"] / te["speed"] * 60
    t_ml = te["dist"] / np.maximum(model.predict(te[TRAFFIC_FEATURES]), 5) * 60
    t_naive = te["dist"] / NAIVE_SPEED * 60
    mape = lambda p: float(np.mean(np.abs(p - t_true) / t_true) * 100)
    return model, {"mape_naive": mape(t_naive), "mape_ia": mape(t_ml),
                   "sample_true": t_true.values[:600].tolist(),
                   "sample_ml": t_ml.values[:600].tolist(),
                   "sample_naive": t_naive.values[:600].tolist()}


def predict_speed_matrix(model, geo, weekday, rain_fc):
    """Vitesse prédite par l'IA pour chaque arc et chaque heure (6h..16h)."""
    n1 = N_CLIENTS + 1
    I, J = np.meshgrid(np.arange(n1), np.arange(n1), indexing="ij")
    I, J = I.ravel(), J.ravel()
    mats = []
    for h in range(6, 17):
        X = pd.DataFrame({"dist": geo["dist"][I, J], "zone_i": geo["zone"][I],
                          "zone_j": geo["zone"][J], "hour": h + 0.5,
                          "weekday": weekday, "rain": int(rain_fc)})
        mats.append(np.maximum(model.predict(X), 5).reshape(n1, n1))
    return np.array(mats)  # forme (11, n1, n1)


# ---------------------------------------------------------------------------
# 4. FONCTIONS DE TEMPS DE TRAJET (naïve / IA / réelle)
# ---------------------------------------------------------------------------
def make_naive_travel(geo):
    return lambda i, j, t: geo["dist"][i, j] / NAIVE_SPEED * 60


def make_ai_travel(geo, speed_mats):
    def f(i, j, t):
        slot = min(max(int(t // 60), 6), 16) - 6
        return geo["dist"][i, j] / speed_mats[slot, i, j] * 60
    return f


def make_true_travel(geo, rain, weekday, noise):
    def f(i, j, t):
        h = t / 60
        v = float(true_speed(h, geo["zone"][i], geo["zone"][j], rain, weekday))
        v *= noise[i, j, min(int(h), 23)]
        return geo["dist"][i, j] / v * 60
    return f


# ---------------------------------------------------------------------------
# 5. PLANIFICATION DES TOURNÉES
# ---------------------------------------------------------------------------
def split_trips(route):
    """Découpe une tournée [a, b, 0, c, d] en voyages [[a, b], [c, d]] (0 = rechargement)."""
    trips, cur = [], []
    for j in route:
        if j == 0:
            if cur:
                trips.append(cur)
            cur = []
        else:
            cur.append(j)
    if cur:
        trips.append(cur)
    return trips


def join_trips(trips):
    out = []
    for k, t in enumerate(trips):
        if k:
            out.append(0)
        out.extend(t)
    return out


def plan_nearest_neighbor(geo, dem_fc, travel):
    """Planificateur humain : prochain client = le plus proche encore faisable.
    Quand le fourgon est plein, il repasse au dépôt (0) et repart si c'est encore utile."""
    cap = Q / LOAD_MARGIN
    unvisited = set(range(1, N_CLIENTS + 1))
    routes = []
    while unvisited:
        route, load, t, cur = [], 0.0, float(START), 0
        while True:
            best = None
            for j in unvisited:
                if load + dem_fc[j] > cap:
                    continue
                arr = max(t + travel(cur, j, t), geo["tw"][j - 1, 0])
                if arr > geo["tw"][j - 1, 1]:
                    continue
                if best is None or arr < best[0]:
                    best = (arr, j)
            if best is None:
                if load > 0 and unvisited:
                    t_back = t + travel(cur, 0, t) + RELOAD_TIME
                    if any(t_back + travel(0, j, t_back) <= geo["tw"][j - 1, 1] for j in unvisited):
                        route.append(0)
                        t, cur, load = t_back, 0, 0.0
                        continue
                break
            arr, j = best
            route.append(j)
            load += dem_fc[j]
            t = arr + service_time(dem_fc[j])
            cur = j
            unvisited.remove(j)
        route = join_trips(split_trips(route))
        if not route:  # aucun client faisable : on prend le plus urgent
            j = min(unvisited, key=lambda c: geo["tw"][c - 1, 1])
            route = [j]
            unvisited.remove(j)
        routes.append(route)
    return routes


def plan_ortools(geo, dem_fc, tmat, time_limit, tmat_reload=None, init_routes=None,
                 n_reload=2 * N_VEHICLES):
    """VRP multi-voyages : capacité + fenêtres horaires souples + rechargements au dépôt.
    Les rechargements sont des copies du dépôt, facultatives, de demande -capacité
    (technique « reload » d'OR-Tools)."""
    n1 = N_CLIENTS + 1
    cap = int(Q / LOAD_MARGIN)
    L = np.array(list(range(n1)) + [0] * n_reload)  # lieu physique de chaque nœud
    nn = len(L)
    dem = [0] + [int(round(dem_fc[i])) for i in range(1, n1)] + [-cap] * n_reload
    svc = [0.0] + [service_time(dem_fc[i]) for i in range(1, n1)] + [RELOAD_TIME] * n_reload
    tm = tmat[np.ix_(L, L)].copy()
    if tmat_reload is not None:
        tm[n1:, :] = tmat_reload[L][None, :]
    T = np.rint(tm).astype(int)
    avg_fuel_tnd_km = 0.125 * FUEL_PRICE
    cost = np.rint(1000 * (geo["dist"][np.ix_(L, L)] * avg_fuel_tnd_km
                           + tm / 60 * DRIVER_WAGE)).astype(int)

    manager = pywrapcp.RoutingIndexManager(nn, N_VEHICLES, 0)
    routing = pywrapcp.RoutingModel(manager)

    def time_cb(a, b):
        i, j = manager.IndexToNode(a), manager.IndexToNode(b)
        return int(T[i, j] + round(svc[i]))

    def cost_cb(a, b):
        return int(cost[manager.IndexToNode(a), manager.IndexToNode(b)])

    def dem_cb(a):
        return dem[manager.IndexToNode(a)]

    t_idx = routing.RegisterTransitCallback(time_cb)
    c_idx = routing.RegisterTransitCallback(cost_cb)
    d_idx = routing.RegisterUnaryTransitCallback(dem_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(c_idx)
    routing.SetFixedCostOfAllVehicles(int(VEHICLE_DAY_COST * 1000))

    routing.AddDimension(t_idx, 90, END_DAY, False, "Time")
    tdim = routing.GetDimensionOrDie("Time")
    for node in range(1, n1):
        idx = manager.NodeToIndex(node)
        tdim.CumulVar(idx).SetMin(int(geo["tw"][node - 1, 0]))
        tdim.SetCumulVarSoftUpperBound(idx, int(geo["tw"][node - 1, 1]), int(LATE_PENALTY * 1000))
    for v in range(N_VEHICLES):
        tdim.CumulVar(routing.Start(v)).SetRange(START, START)

    routing.AddDimension(d_idx, cap, cap, True, "Capacity")
    cdim = routing.GetDimensionOrDie("Capacity")
    for node in range(1, n1):
        cdim.SlackVar(manager.NodeToIndex(node)).SetValue(0)
    for node in range(n1, nn):
        routing.AddDisjunction([manager.NodeToIndex(node)], 0)  # rechargement facultatif

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.FromMilliseconds(int(time_limit * 1000))

    # Démarrage à chaud : on part de la solution du planificateur (plus proche
    # voisin) et OR-Tools ne peut que l'améliorer.
    sol = None
    if init_routes is not None and len(init_routes) <= N_VEHICLES:
        next_reload, init = n1, []
        for r in init_routes:
            seq = []
            for j in r:
                if j == 0:
                    seq.append(next_reload)
                    next_reload += 1
                else:
                    seq.append(j)
            init.append([manager.NodeToIndex(k) for k in seq])
        init += [[] for _ in range(N_VEHICLES - len(init))]
        if next_reload <= nn:
            routing.CloseModelWithParameters(params)
            assignment = routing.ReadAssignmentFromRoutes(init, True)
            if assignment is not None:
                sol = routing.SolveFromAssignmentWithParameters(assignment, params)
    if sol is None:
        sol = routing.SolveWithParameters(params)
    if sol is None:
        return init_routes
    routes = []
    for v in range(N_VEHICLES):
        idx = routing.Start(v)
        r = []
        while not routing.IsEnd(idx):
            node = manager.IndexToNode(idx)
            if node != 0:
                r.append(int(L[node]))
            idx = sol.Value(routing.NextVar(idx))
        r = join_trips(split_trips(r))
        if r:
            routes.append(r)
    return routes


def plan_ai(geo, dem_fc, travel_ai, time_limit, iters=3):
    """OR-Tools + temps prédits par l'IA, recalculés selon l'heure de passage."""
    n1 = N_CLIENTS + 1
    dep = np.full(n1, 8 * 60.0)  # 1re itération : on suppose un passage vers 8h
    dep[0] = START
    t_reload = 10 * 60.0
    init = plan_nearest_neighbor(geo, dem_fc, travel_ai)
    ev = execute(geo, init, dem_fc, dem_fc, travel_ai)
    best, best_score = init, ev["cost"] + LATE_PENALTY * ev["late_min"]
    for _ in range(iters):
        tmat = np.array([[travel_ai(i, j, dep[i]) if i != j else 0.0 for j in range(n1)]
                         for i in range(n1)])
        trel = np.array([travel_ai(0, j, t_reload) if j else 0.0 for j in range(n1)])
        routes = plan_ortools(geo, dem_fc, tmat, time_limit, tmat_reload=trel, init_routes=best)
        if routes is None:
            continue
        ev = execute(geo, routes, dem_fc, dem_fc, travel_ai)
        score = ev["cost"] + LATE_PENALTY * ev["late_min"]
        if score < best_score:
            best, best_score = routes, score
        dep = ev["dep"]
        dep[0] = START
        if ev["reload_dep"]:
            t_reload = float(np.mean(ev["reload_dep"]))
    return best


# ---------------------------------------------------------------------------
# 6. EXÉCUTION D'UNE JOURNÉE (avec la demande et le trafic RÉELS)
# ---------------------------------------------------------------------------
def execute(geo, routes, dem_plan, dem_real, travel, trace=None):
    """trace : si c'est une liste, on y ajoute les événements de chaque fourgon (animation)."""
    n1 = N_CLIENTS + 1
    km = fuel = drive_min = late_min = work_h = 0.0
    trips = late = stockouts = 0
    dep = np.full(n1, float(START))
    arrivals, reload_dep = {}, []

    def drive(a, b, t, stock):
        tt = travel(a, b, t)
        d = geo["dist"][a, b]
        v = d / tt * 60 if tt > 0 else FREE_SPEED
        if trace is not None:
            ev.append(["d", int(a), int(b), round(t, 1), round(t + tt, 1), round(d, 2)])
        return t + tt, d, d * fuel_per_km(stock, v), tt

    for route in routes:
        ev = []
        if trace is not None:
            trace.append(ev)
        t, cur, stock = float(START), 0, 0.0
        for k, seg in enumerate(split_trips(route)):
            if k > 0:  # rechargement PLANIFIÉ
                t, d, f, tt = drive(cur, 0, t, stock)
                km += d; fuel += f; drive_min += tt
                t += RELOAD_TIME
                ev.append(["r", round(t - RELOAD_TIME, 1), round(t, 1), 0])
                cur = 0
                reload_dep.append(t)
            trips += 1
            stock = min(Q, LOAD_MARGIN * sum(dem_plan[j] for j in seg))
            for j in seg:
                if stock < dem_real[j]:  # rupture de stock IMPRÉVUE -> retour au dépôt
                    t, d, f, tt = drive(cur, 0, t, stock)
                    km += d; fuel += f; drive_min += tt
                    t += RELOAD_TIME
                    ev.append(["r", round(t - RELOAD_TIME, 1), round(t, 1), 1])
                    stock = Q
                    cur = 0
                    trips += 1
                    stockouts += 1
                t, d, f, tt = drive(cur, j, t, stock)
                km += d; fuel += f; drive_min += tt
                t = max(t, geo["tw"][j - 1, 0])
                arrivals[j] = t
                if t > geo["tw"][j - 1, 1] + 0.5:
                    late += 1
                    late_min += t - geo["tw"][j - 1, 1]
                ev.append(["s", int(j), round(t, 1), round(t + service_time(dem_real[j]), 1),
                           int(t > geo["tw"][j - 1, 1] + 0.5)])
                t += service_time(dem_real[j])
                stock -= dem_real[j]
                dep[j] = t
                cur = j
        t, d, f, tt = drive(cur, 0, t, stock)
        km += d; fuel += f; drive_min += tt
        work_h += (t - START) / 60

    vehicles = len(routes)
    cost = (fuel * FUEL_PRICE + work_h * DRIVER_WAGE + vehicles * VEHICLE_DAY_COST
            + late * LATE_DELIVERY_COST)
    return {"km": km, "fuel": fuel, "co2": fuel * CO2_PER_L, "trips": trips,
            "stockouts": stockouts, "vehicles": vehicles, "late": late, "late_min": late_min,
            "on_time_pct": 100 * (1 - late / N_CLIENTS), "work_h": work_h,
            "drive_h": drive_min / 60, "cost": cost, "dep": dep, "arrivals": arrivals,
            "reload_dep": reload_dep}


# ---------------------------------------------------------------------------
# 7. GRAPHIQUES
# ---------------------------------------------------------------------------
SCEN = ["Sans IA", "Optimisation seule", "Avec IA"]
COLORS = ["#c0504d", "#9aa5b1", "#2e7d5b"]


def plot_kpis(summary, path):
    kpis = [("km", "Distance (km/jour)"), ("fuel", "Carburant (L/jour)"),
            ("trips", "Départs du dépôt (/jour)"), ("late", "Livraisons en retard (/jour)"),
            ("cost", "Coût total (TND/jour)"), ("co2", "CO₂ (kg/jour)")]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ax, (k, title) in zip(axes.ravel(), kpis):
        vals = [summary[s][k] for s in SCEN]
        bars = ax.bar(SCEN, vals, color=COLORS)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=9)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,.1f}".replace(",", " "),
                    ha="center", va="bottom", fontsize=10)
        if vals[0] > 0:
            gain = (vals[2] - vals[0]) / vals[0] * 100
            ax.text(0.98, 0.95, f"IA vs sans IA : {gain:+.0f} %", transform=ax.transAxes,
                    ha="right", va="top", fontsize=10, color=COLORS[2], fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.25 if max(vals) > 0 else 1)
    fig.suptitle("MINDUSTRY 2.0 – Smart Mobility : moyenne par jour sur le mois simulé",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_routes(geo, day_label, plans, results, path):
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.5))
    cmap = plt.get_cmap("tab10")
    for ax, name in zip(axes, ["Sans IA", "Avec IA"]):
        for r, ls in [(4, "-"), (9, "--")]:
            ax.add_patch(plt.Circle((0, 0), r, fill=r == 4, alpha=0.08 if r == 4 else 0.5,
                                    color="#c0504d" if r == 4 else "#888", ls=ls))
        ax.text(0, 3.3, "Centre-ville\n(congestion forte)", ha="center", fontsize=8, color="#c0504d")
        pts = geo["pts"]
        for k, route in enumerate(plans[name]):
            seq = [0] + route + [0]
            ax.plot(pts[seq, 0], pts[seq, 1], "-", color=cmap(k % 10), lw=1.8, alpha=0.85)
        late_nodes = [j for j, t in results[name]["arrivals"].items()
                      if t > geo["tw"][j - 1, 1] + 0.5]
        ax.scatter(pts[1:, 0], pts[1:, 1], s=28, c="#333", zorder=3)
        if late_nodes:
            ax.scatter(pts[late_nodes, 0], pts[late_nodes, 1], s=140, marker="x",
                       c="red", zorder=4, linewidths=2.5, label="Livraison en retard")
            ax.legend(loc="lower left")
        ax.scatter(*pts[0], s=220, marker="s", c="black", zorder=5)
        ax.annotate("Dépôt", pts[0], textcoords="offset points", xytext=(8, -4))
        res = results[name]
        ax.set_title(f"{name}\n{res['vehicles']} fourgons · {res['trips']} départs · "
                     f"{res['km']:.0f} km · {res['late']} retards · {res['cost']:.0f} TND",
                     fontsize=11, fontweight="bold")
        ax.set_aspect("equal")
        ax.set_xlim(-16, 16); ax.set_ylim(-16, 16)
        ax.set_xlabel("km"); ax.grid(alpha=0.2)
    fig.suptitle(f"Tournées du {day_label}", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ai_accuracy(daily_dem, traffic_metrics, demand_metrics, path):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    ax = axes[0]
    x = np.arange(len(daily_dem))
    ax.plot(x, daily_dem["reel"], "-o", color="black", label="Demande réelle", lw=2)
    ax.plot(x, daily_dem["naive"], "--s", color=COLORS[0], label="Prévision sans IA")
    ax.plot(x, daily_dem["ia"], "-^", color=COLORS[2], label="Prévision IA")
    ax.set_xticks(x[::2])
    ax.set_xticklabels(daily_dem["date"].dt.strftime("%d/%m")[::2], rotation=45)
    ax.set_ylabel("kg / jour (60 clients)")
    ax.set_title(f"IA n°1 – Prévision de la demande\nErreur moyenne par client : "
                 f"sans IA {demand_metrics['mae_naive']:.0f} kg · IA {demand_metrics['mae_ia']:.0f} kg",
                 fontweight="bold")
    ax.legend(); ax.grid(alpha=0.2)

    ax = axes[1]
    tt = np.array(traffic_metrics["sample_true"])
    ax.scatter(tt, traffic_metrics["sample_naive"], s=10, alpha=0.5, color=COLORS[0],
               label=f"Sans IA (35 km/h) – erreur {traffic_metrics['mape_naive']:.0f} %")
    ax.scatter(tt, traffic_metrics["sample_ml"], s=10, alpha=0.5, color=COLORS[2],
               label=f"IA – erreur {traffic_metrics['mape_ia']:.0f} %")
    m = float(np.percentile(tt, 99))
    ax.plot([0, m], [0, m], "k-", lw=1)
    ax.set_xlim(0, m); ax.set_ylim(0, m)
    ax.set_xlabel("Temps de trajet réel (min)"); ax.set_ylabel("Temps prévu (min)")
    ax.set_title("IA n°2 – Prédiction des temps de trajet", fontweight="bold")
    ax.legend(); ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 8. PROGRAMME PRINCIPAL
# ---------------------------------------------------------------------------
def main():
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=None, help="nombre de jours simulés (défaut : tout juin)")
    ap.add_argument("--time-limit", type=float, default=2.0, help="secondes par résolution OR-Tools")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    print("1) Génération des données (clients, météo, 17 mois d'historique)...")
    geo = make_geography(rng)
    cal = make_calendar(rng)
    df = make_demand(geo, cal, rng)
    gps = make_gps_history(geo, cal, rng)

    print("2) Entraînement des modèles d'IA...")
    dem_model = train_demand_model(df)
    traffic_model, traffic_metrics = train_traffic_model(gps, rng)

    test = df[(df["date"] >= TEST_START) & (df["date"] <= TEST_END)].copy()
    test["fc_naive"] = test["lag_wd4"]
    test["fc_ia"] = np.maximum(dem_model.predict(test[DEMAND_FEATURES]), 0)
    demand_metrics = {
        "mae_naive": float(np.mean(np.abs(test["fc_naive"] - test["demand"]))),
        "mae_ia": float(np.mean(np.abs(test["fc_ia"] - test["demand"]))),
    }
    print(f"   Demande  : erreur moyenne/client  sans IA {demand_metrics['mae_naive']:.1f} kg"
          f"  |  IA {demand_metrics['mae_ia']:.1f} kg")
    print(f"   Trafic   : erreur temps de trajet sans IA {traffic_metrics['mape_naive']:.1f} %"
          f"  |  IA {traffic_metrics['mape_ia']:.1f} %")

    dates = sorted(test["date"].unique())
    if args.days:
        dates = dates[: args.days]
    cal_idx = cal.set_index("date")

    print(f"3) Simulation de {len(dates)} jours de livraison (3 scénarios)...")
    rows, plans_by_day, res_by_day, ctx_by_day = [], {}, {}, {}
    for d in dates:
        day = test[test["date"] == d].sort_values("client")
        real = np.r_[0, day["demand"].values]
        fc_naive = np.r_[0, day["fc_naive"].values]
        fc_ia = np.r_[0, day["fc_ia"].values]
        c = cal_idx.loc[d]
        wd, rain = int(c["weekday"]), bool(c["rain"])
        noise = np.random.default_rng(int(pd.Timestamp(d).strftime("%Y%m%d"))).lognormal(
            0, 0.12, (N_CLIENTS + 1, N_CLIENTS + 1, 24))
        travel_true = make_true_travel(geo, rain, wd, noise)
        travel_naive = make_naive_travel(geo)
        speeds = predict_speed_matrix(traffic_model, geo, wd, bool(c["rain_fc"]))
        travel_ai = make_ai_travel(geo, speeds)

        n1 = N_CLIENTS + 1
        tmat_naive = np.array([[travel_naive(i, j, 0) for j in range(n1)] for i in range(n1)])
        plan_nn = plan_nearest_neighbor(geo, fc_naive, travel_naive)
        plans = {
            "Sans IA": plan_nn,
            "Optimisation seule": plan_ortools(geo, fc_naive, tmat_naive, args.time_limit,
                                               init_routes=plan_nn),
            "Avec IA": plan_ai(geo, fc_ia, travel_ai, args.time_limit),
        }
        fc_used = {"Sans IA": fc_naive, "Optimisation seule": fc_naive, "Avec IA": fc_ia}
        res = {s: execute(geo, plans[s], fc_used[s], real, travel_true) for s in SCEN}
        label = pd.Timestamp(d).strftime("%d/%m/%Y")
        plans_by_day[label], res_by_day[label] = plans, res
        ctx_by_day[label] = (fc_used, real, travel_true)
        for s in SCEN:
            r = {k: v for k, v in res[s].items() if k not in ("dep", "arrivals", "reload_dep")}
            rows.append({"date": label, "scenario": s, "pluie": rain, **r})
        print(f"   {label}  coût : " + "  |  ".join(f"{s} {res[s]['cost']:.0f} TND" for s in SCEN))

    daily = pd.DataFrame(rows)
    daily.to_csv(OUT / "resultats_par_jour.csv", index=False, encoding="utf-8-sig")
    kcols = ["km", "fuel", "co2", "trips", "stockouts", "vehicles", "late", "late_min", "on_time_pct",
             "work_h", "drive_h", "cost"]
    summary = {s: daily[daily["scenario"] == s][kcols].mean().to_dict() for s in SCEN}

    # Jour représentatif pour la carte : gain IA proche de la médiane
    piv = daily.pivot(index="date", columns="scenario", values="cost")
    gain = piv["Sans IA"] - piv["Avec IA"]
    rep_day = (gain - gain.median()).abs().idxmin()
    plot_routes(geo, rep_day, plans_by_day[rep_day], res_by_day[rep_day], OUT / "carte_tournees.png")

    # Trajets détaillés du jour représentatif -> animation de la présentation
    fc_used, real, travel_true = ctx_by_day[rep_day]
    anim = {"date": rep_day, "start": START, "depot": geo["pts"][0].round(3).tolist(),
            "clients": [{"id": j, "xy": geo["pts"][j].round(3).tolist(), "type": int(geo["types"][j - 1]),
                         "tw": geo["tw"][j - 1].tolist()} for j in range(1, N_CLIENTS + 1)],
            "scenarios": {}}
    for s in ("Sans IA", "Avec IA"):
        tr = []
        r = execute(geo, plans_by_day[rep_day][s], fc_used[s], real, travel_true, trace=tr)
        anim["scenarios"][s] = {"vans": tr, "kpi": {k: round(float(r[k]), 1) for k in
                                ("km", "fuel", "trips", "vehicles", "late", "cost", "stockouts")}}
    json.dump(anim, open(OUT / "animation_journee.json", "w", encoding="utf-8"), ensure_ascii=False)
    plot_kpis(summary, OUT / "comparaison_kpi.png")
    dd = test[test["date"].isin(dates)].groupby("date")[["demand", "fc_naive", "fc_ia"]].sum()
    dd = dd.reset_index().rename(columns={"demand": "reel", "fc_naive": "naive", "fc_ia": "ia"})
    plot_ai_accuracy(dd, traffic_metrics, demand_metrics, OUT / "precision_ia.png")

    working_days_year = 306
    a, c_ = summary["Sans IA"], summary["Avec IA"]
    impact = {
        "economie_TND_par_jour": a["cost"] - c_["cost"],
        "economie_TND_par_an": (a["cost"] - c_["cost"]) * working_days_year,
        "carburant_L_par_an": (a["fuel"] - c_["fuel"]) * working_days_year,
        "co2_tonnes_par_an": (a["co2"] - c_["co2"]) * working_days_year / 1000,
        "km_par_an": (a["km"] - c_["km"]) * working_days_year,
    }
    json.dump({"summary": summary, "impact_annuel": impact, "demand_metrics": demand_metrics,
               "traffic_metrics": {k: v for k, v in traffic_metrics.items() if not k.startswith("sample")},
               "jours_simules": len(dates), "jour_carte": rep_day},
              open(OUT / "synthese.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # Tableau final
    labels = {"km": "Distance (km)", "fuel": "Carburant (L)", "co2": "CO2 (kg)",
              "trips": "Départs du dépôt", "stockouts": "Ruptures de stock",
              "vehicles": "Fourgons utilisés",
              "late": "Livraisons en retard", "late_min": "Minutes de retard",
              "on_time_pct": "Taux à l'heure (%)", "work_h": "Heures chauffeurs",
              "cost": "Coût total (TND)"}
    print("\n" + "=" * 78)
    print(f"RÉSULTATS – moyenne par jour sur {len(dates)} jours")
    print("=" * 78)
    print(f"{'Indicateur':<24}{'Sans IA':>12}{'Optim. seule':>14}{'Avec IA':>12}{'Gain IA':>12}")
    for k, lab in labels.items():
        va, vb, vc = summary["Sans IA"][k], summary["Optimisation seule"][k], summary["Avec IA"][k]
        g = (vc - va) / va * 100 if va else 0.0
        print(f"{lab:<24}{va:>12.1f}{vb:>14.1f}{vc:>12.1f}{g:>11.0f}%")
    print("-" * 78)
    print(f"Impact annuel estimé ({working_days_year} jours ouvrés) :")
    print(f"  Économie        : {impact['economie_TND_par_an']:,.0f} TND".replace(",", " "))
    print(f"  Carburant       : {impact['carburant_L_par_an']:,.0f} L".replace(",", " "))
    print(f"  Distance        : {impact['km_par_an']:,.0f} km".replace(",", " "))
    print(f"  CO2 évité       : {impact['co2_tonnes_par_an']:.1f} t")
    print(f"\nFichiers dans : {OUT}   ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
