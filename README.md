# MINDUSTRY 2.0 – Smart Mobility : tournées de livraison sans IA vs avec IA

Le projet a trois briques, chacune avec sa propre source de données :

| Script | Rôle | Données |
|---|---|---|
| `ia_amazon.py` | **IA** : prédire la durée d'une livraison avant le départ | **Réelles** : Amazon Delivery (43 739 livraisons) |
| `validation_solomon.py` | **Validation** : OR-Tools comparé aux meilleures solutions connues | **Benchmark** : Solomon VRPTW (56 × 100 clients) |
| `mindustry_smart_mobility.py` | **Comparaison sans IA / avec IA** sur un mois, et gains chiffrés | **Simulées** : distributeur de 60 clients, Grand Tunis |

## Installation
```bash
pip install -r requirements.txt
```

### Télécharger les données (compte Kaggle gratuit)
1. **Amazon Delivery Dataset** : https://www.kaggle.com/datasets/sujalsuthar/amazon-delivery-dataset
   → placer `amazon_delivery.csv` dans `data/amazon/`
2. **Solomon VRPTW Benchmark** : https://www.kaggle.com/datasets/masud7866/solomon-vrptw-benchmark
   → décompresser pour obtenir `data/solomon_dataset/C1/C101.csv`, etc.

Le dossier `data/` n'est pas versionné.

## Lancer
```bash
python ia_amazon.py                      # ~30 s
python validation_solomon.py             # 56 instances x 10 s ≈ 10 min
python mindustry_smart_mobility.py       # mois de juin simulé, ~4 min
```
Tous les résultats vont dans `resultats/`.

## Présentation (pitch de 7 min)
Le fichier `presentation.html` contient 13 slides et une démo animée d'une journée de livraison, sans IA puis avec IA.
C'est un seul fichier autonome : il suffit de l'ouvrir dans Chrome ou Edge.

**Raccourcis :**
- `←` `→` : naviguer
- `F` : plein écran
- `N` : notes de l'orateur
- `Ctrl+P` : exporter en PDF

Pour reconstruire la présentation après avoir relancé les scripts, ou après avoir modifié `presentation/template.html` (noms de l'équipe, slide 1) :
```bash
python presentation/build_presentation.py
```

---

## 1. IA sur données réelles – `ia_amazon.py`
- **Nettoyage** : 3 693 lignes ont un GPS invalide (coordonnées à 0 ou négatives) et 49 n'ont ni météo ni trafic. Il reste 39 997 livraisons.
- **Validation temporelle** : l'IA est entraînée jusqu'au 23/03/2022, puis testée sur les 2 semaines suivantes, qu'elle n'a jamais vues.
- **Variables utilisées** : distance (calculée par haversine), heure, météo, trafic, véhicule, zone, catégorie, livreur.

| Méthode | Erreur moyenne | R² | Prévisions à ±20 min |
|---|---|---|---|
| Moyenne globale | 41,4 min | 0,00 | 31 % |
| Méthode classique (durée selon la distance) | 40,0 min | 0,08 | 30 % |
| **IA (gradient boosting)** | **17,3 min** | **0,82** | **65 %** |

Résultat : **l'erreur baisse de 57 %**. Les bouchons rendent les livraisons **1,46 fois plus longues** qu'en trafic fluide.
Graphiques : `amazon_ia_prediction.png`, `amazon_causes.png`.

Limite : dans ce dataset, les points de livraison sont générés par un décalage identique en latitude et en longitude. On l'utilise donc pour les **durées**, pas pour la géométrie des tournées.

## 2. Validation d'OR-Tools – `validation_solomon.py`
- **Instances** : les 56 instances de Solomon (100 clients, capacité, créneaux horaires stricts).
- **Objectif** : le même que dans la littérature, d'abord le minimum de véhicules, puis la distance minimale.
- **Référence** : les meilleures solutions connues publiées par SINTEF (https://www.sintef.no/projectweb/top/vrptw/100-customers/).

Résultats sur les 56 instances, avec 10 s de calcul par instance :

| Mesure | Résultat |
|---|---|
| Même nombre de véhicules que le record | **27 / 56** instances |
| Écart de distance à nombre de véhicules égal | **+2,9 %** en moyenne |
| Record égalé (écart < 0,1 %) | **13 / 56** (classes C1 et C2) |
| Autres instances | +1,3 véhicule en moyenne |

Le record a été établi par des algorithmes spécialisés, après de longues heures de calcul.
OR-Tools est excellent sur les clients regroupés (C1, C2) et plus faible sur la classe RC1.
Graphiques et données : `solomon_ecarts.png`, `solomon_resultats.csv`.

Note : dans la copie Kaggle, l'instance C104 contient une cellule corrompue (client 37).
Le script la répare automatiquement (ready = 0, due = 1110) et le signale à l'écran.

## 3. Simulation sans IA / avec IA – `mindustry_smart_mobility.py`
Un distributeur de boissons livre 60 points de vente du Grand Tunis, avec des fourgons de 1,5 t et des créneaux horaires.
On simule 17 mois d'historique, puis on teste sur juin 2026. Chaque jour, les trois scénarios affrontent la **même** demande réelle et le **même** trafic réel.

| | Prévision de la demande | Temps de trajet | Tournées |
|---|---|---|---|
| **Sans IA** | moyenne des 4 derniers mêmes jours | 35 km/h constant | plus proche voisin |
| **Optimisation seule** | idem | idem | OR-Tools (VRP multi-voyages + créneaux) |
| **Avec IA** | gradient boosting (météo, promos, jour…) | gradient boosting (heure, zone, pluie) | OR-Tools avec les prédictions |

| Indicateur (moyenne par jour) | Sans IA | Avec IA | Gain |
|---|---|---|---|
| Distance | 576 km | 454 km | −21 % |
| Carburant | 71 L | 57 L | −20 % |
| Ruptures de stock | 3,0 | 1,2 | −61 % |
| Livraisons en retard | 4,2 | 2,5 | −40 % |
| Coût total | 863 TND | 735 TND | −15 % |

Graphiques : `comparaison_kpi.png`, `carte_tournees.png`, `precision_ia.png`.

### Hypothèses (modifiables dans la section 1 du script)
| Paramètre | Valeur |
|---|---|
| Capacité d'un fourgon | 1 500 kg |
| Consommation | 10 L/100 km à vide, 15 L/100 km à pleine charge, plus un surcoût dans les bouchons |
| Prix du gasoil | 2,205 TND/L |
| Coût chauffeur | 8 TND/h |
| Coût fixe d'un fourgon | 70 TND/jour |
| Coût d'une livraison en retard | 15 TND |
| Émissions | 2,68 kg de CO₂ par litre |
