# MINDUSTRY 2.0 – Smart Mobility : simulation sans IA vs avec IA

## Lancer
```bash
pip install -r requirements.txt
python mindustry_smart_mobility.py                # mois de juin complet (~4 min)
python mindustry_smart_mobility.py --days 5 --time-limit 1   # test rapide
```
Les résultats vont dans `resultats/` : `comparaison_kpi.png`, `carte_tournees.png`,
`precision_ia.png`, `resultats_par_jour.csv`, `synthese.json`.

## Cas étudié (données simulées)
Un distributeur de boissons livre chaque jour 60 points de vente du Grand Tunis
(supermarchés, cafés, épiceries) depuis un dépôt en zone industrielle sud.
Il utilise des fourgons de 1,5 t et chaque client a une fenêtre horaire de livraison.
On simule 17 mois d'historique, puis on teste sur le mois de juin 2026, où la chaleur fait monter la demande.

## Les 3 scénarios (mêmes jours, même demande réelle, même trafic réel)
| | Prévision de la demande | Temps de trajet | Construction des tournées |
|---|---|---|---|
| **Sans IA** | moyenne des 4 derniers mêmes jours de la semaine | 35 km/h constant | plus proche voisin (planificateur) |
| **Optimisation seule** | idem | idem | OR-Tools (VRP multi-voyages + fenêtres horaires) |
| **Avec IA** | **IA n°1** : gradient boosting (météo, promos, jour, fin de mois, historique) | **IA n°2** : gradient boosting entraîné sur l'historique GPS (heure, zone, pluie) | OR-Tools avec les prédictions, recalculées selon l'heure de passage |

Le scénario « Optimisation seule » sert à répondre à la question du jury :
**le gain vient-il de l'optimisation ou de l'IA ?**

## Modèle d'optimisation
C'est un CVRPTW multi-voyages : capacité, fenêtres horaires souples et rechargements au dépôt.
- **Objectif** : carburant + salaires + coût fixe des fourgons + pénalité de retard.
- **Rechargements** : modélisés comme des nœuds « dépôt » facultatifs de demande −capacité.
- **Résolution** : OR-Tools, recherche locale guidée, démarrage à chaud depuis la solution du planificateur.
- **Lien avec Gavish-Graves** : la consommation dépend de la charge transportée, c'est-à-dire du flot f_ij.

## Hypothèses (à adapter à votre cas réel)
| Paramètre | Valeur |
|---|---|
| Capacité d'un fourgon | 1 500 kg |
| Consommation | 10 L/100 km à vide, 15 L/100 km à pleine charge, plus un surcoût dans les bouchons |
| Prix du gasoil | 2,205 TND/L |
| Coût chauffeur | 8 TND/h |
| Coût fixe d'un fourgon | 70 TND/jour |
| Coût d'une livraison en retard | 15 TND |
| Émissions | 2,68 kg de CO₂ par litre |

Ces paramètres sont modifiables en tête du script (section 1).
