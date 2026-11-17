# traffic-rl : contrôle de feux de circulation par RL avec perturbations



## Choix de modélisation

- **Agent** : 1 agent par carrefour (les feux d'un même carrefour sont coordonnés via les phases SUMO). Grille 3x3 = 9 agents.
- **Graphe** : 9 nœuds, 24 arêtes orientées (12 routes x 2 sens). Dans le tenseur renvoyé, on ajoute les arêtes inverses avec un flag de direction (entrante / sortante) : `edge_index` de forme `(2, 48)`.
- **Features d'arête** `[capacité, remplissage, place libre, direction]`, de forme `(48, 4)`.
- **Capacité** : valeur **virtuelle**, définie par sens dans `src/capacity.py`. SUMO ne l'impose pas, elle sert au graphe et aux features.
  - route fermée : capacité = 0 ;
  - fermeture partielle : capacité x (voies ouvertes / voies totales) ;
  - remplissage = véhicules arrêtés / capacité effective (0 si fermée).
- **Fermetures** : tirage aléatoire à chaque pas de décision (proba, durée, nombre max réglables). Les routes fermées sont uniquement des routes intérieures (entre deux carrefours). Rerouting activé pour que les véhicules contournent.

## Structure

```
projet_rl/
├── README.md
├── requirements.txt
├── data/sumo/              # réseau et trafic générés (non versionnés)
├── outputs/                # CSV, modèles, plots (non versionnés)
├── src/
│   ├── build_grid.py       # génère la grille SUMO (nœuds, arêtes, trafic)
│   ├── capacity.py         # capacités par sens
│   ├── config.py           # paramètres des fermetures + options SUMO
│   ├── closures.py         # fermetures de routes (totales / partielles)
│   ├── graph_obs.py        # graphe orienté + features d'arête
│   ├── env_graph.py        # wrapper : renvoie x, edge_index, edge_attr
│   ├── plot_map.py         # plot du réseau, des feux, des routes fermées
└── scripts/
    ├── check_net.py        # vérifie le nombre de carrefours à feux
    ├── run_random.py       # actions aléatoires
    ├── test_graph.py       # test du graphe pendant les fermetures
    ├── test_env_graph.py   # test du wrapper
    └── plot_snapshot.py    # captures PNG de l'état à des instants donnés
```

## Installation (Windows, PowerShell)

1. Installer **SUMO** (installeur `.msi`, version stable, développé ici avec 1.28.0). Vérifier :
   ```powershell
   echo $env:SUMO_HOME
   sumo --version
   ```
2. Python **3.11** :
   ```powershell
   py -3.11 -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. **Piège connu** : avec un PettingZoo récent, sumo-rl plante (`TypeError: 'module' object is not callable`). Nous avons installé `pettingzoo==1.24.3`. 

Sous Linux / macOS : `export SUMO_HOME=/usr/share/sumo` (adapter), `source .venv/bin/activate`, et remplacer `netgenerate.exe` / `netconvert.exe` par `netgenerate` / `netconvert` dans `build_grid.py`.

## Utilisation

Toutes les commandes se lancent **depuis la racine du projet**, venv activé.

```powershell
# 1. Générer la grille et le trafic
python src\build_grid.py
python scripts\check_net.py data\sumo\grid.net.xml     # attendu : 9 carrefours avec feux

# 2. Visualiser dans SUMO
sumo-gui -n data\sumo\grid.net.xml -r data\sumo\grid.rou.xml --delay 200 # changer le delay si besoin

# 3. Baselines
python scripts\run_random.py

# 4. Tests du graphe et du wrapper
python scripts\test_graph.py
python scripts\test_env_graph.py

# 5. Captures de l'état (PNG dans outputs\plots\)
python scripts\plot_snapshot.py
```

Les CSV de métriques (`system_mean_waiting_time`, `system_mean_speed`, ...) sont écrits dans `outputs/` au `reset()` suivant la fin d'un épisode.

## Paramètres réglables

| Quoi | Où |
|---|---|
| Taille de la grille, longueur des routes, vitesse, nombre de voies | `src/build_grid.py` (`N`, `L`, `SPEED`, `LANES`) |
| Demande de trafic | `src/build_grid.py` (appel à `randomTrips.py` : `-p`, `--fringe-factor`, `--seed`) |
| Capacité par sens | `src/capacity.py` (`DEFAULT_CAP`, `CAP`) |
| Proba, durée, nombre max, part de fermetures totales | `src/config.py` (`P_CLOSE`, `DURATION`, `MAX_CLOSED`, `P_FULL`) |
| Options SUMO (rerouting, erreurs de route) | `src/config.py` (`SUMO_CMD`) |

Après modification de `build_grid.py`, relancer la génération. Les capacités et les paramètres de fermeture ne demandent pas de régénérer le réseau.
