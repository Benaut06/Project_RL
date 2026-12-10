# Paramètres des fermetures (à modifier librement)
P_CLOSE = 0.15        # proba, à chaque pas de décision (10 s), qu'une nouvelle fermeture démarre
P_FULL = 0.9          # si fermeture : proba que TOUTES les voies soient fermées (sinon partielle)
DURATION = (60, 300)  # durée d'une fermeture, en secondes (min, max)
MAX_CLOSED = 2        # nombre max de routes touchées en même temps
SEED = 0

SUMO_CMD = "--device.rerouting.probability 1 --device.rerouting.period 20 --ignore-route-errors true --no-warnings true"