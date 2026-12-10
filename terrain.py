import numpy as np
import foret as f

TABLE_INFLAMMABILITE = np.array(
    [f.INFLAMMABILITE[t] for t in range(len(f.INFLAMMABILITE))],
    dtype=float,
)


def grille_depuis_vegetation(vegetation):
    """Grille d'états initiale: ARBRE sur les cases combustibles, VIDE ailleurs."""
    infl = TABLE_INFLAMMABILITE[vegetation]
    return np.where(infl > 0, f.ARBRE, f.VIDE)


def creer_etat_terrain(vegetation, altitude, taille_case):
    """État complet à partir d'une carte de végétation, d'un relief et de la taille des cases."""
    grille = grille_depuis_vegetation(vegetation)
    etat = f.creer_etat(grille)
    etat["vegetation"] = np.array(vegetation, dtype=int, copy=True)
    etat["altitude"] = np.array(altitude, dtype=float, copy=True)
    etat["taille_case"] = float(taille_case)
    return etat