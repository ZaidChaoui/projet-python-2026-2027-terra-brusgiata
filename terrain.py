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

def colline(forme, ligne, colonne, hauteur, rayon):
    """Colline en cloche centrée sur (ligne, colonne)."""
    h, l = forme
    r = np.arange(h)[:, np.newaxis]
    c = np.arange(l)[np.newaxis, :]
    d2 = (r - ligne) ** 2 + (c - colonne) ** 2
    return hauteur * np.exp(-d2 / (2.0 * rayon ** 2))


def relief_collines(forme, collines):
    """Somme de collines données par une liste de (ligne, colonne, hauteur, rayon)."""
    altitude = np.zeros(forme, dtype=float)
    for ligne, colonne, hauteur, rayon in collines:
        altitude += colline(forme, ligne, colonne, hauteur, rayon)
    return altitude


def plan_incline(forme, pente_degres, taille_case):
    """Terrain qui monte vers le haut de la carte avec une pente constante."""
    h, l = forme
    pente_rad = np.deg2rad(pente_degres)
    dz_par_case = taille_case * np.tan(pente_rad)
    r = np.arange(h)[:, np.newaxis]
    alt_colonne = (h - 1 - r) * dz_par_case
    return np.broadcast_to(alt_colonne, (h, l)).astype(float).copy()


def lisser(altitude):
    """Remplace chaque case par la moyenne d'elle-même et de ses quatre voisines."""
    pad = np.pad(altitude, 1, mode="edge")
    centre = pad[1:-1, 1:-1]
    haut = pad[:-2, 1:-1]
    bas = pad[2:, 1:-1]
    gauche = pad[1:-1, :-2]
    droite = pad[1:-1, 2:]
    return (centre + haut + bas + gauche + droite) / 5.0


def relief_aleatoire(forme, amplitude, n_lissages, rng):
    """Génère un relief aléatoire lissé n_lissages fois et normalisé entre 0 et amplitude."""
    altitude = rng.random(forme)
    for _ in range(n_lissages):
        altitude = lisser(altitude)
    vmin = float(np.min(altitude))
    vmax = float(np.max(altitude))
    if vmax > vmin:
        altitude = (altitude - vmin) / (vmax - vmin) * amplitude
    else:
        altitude = np.zeros(forme, dtype=float)
    return altitude 