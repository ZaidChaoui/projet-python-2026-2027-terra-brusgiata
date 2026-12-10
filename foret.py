import numpy as np

VIDE = 0
ARBRE = 1
FEU = 2
CENDRE = 3
EAU = 0
ROCHE = 1
ROUTE = 2
PRAIRIE = 3
MAQUIS = 4
FORET = 5
HABITATION = 6

NOMS_TYPES = {
    EAU: "eau",
    ROCHE: "roche",
    ROUTE: "route",
    PRAIRIE: "prairie",
    MAQUIS: "maquis",
    FORET: "forêt",
    HABITATION: "habitation",
}

INFLAMMABILITE = {
    EAU: 0.0,
    ROCHE: 0.0,
    ROUTE: 0.0,
    PRAIRIE: 0.7,
    MAQUIS: 1.3,
    FORET: 1.0,
    HABITATION: 0.4,
}
COEF_PENTE = 0.078

def creer_foret(hauteur, largeur, densite, rng):
    masque_arbres = rng.random((hauteur, largeur)) < densite
    return np.where(masque_arbres, ARBRE, VIDE).astype(int)

def allumer(grille, ligne, colonne):
    grille[ligne, colonne] = FEU
    return grille

def allumer_bord_gauche(grille):
    masque_arbres = grille[:, 0] == ARBRE
    grille[masque_arbres, 0] = FEU
    return grille

def compter(grille):
    return {
        "vide": int(np.sum(grille == VIDE)),
        "arbre": int(np.sum(grille == ARBRE)),
        "feu": int(np.sum(grille == FEU)),
        "cendre": int(np.sum(grille == CENDRE)),
    }

DIRECTIONS_VON_NEUMANN = [
    (-1, 0),  # haut
    (1, 0),   # bas
    (0, -1),  # gauche
    (0, 1),   # droite
]


def voisins(ligne, colonne, hauteur, largeur):
    """Renvoie la liste des coordonnées (r, c) des voisines valides (von Neumann)."""
    liste_voisins = []
    for dr, dc in DIRECTIONS_VON_NEUMANN:
        nr = ligne + dr
        nc = colonne + dc
        if 0 <= nr < hauteur and 0 <= nc < largeur:
            liste_voisins.append((nr, nc))
    return liste_voisins


def etape_deterministe(grille):
    """Calcule et renvoie la grille au tour suivant selon la règle déterministe."""
    hauteur, largeur = grille.shape
    nouvelle = grille.copy()

    for r in range(hauteur):
        for c in range(largeur):
            etat_case = grille[r, c]
            if etat_case == FEU:
                nouvelle[r, c] = CENDRE
            elif etat_case == ARBRE:
                for nr, nc in voisins(r, c, hauteur, largeur):
                    if grille[nr, nc] == FEU:
                        nouvelle[r, c] = FEU
                        break

    return nouvelle


def simuler_deterministe(grille):
    """Exécute la propagation déterministe jusqu'à extinction et renvoie (grille_finale, nb_tours)."""
    courante = grille.copy()
    nb_tours = 0
    while np.any(courante == FEU):
        courante = etape_deterministe(courante)
        nb_tours += 1
    return courante, nb_tours

def creer_etat(grille):
    """Construit et renvoie le dictionnaire d'état à partir d'une grille."""
    return {
        "grille": grille,
        "humidite": np.zeros(grille.shape, dtype=float),
        "vent": (0.0, 0.0),
        "force_vent": 0.0,
        "vegetation": np.full(grille.shape, FORET, dtype=int),
        "altitude": np.zeros(grille.shape, dtype=float),
        "taille_case": 1.0,
        "tour": 0,
    }       


def simuler(etat, rng, p_base=0.6, max_tours=1000):
    """Exécute la simulation jusqu'à extinction du feu et renvoie l'historique."""
    historique = [etat["grille"].copy()]
    while np.any(etat["grille"] == FEU) and etat["tour"] < max_tours:
        etape(etat, rng, p_base=p_base)
        historique.append(etat["grille"].copy())
    return historique

def humidite_uniforme(forme, valeur):
    """Renvoie un tableau d'humidité constant de forme donnée."""
    return np.full(forme, float(valeur), dtype=float)


def humidite_aleatoire(forme, maxi, rng):
    """Renvoie un tableau d'humidité aléatoire uniforme dans [0, maxi)."""
    return rng.random(forme) * float(maxi)


def humidite_riviere(forme, colonne, largeur_zone):
    """Renvoie une carte d'humidité centrée sur colonne et décroissante latéralement."""
    _, largeur = forme
    if largeur_zone <= 0:
        carte = np.zeros(forme, dtype=float)
        if 0 <= colonne < largeur:
            carte[:, colonne] = 1.0
        return carte

    indices_col = np.arange(largeur, dtype=float)[None, :]
    distance = np.abs(indices_col - float(colonne))
    profil = np.clip(1.0 - distance / float(largeur_zone), 0.0, 1.0)
    return np.broadcast_to(profil, forme).copy()


def vent_depuis_angle(angle_degres):
    """Renvoie le vecteur unitaire (dy, dx) dans le repère grille (dy vers le bas)."""
    rad = np.deg2rad(angle_degres)
    dy = -float(np.sin(rad))
    dx = float(np.cos(rad))
    return (dy, dx)


def etape(etat, rng, p_base=0.6):
    """Fait avancer la simulation d'un tour en modifiant etat en place."""
    grille = etat["grille"]
    humidite = etat["humidite"]
    vegetation = etat.get("vegetation", np.full(grille.shape, FORET, dtype=int))
    vy, vx = etat.get("vent", (0.0, 0.0))
    force_vent = float(etat.get("force_vent", 0.0))
    hauteur, largeur = grille.shape
    nouvelle = grille.copy()

    cases_en_feu = np.argwhere(grille == FEU)
    for r, c in cases_en_feu:
        r, c = int(r), int(c)
        nouvelle[r, c] = CENDRE
        for nr, nc in voisins(r, c, hauteur, largeur):
            if grille[nr, nc] == ARBRE and nouvelle[nr, nc] != FEU:
                infl = float(INFLAMMABILITE[int(vegetation[nr, nc])])
                h_cible = float(humidite[nr, nc])
                dy, dx = float(nr - r), float(nc - c)
                produit_scalaire = dy * vy + dx * vx
                facteur_vent = 1.0 + force_vent * produit_scalaire
                p = p_base * infl * (1.0 - h_cible) * facteur_vent
                p = float(np.clip(p, 0.0, 1.0))
                if rng.random() < p:
                    nouvelle[nr, nc] = FEU

    etat["grille"] = nouvelle
    etat["tour"] += 1


def simuler_vent_variable(etat, rng, vent_au_tour, p_base=0.6, max_tours=1000):
    """Simule en mettant à jour etat['vent'] à chaque tour via vent_au_tour(tour)."""
    historique = [etat["grille"].copy()]
    while np.any(etat["grille"] == FEU) and etat["tour"] < max_tours:
        etat["vent"] = vent_au_tour(etat["tour"])
        etape(etat, rng, p_base=p_base)
        historique.append(etat["grille"].copy())
    return historique

def bilan(historique):
    """Renvoie un dictionnaire d'indicateurs à partir d'un historique de grilles."""
    grille_initiale = historique[0]
    grille_finale = historique[-1]

    arbres_et_feux_initiaux = int(
        np.sum((grille_initiale == ARBRE) | (grille_initiale == FEU))
    )
    cendres_finales = int(np.sum(grille_finale == CENDRE))
    proportion_brulee = (
        cendres_finales / arbres_et_feux_initiaux
        if arbres_et_feux_initiaux > 0
        else 0.0
    )

    duree_tours = len(historique) - 1
    max_feu_simultanee = max(int(np.sum(g == FEU)) for g in historique)

    return {
        "proportion_brulee": proportion_brulee,
        "duree_tours": duree_tours,
        "max_feu_simultanee": max_feu_simultanee,
    }


def experience(densite, n_repetitions, graine, forme=(100, 100), p_base=1.0):
    """Lance n_repetitions simulations et renvoie (moyenne, ecart_type) brûlés."""
    seed_seq = np.random.SeedSequence(graine)
    graines_reps = seed_seq.spawn(n_repetitions)
    proportions = []

    for g_rep in graines_reps:
        rng_foret, rng_feu = np.random.default_rng(g_rep).spawn(2)
        grille = creer_foret(forme[0], forme[1], densite, rng_foret)
        allumer_bord_gauche(grille)
        etat = creer_etat(grille)
        historique = simuler(etat, rng_feu, p_base=p_base)
        proportions.append(bilan(historique)["proportion_brulee"])

    valeurs = np.array(proportions, dtype=float)
    return float(np.mean(valeurs)), float(np.std(valeurs))

def facteur_pente(dz, taille_case):
    """Calcule le facteur multiplicatif dû à la pente entre deux cases."""
    theta_deg = float(np.rad2deg(np.arctan(dz / taille_case)))
    return float(np.exp(COEF_PENTE * theta_deg))


def etape(etat, rng, p_base=0.6):
    """Fait avancer la simulation d'un tour en modifiant etat en place."""
    grille = etat["grille"]
    humidite = etat["humidite"]
    vegetation = etat.get("vegetation", np.full(grille.shape, FORET, dtype=int))
    altitude = etat.get("altitude", np.zeros(grille.shape, dtype=float))
    taille_case = float(etat.get("taille_case", 1.0))
    vy, vx = etat.get("vent", (0.0, 0.0))
    force_vent = float(etat.get("force_vent", 0.0))
    hauteur, largeur = grille.shape
    nouvelle = grille.copy()

    cases_en_feu = np.argwhere(grille == FEU)
    for r, c in cases_en_feu:
        r, c = int(r), int(c)
        nouvelle[r, c] = CENDRE
        alt_feu = float(altitude[r, c])
        for nr, nc in voisins(r, c, hauteur, largeur):
            if grille[nr, nc] == ARBRE and nouvelle[nr, nc] != FEU:
                infl = float(INFLAMMABILITE[int(vegetation[nr, nc])])
                h_cible = float(humidite[nr, nc])
                dy, dx = float(nr - r), float(nc - c)
                produit_scalaire = dy * vy + dx * vx
                facteur_vent = 1.0 + force_vent * produit_scalaire
                dz = float(altitude[nr, nc]) - alt_feu
                f_pente = facteur_pente(dz, taille_case)
                p = p_base * infl * (1.0 - h_cible) * facteur_vent * f_pente
                p = float(np.clip(p, 0.0, 1.0))
                if rng.random() < p:
                    nouvelle[nr, nc] = FEU

    etat["grille"] = nouvelle
    etat["tour"] += 1