import os
import numpy as np
import foret as f
import terrain as t

SYMBOLES = {
    "~": f.EAU,
    "^": f.ROCHE,
    "=": f.ROUTE,
    ".": f.PRAIRIE,
    "m": f.MAQUIS,
    "T": f.FORET,
    "H": f.HABITATION,
}

TYPES_VERS_SYMBOLES = {type_terrain: sym for sym, type_terrain in SYMBOLES.items()}


def lire_vegetation(chemin):
    """Lit un fichier de carte. Renvoie (vegetation, taille_case)."""
    taille_case = None
    lignes_carte = []
    largeur_attendue = None

    with open(chemin, encoding="utf-8") as fichier:
        for numero, ligne_brute in enumerate(fichier, start=1):
            ligne = ligne_brute.rstrip("\r\n")
            if not ligne.strip():
                continue

            if ligne.startswith("#"):
                contenu = ligne[1:].strip()
                if contenu.startswith("taille_case"):
                    morceaux = contenu.split("=")
                    if len(morceaux) != 2:
                        raise ValueError(
                            f"{chemin}, ligne {numero} : format de taille_case invalide"
                        )
                    try:
                        taille_case = float(morceaux[1].strip())
                    except ValueError as err:
                        raise ValueError(
                            f"{chemin}, ligne {numero} : taille_case n'est pas un nombre"
                        ) from err
                continue

            if largeur_attendue is None:
                largeur_attendue = len(ligne)
            elif len(ligne) != largeur_attendue:
                raise ValueError(
                    f"{chemin}, ligne {numero} : longueur {len(ligne)} différente de {largeur_attendue}"
                )

            ligne_types = []
            for colonne, symbole in enumerate(ligne, start=1):
                if symbole not in SYMBOLES:
                    raise ValueError(
                        f"{chemin}, ligne {numero}, colonne {colonne} : symbole inconnu {symbole!r}"
                    )
                ligne_types.append(SYMBOLES[symbole])
            lignes_carte.append(ligne_types)

    if taille_case is None:
        raise ValueError(f"{chemin} : directive '# taille_case = <nombre>' absente")

    if not lignes_carte:
        raise ValueError(f"{chemin} : aucune ligne de carte trouvée")

    return np.array(lignes_carte, dtype=int), taille_case


def ecrire_vegetation(chemin, vegetation, taille_case, titre=""):
    """Écrit la carte de végétation au format texte."""
    with open(chemin, "w", encoding="utf-8") as fichier:
        if titre:
            fichier.write(f"# {titre}\n")
        fichier.write(f"# taille_case = {taille_case}\n")
        for ligne in vegetation:
            texte_ligne = "".join(TYPES_VERS_SYMBOLES[int(val)] for val in ligne)
            fichier.write(texte_ligne + "\n")


def chemin_altitude(chemin):
    """Renvoie le chemin du fichier CSV d'altitude associé à chemin."""
    racine, _ = os.path.splitext(chemin)
    return f"{racine}_altitude.csv"


def lire_altitude(chemin):
    """Lit le fichier CSV d'altitude associé à chemin."""
    return np.loadtxt(chemin_altitude(chemin), delimiter=",", dtype=float)


def ecrire_altitude(chemin, altitude):
    """Écrit le tableau d'altitude dans le fichier CSV associé à chemin."""
    np.savetxt(chemin_altitude(chemin), altitude, delimiter=",", fmt="%.1f")


def charger_carte(chemin):
    """Charge une carte et son relief s'il existe, et renvoie un état prêt à simuler."""
    vegetation, taille_case = lire_vegetation(chemin)
    fichier_alt = chemin_altitude(chemin)
    if os.path.exists(fichier_alt):
        altitude = np.atleast_2d(lire_altitude(chemin))
        if altitude.shape != vegetation.shape:
            raise ValueError(
                f"{fichier_alt} : forme {altitude.shape} incompatible avec la carte {vegetation.shape}"
            )
    else:
        altitude = np.zeros(vegetation.shape, dtype=float)
    return t.creer_etat_terrain(vegetation, altitude, taille_case)


def sauvegarder_carte(chemin, etat, titre=""):
    """Sauvegarde la végétation et le relief d'un état."""
    ecrire_vegetation(chemin, etat["vegetation"], etat["taille_case"], titre=titre)
    ecrire_altitude(chemin, etat["altitude"])