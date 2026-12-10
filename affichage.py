import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.animation import FuncAnimation
import numpy as np
from matplotlib.patches import Patch
import foret as f


COULEURS = [
"#D2B48C",  # 0 : VIDE (brun clair)
"#228B22",  # 1 : ARBRE (vert)
"#FF4500",  # 2 : FEU (orange vif)
"#4A4A4A",  # 3 : CENDRE (gris foncé)
]

CMAP_FORET = ListedColormap(COULEURS)

ETATS_LEGENDE = [
    (0, "Vide"),
    (1, "Arbre"),
    (2, "Feu"),
    (3, "Cendre"),
]

COULEURS_TYPES = np.array([
    [0.23, 0.48, 0.84],  # eau
    [0.62, 0.62, 0.62],  # roche
    [0.33, 0.33, 0.33],  # route
    [0.79, 0.84, 0.49],  # prairie
    [0.48, 0.60, 0.23],  # maquis
    [0.12, 0.42, 0.18],  # forêt
    [0.85, 0.33, 0.31],  # habitation
])
COULEUR_FEU = np.array([1.0, 0.48, 0.0])
COULEUR_CENDRE = np.array([0.15, 0.15, 0.15])


def image_terrain(grille, vegetation):
    """Renvoie une image RVB (hauteur, largeur, 3) représentant le terrain et l'état du feu."""
    img = COULEURS_TYPES[vegetation]
    img[grille == f.FEU] = COULEUR_FEU
    img[grille == f.CENDRE] = COULEUR_CENDRE
    return img


def legende_terrain(ax):
    """Ajoute la légende des 7 types de terrain, du feu et de la cendre à droite de la carte."""
    elements = [
        Patch(facecolor=COULEURS_TYPES[t], label=f.NOMS_TYPES[t])
        for t in range(len(COULEURS_TYPES))
    ]
    elements.append(Patch(facecolor=COULEUR_FEU, label="feu"))
    elements.append(Patch(facecolor=COULEUR_CENDRE, label="cendre"))
    ax.legend(handles=elements, loc="upper left", bbox_to_anchor=(1.02, 1.0))


def dessiner_terrain(ax, grille, vegetation, titre=""):
    """Affiche le terrain sur ax et renvoie l'objet image créé."""
    im = ax.imshow(image_terrain(grille, vegetation))
    ax.set_title(titre)
    ax.axis("off")
    legende_terrain(ax)
    return im


def animer_terrain(historique, vegetation, intervalle=50):
    """Anime l'historique d'une simulation sur une carte de végétation."""
    fig, ax = plt.subplots(figsize=(8, 6))
    im = dessiner_terrain(ax, historique[0], vegetation, titre="Tour 0")

    def mise_a_jour(i):
        im.set_data(image_terrain(historique[i], vegetation))
        ax.set_title(f"Tour {i}")
        return [im]

    anim = FuncAnimation(
        fig,
        mise_a_jour,
        frames=len(historique),
        interval=intervalle,
        blit=False,
        repeat=False,
    )
    plt.tight_layout()
    plt.show()
    return anim


def _tracer_grille(ax, grille, titre=""):
    """Trace une grille sur un axe Matplotlib donné avec légende."""
    im = ax.imshow(grille, cmap=CMAP_FORET, vmin=0, vmax=3)
    ax.set_title(titre)
    ax.set_xticks([])
    ax.set_yticks([])
    patches = [
        Patch(facecolor=COULEURS[val], label=nom)
        for val, nom in ETATS_LEGENDE
    ]
    ax.legend(handles=patches, loc="upper right", framealpha=0.9)
    return im


def afficher(grille, titre=""):
    """Affiche la forêt avec ListedColormap, vmin=0, vmax=3 et une légende."""
    fig, ax = plt.subplots(figsize=(6, 6))
    _tracer_grille(ax, grille, titre=titre)
    plt.tight_layout()
    plt.show()


def afficher_trois_densites(creer_foret_fn, densites=(0.3, 0.6, 0.9), taille=(100, 100), graine=42):
    """Affiche côte à côte trois forêts de même graine et de densités différentes."""
    fig, axes = plt.subplots(1, len(densites), figsize=(5 * len(densites), 5))
    for ax, d in zip(axes, densites):
        rng = np.random.default_rng(graine)
        grille = creer_foret_fn(taille[0], taille[1], d, rng)
        _tracer_grille(ax, grille, titre=f"Densité = {d}")
    plt.tight_layout()
    plt.show()


def animer(historique, interval=100, titre="Simulation Terra Brusgiata"):
    fig, ax = plt.subplots(figsize=(6, 6))
    im = _tracer_grille(ax, historique[0], titre=f"{titre} — Tour 0")

    def mettre_a_jour(num_tour):
        im.set_data(historique[num_tour])
        ax.set_title(f"{titre} — Tour {num_tour}")
        return [im]

    anim = FuncAnimation(
        fig,
        mettre_a_jour,
        frames=len(historique),
        interval=interval,
        blit=False,
        repeat=False,
    )
    plt.tight_layout()
    plt.show()
    return anim

def afficher_foret_et_humidite(grille, humidite, titre_foret="Forêt", titre_hum="Humidité"):
    """Affiche la forêt et la carte d'humidité côte à côte avec colorbar."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    _tracer_grille(ax1, grille, titre=titre_foret)

    im2 = ax2.imshow(humidite, cmap="Blues", vmin=0.0, vmax=1.0)
    ax2.set_title(titre_hum)
    ax2.set_xticks([])
    ax2.set_yticks([])
    fig.colorbar(im2, ax=ax2, label="Humidité")

    plt.tight_layout()
    plt.show()


def afficher_relief(altitude, titre="Relief"):
    """Affiche le relief avec la palette 'terrain', des courbes de niveau et une barre de couleur."""
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(altitude, cmap="terrain")
    ax.contour(altitude, colors="black", linewidths=0.5, alpha=0.6)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Altitude (m)")
    ax.set_title(titre)
    ax.axis("off")
    plt.tight_layout()
    plt.show()


def dessiner_terrain(ax, grille, vegetation, titre="", altitude=None):
    """Affiche le terrain sur ax avec courbes de niveau optionnelles et renvoie l'image."""
    im = ax.imshow(image_terrain(grille, vegetation))
    if altitude is not None:
        ax.contour(altitude, colors="black", linewidths=0.5, alpha=0.6)
    ax.set_title(titre)
    ax.axis("off")
    legende_terrain(ax)
    return im


def animer_terrain(historique, vegetation, intervalle=50, altitude=None):
    """Anime l'historique d'une simulation sur une carte de végétation."""
    fig, ax = plt.subplots(figsize=(8, 6))
    im = dessiner_terrain(ax, historique[0], vegetation, titre="Tour 0", altitude=altitude)

    def mise_a_jour(i):
        im.set_data(image_terrain(historique[i], vegetation))
        ax.set_title(f"Tour {i}")
        return [im]

    anim = FuncAnimation(
        fig,
        mise_a_jour,
        frames=len(historique),
        interval=intervalle,
        blit=False,
        repeat=False,
    )
    plt.tight_layout()
    plt.show()
    return anim