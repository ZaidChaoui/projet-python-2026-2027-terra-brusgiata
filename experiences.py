import time
import matplotlib.pyplot as plt
import numpy as np
from foret import experience


def lancer_courbe_percolation(
    formes=((50, 50), (100, 100), (200, 200)),
    n_repetitions=30,
    graine=2026,
):
    """Trace la proportion brûlée selon la densité pour différentes tailles de grille."""
    densites = np.round(np.arange(0.0, 1.02, 0.02), 2)
    fig, ax = plt.subplots(figsize=(8, 5))

    for forme in formes:
        t0 = time.perf_counter()
        moyennes = []
        ecarts = []

        for idx, d in enumerate(densites):
            moy, std = experience(
                densite=float(d),
                n_repetitions=n_repetitions,
                graine=graine + idx * 1000 + forme[0],
                forme=forme,
                p_base=1.0,
            )
            moyennes.append(moy)
            ecarts.append(std)

        duree = time.perf_counter() - t0
        print(f"Grille {forme[0]}x{forme[1]} ({n_repetitions} rép./point) : {duree:.2f} s")

        ax.errorbar(
            densites,
            moyennes,
            yerr=ecarts,
            marker="o",
            markersize=3,
            capsize=2,
            label=f"Grille {forme[0]}x{forme[1]}",
        )

    ax.axvline(0.5927, color="red", linestyle="--", linewidth=1, label="Seuil théorique (~0.593)")
    ax.set_title("Percolation : proportion d'arbres brûlés selon la densité (p_base = 1)")
    ax.set_xlabel("Densité d'arbres")
    ax.set_ylabel("Proportion moyenne d'arbres brûlés")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    lancer_courbe_percolation(
        formes=((50, 50), (100, 100), (200, 200)),
        n_repetitions=30,
        graine=2026,
    )