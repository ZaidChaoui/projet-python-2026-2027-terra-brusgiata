import numpy as np
import pytest

import foret as f


def test_creer_foret_formes_et_bornes():
    rng = np.random.default_rng(123)
    grille = f.creer_foret(15, 25, 0.6, rng)

    assert grille.shape == (15, 25)
    assert set(np.unique(grille)).issubset({f.VIDE, f.ARBRE, f.FEU, f.CENDRE})

    vide = f.creer_foret(10, 10, 0.0, np.random.default_rng(1))
    assert np.all(vide == f.VIDE)

    pleine = f.creer_foret(10, 10, 1.0, np.random.default_rng(1))
    assert np.all(pleine == f.ARBRE)


def test_allumer_et_compter():
    grille = np.full((5, 5), f.ARBRE, dtype=int)
    f.allumer(grille, 2, 3)
    assert grille[2, 3] == f.FEU

    f.allumer_bord_gauche(grille)
    assert np.all(grille[:, 0] == f.FEU)

    comptes = f.compter(grille)
    total_cases = sum(comptes.values())
    assert total_cases == grille.size
    assert comptes["feu"] == int(np.sum(grille == f.FEU))
    assert comptes["arbre"] == int(np.sum(grille == f.ARBRE))


def test_voisins_bords_et_centre():
    assert len(f.voisins(0, 0, 5, 5)) == 2
    assert len(f.voisins(0, 2, 5, 5)) == 3
    assert len(f.voisins(2, 2, 5, 5)) == 4

    voisins_coin = set(f.voisins(0, 0, 5, 5))
    assert voisins_coin == {(1, 0), (0, 1)}


def test_etape_deterministe_mise_a_jour_simultannee():
    ligne = np.array([[f.FEU, f.ARBRE, f.ARBRE, f.ARBRE, f.ARBRE]], dtype=int)
    tour1 = f.etape_deterministe(ligne)

    assert tuple(tour1[0]) == (f.CENDRE, f.FEU, f.ARBRE, f.ARBRE, f.ARBRE)

    finale, nb_tours = f.simuler_deterministe(ligne)
    assert nb_tours == 5
    assert np.all(finale == f.CENDRE)


def test_simulation_reproductible_et_historique_independant():
    def lancer(seed_grille, seed_feu, p_base=0.6):
        g = f.creer_foret(20, 20, 0.75, np.random.default_rng(seed_grille))
        f.allumer_bord_gauche(g)
        etat = f.creer_etat(g)
        hist = f.simuler(etat, np.random.default_rng(seed_feu), p_base=p_base)
        return hist, etat["tour"]

    h1, t1 = lancer(10, 20, p_base=0.65)
    h2, t2 = lancer(10, 20, p_base=0.65)

    assert t1 == t2
    assert len(h1) == len(h2)
    assert all(np.array_equal(a, b) for a, b in zip(h1, h2))

    if len(h1) > 1:
        assert not np.array_equal(h1[0], h1[-1])


def test_p_base_nul_et_plein():
    g0 = f.creer_foret(12, 12, 0.8, np.random.default_rng(5))
    f.allumer(g0, 6, 6)
    e0 = f.creer_etat(g0)
    h0 = f.simuler(e0, np.random.default_rng(6), p_base=0.0)
    assert e0["tour"] == 1
    assert h0[-1][6, 6] == f.CENDRE
    assert np.sum(h0[-1] == f.CENDRE) == 1

    g1 = np.full((6, 6), f.ARBRE, dtype=int)
    f.allumer(g1, 3, 3)
    e1 = f.creer_etat(g1)
    h1 = f.simuler(e1, np.random.default_rng(7), p_base=1.0)
    assert np.all(h1[-1] == f.CENDRE)


def test_humidite_riviere_et_blocage():
    carte = f.humidite_riviere((20, 30), colonne=15, largeur_zone=5)
    assert carte.shape == (20, 30)
    assert pytest.approx(float(carte[10, 15])) == 1.0
    assert float(carte[10, 15]) > float(carte[10, 17]) > float(carte[10, 25])
    assert pytest.approx(float(carte[10, 25])) == 0.0

    g = np.array([[f.FEU, f.ARBRE]], dtype=int)
    etat = f.creer_etat(g)
    etat["humidite"] = f.humidite_uniforme(g.shape, 1.0)
    f.etape(etat, np.random.default_rng(9), p_base=1.0)
    assert etat["grille"][0, 0] == f.CENDRE
    assert etat["grille"][0, 1] == f.ARBRE


def test_vent_angle_force_un_et_vent_variable():
    vec_droite = f.vent_depuis_angle(0)
    assert pytest.approx(vec_droite[0], abs=1e-9) == 0.0
    assert pytest.approx(vec_droite[1], abs=1e-9) == 1.0

    vec_haut = f.vent_depuis_angle(90)
    assert pytest.approx(vec_haut[0], abs=1e-9) == -1.0
    assert pytest.approx(vec_haut[1], abs=1e-9) == 0.0

    g = np.full((3, 3), f.ARBRE, dtype=int)
    f.allumer(g, 1, 1)
    etat = f.creer_etat(g)
    etat["vent"] = f.vent_depuis_angle(0)
    etat["force_vent"] = 1.0
    f.etape(etat, np.random.default_rng(11), p_base=1.0)
    assert etat["grille"][1, 0] == f.ARBRE
    assert etat["grille"][1, 2] == f.FEU

    g_var = np.full((10, 10), f.ARBRE, dtype=int)
    f.allumer(g_var, 5, 5)
    etat_var = f.creer_etat(g_var)
    etat_var["force_vent"] = 0.7
    angles_vus = []

    def vent_au_tour(tour):
        angle = tour * 30
        angles_vus.append(angle)
        return f.vent_depuis_angle(angle)

    f.simuler_vent_variable(etat_var, np.random.default_rng(12), vent_au_tour, p_base=0.8, max_tours=5)
    assert len(angles_vus) == etat_var["tour"]
    assert etat_var["tour"] >= 1


def test_bilan_et_experience():
    vide = np.zeros((8, 8), dtype=int)
    etat_vide = f.creer_etat(vide)
    hist_vide = f.simuler(etat_vide, np.random.default_rng(1), p_base=0.6)
    res_vide = f.bilan(hist_vide)
    assert res_vide["proportion_brulee"] == 0.0
    assert res_vide["duree_tours"] == 0
    assert res_vide["max_feu_simultanee"] == 0

    m1, s1 = f.experience(0.7, n_repetitions=8, graine=99, forme=(20, 20), p_base=1.0)
    m2, s2 = f.experience(0.7, n_repetitions=8, graine=99, forme=(20, 20), p_base=1.0)
    assert 0.0 <= m1 <= 1.0
    assert s1 >= 0.0
    assert pytest.approx(m1) == m2
    assert pytest.approx(s1) == s2