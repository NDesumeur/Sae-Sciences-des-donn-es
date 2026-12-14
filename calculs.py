"""
SAÉ Sciences des données - Auteur : Nolan Desumeur
Les calculs de l'application (sans aucune fenêtre) : lire les données, entraîner les modèles,
préparer les lignes des tableaux et les phrases qui résument les résultats.

Les années : on apprend sur 2019-2022 (`apprentissage`), on note les modèles sur 2023 (`validation`).
`exemples` = les quelques accidents de 2023 montrés en haut de chaque onglet.
"""

import os
import time

import numpy as np
import pandas as pd

import modeliser as m
import regression as r

# Nom affiché de chaque information (le nom court est celui de la colonne dans le fichier)
NOMS = {
    "dep": "Département", "com": "Commune", "mois": "Mois", "jour_semaine": "Jour de la semaine", "heure": "Heure",
    "lum": "Luminosité", "agg": "Agglomération", "int": "Intersection", "atm": "Météo notée",
    "catr": "Catégorie de route", "vma": "Vitesse autorisée", "surf": "État de la chaussée", "plan": "Courbe",
    "prof": "Pente", "infra": "Aménagement", "nbv": "Nombre de voies", "pluie_mm": "Pluie (mm)",
    "temperature_c": "Température", "col": "Type de collision", "situ": "Emplacement",
    "nb_vehicules": "Nombre de véhicules", "moto": "Moto", "velo": "Vélo", "trottinette": "Trottinette",
    "poids_lourd": "Poids lourd", "obstacle_fixe": "Obstacle fixe",
}
VARIABLES_AVANT = m.CATEGORIES_AVANT + m.NOMBRES_AVANT
NIVEAUX = {0: "0 : léger ou indemne", 1: "1 : hospitalisé", 2: "2 : tué"}


def charger(suivre=lambda part: None):
    """Lit les données par morceaux pour pouvoir afficher l'avancement réel."""
    taille = os.path.getsize(m.FICHIER)
    morceaux = []
    with open(m.FICHIER, "rb") as fichier:
        for morceau in pd.read_csv(fichier, sep=";", dtype={"dep": str, "com": str}, chunksize=20000):
            morceaux.append(morceau)
            suivre(fichier.tell() / taille)
    return pd.concat(morceaux, ignore_index=True)


def ordonner(variables):
    """Même ordre que modeliser.py : la forêt tire ses colonnes au sort, l'ordre change un peu ses résultats."""
    return next((liste for liste in m.COMPARAISONS.values() if set(liste) == set(variables)), variables)


def decrire(variables):
    """Nom court des informations cochées, pour distinguer les lancements dans le tableau."""
    for nom, base in [("les 9", m.ESSENTIEL), ("les 26", m.TOUTES), ("avant", VARIABLES_AVANT)]:
        retirees = [NOMS[v] for v in base if v not in variables]
        if set(variables) <= set(base) and len(retirees) <= 3:
            return nom if not retirees else f"{nom} sans {', '.join(retirees)}"
    if len(variables) <= 3:
        return "seulement " + ", ".join(NOMS[v] for v in variables)
    return f"{len(variables)} au choix"


def virgule(valeur, decimales=3):
    return f"{valeur:.{decimales}f}".replace(".", ",")


def texte_arbre(profondeur, minimum):
    return f"{profondeur or 'sans limite de'} questions, groupes de {minimum}"


def _entrainer(modeles, apprentissage, reponse, variables, choisis, suivre):
    """Entraîne les modèles un par un et donne (nom, modèle, durée)."""
    for i, nom in enumerate(choisis):
        suivre(i, nom)
        debut = time.time()
        yield nom, modeles[nom].fit(apprentissage[variables], reponse), time.time() - debut


def _separer(variables):
    return [v for v in variables if v in m.CATEGORIES], [v for v in variables if v not in m.CATEGORIES]


# ---- CLASSIFICATION : grave / pas grave ----

def classer(apprentissage, validation, exemples, variables, choisis, reglages, suivre=lambda i, nom: None):
    """Rend les lignes du tableau, les prévisions pour les exemples, les valeurs à dessiner, un résumé et les
    chiffres clés."""
    reglages = dict(reglages)
    seuil = reglages.pop("seuil") / 100
    profondeur = reglages["profondeur"] or None
    modeles = m.creer_modeles(*_separer(variables), **{**reglages, "profondeur": profondeur})
    textes = {"Régression logistique": f"C = {reglages['c']:g}",
              "Arbre de décision": texte_arbre(profondeur, reglages["minimum"]),
              "Forêt aléatoire": f"{reglages['foret_arbres']} arbres, groupes de {reglages['foret_minimum']}"}
    reel = validation["grave"] == 1
    lignes, previsions, dessins, mesures = [], {}, {}, {}
    for nom, modele, duree in _entrainer(modeles, apprentissage, apprentissage["grave"], variables, choisis, suivre):
        proba = modele.predict_proba(validation[variables])[:, 1]
        predit = proba >= seuil
        mesure = m.mesurer(validation["grave"], proba, seuil)
        lignes.append([
            nom, decrire(variables), textes.get(nom, "aucun"), f"{seuil:.0%}",
            f"{mesure['bonnes réponses']:.1%}", f"{mesure['graves repérés']:.1%}",
            f"{mesure['alertes justes']:.1%}" if predit.any() else "aucune alerte",
            f"{mesure['AUC']:.3f}", int((reel & ~predit).sum()), int((~reel & predit).sum()),
            f"{duree:.1f} s",
        ])
        previsions[nom] = [f"{p:.0%}" for p in modele.predict_proba(exemples[variables])[:, 1]]
        mesures[nom] = mesure
        dessins[nom] = {
            "mesures": [mesure["bonnes réponses"], mesure["graves repérés"],
                        mesure["alertes justes"] if predit.any() else None, mesure["AUC"]],
            # les quatre cas, ramenés à 100 accidents
            "cas": [100 * (a & b).mean() for a, b in [(reel, predit), (reel, ~predit), (~reel, predit),
                                                      (~reel, ~predit)]],
        }
    return lignes, previsions, dessins, resumer_classement(mesures, reel.mean()), chiffres_classement(mesures)


def meilleur(mesures, cle, sens=1):
    """Le modèle (hors référence) le mieux placé, ou None."""
    modeles = {nom: v for nom, v in mesures.items() if not nom.startswith("Référence")}
    return max(modeles, key=lambda nom: sens * modeles[nom][cle]) if modeles else None


def resumer_classement(mesures, part_graves):
    """Une phrase en français courant sur le meilleur modèle du lancement."""
    nom = meilleur(mesures, "AUC")
    if nom is None:
        return (f"La référence répond toujours « pas grave » : {1 - part_graves:.0%} de bonnes réponses, "
                "mais aucun accident grave repéré. Cochez un autre modèle pour comparer.")
    return f"Les 3 grands chiffres sont ceux du meilleur modèle : {nom}."


def chiffres_classement(mesures):
    """Les grands chiffres affichés au-dessus du tableau : (valeur, explication)."""
    nom = meilleur(mesures, "AUC")
    if nom is None:
        return []
    v = mesures[nom]
    return [(f"{v['graves repérés'] * 100:.0f} sur 100",
             "Sur 100 accidents vraiment graves, le modèle en signale autant."),
            (f"{v['alertes justes'] * 100:.0f} sur 100",
             "Sur 100 accidents qu'il annonce « grave », autant le sont vraiment."),
            (f"{v['bonnes réponses'] * 100:.0f} sur 100",
             "Accidents bien classés. Sans modèle (toujours « pas grave ») : 64.")]


# ---- RÉGRESSION : score de 0 à 2 ----

def mot_du_score(score, seuils):
    """Situe un score parmi tous ceux de 2023 : faible (moitié basse) à très élevé (10 % du haut)."""
    moitie, haut, sommet = seuils
    return "très élevé" if score > sommet else "élevé" if score > haut else "moyen" if score > moitie else "faible"


def repartir(prevu, reel):
    """Range les accidents par score en 5 groupes égaux ; pour chacun, les % réellement à 0, 1 et 2."""
    ordre = np.argsort(prevu, kind="stable")
    return [list(np.bincount(reel[groupe], minlength=3) * 100 / len(groupe)) for groupe in np.array_split(ordre, 5)]


def noter(apprentissage, validation, exemples, variables, choisis, reglages, suivre=lambda i, nom: None):
    """Même chose que classer(), pour le score de gravité."""
    profondeur = reglages["profondeur"] or None
    modeles = r.creer_modeles(*_separer(variables), **{**reglages, "profondeur": profondeur})
    textes = {r.LINEAIRE: f"alpha = {reglages['alpha']:g}",
              r.ARBRE: texte_arbre(profondeur, reglages["minimum"]),
              r.FORET: f"{reglages['foret_arbres']} arbres, groupes de {reglages['foret_minimum']}"}
    reel = r.score(validation).to_numpy()
    lignes, previsions, dessins, mesures = [], {}, {}, {}
    for nom, modele, duree in _entrainer(modeles, apprentissage, r.score(apprentissage), variables, choisis, suivre):
        prevu = modele.predict(validation[variables])
        mesure = r.mesurer(validation, prevu)
        moyens = [float(prevu[reel == niveau].mean()) for niveau in (0, 1, 2)]
        lignes.append([
            nom, decrire(variables), textes.get(nom, "aucun"),
            f"{mesure['mortels dans les 10 % les mieux notés'] * 100:.0f} sur 100", f"{mesure['R²']:.0%}",
            f"{mesure['RMSE']:.3f}", *[f"{v:.2f}" for v in moyens], f"{duree:.1f} s",
        ])
        seuils = np.quantile(prevu, [0.5, 0.7, 0.9])
        previsions[nom] = [f"{virgule(min(max(p, 0), 2), 2)} ({mot_du_score(p, seuils)})" for p in modele.predict(exemples[variables])]
        mesures[nom] = mesure
        dessins[nom] = {"rmse": mesure["RMSE"], "mortels": mesure["mortels dans les 10 % les mieux notés"] * 100,
                        "groupes": repartir(prevu, reel)}
    return lignes, previsions, dessins, resumer_notes(mesures), chiffres_notes(mesures, dessins)


def chiffres_notes(mesures, dessins):
    nom = meilleur(mesures, "RMSE", -1)
    if nom is None:
        return []
    bas, haut = dessins[nom]["groupes"][0], dessins[nom]["groupes"][-1]  # parts réelles de 0, 1 et 2
    return [(f"{haut[1] + haut[2]:.0f} sur 100",
             "Accidents vraiment graves parmi les 20 % que le modèle note le plus HAUT."),
            (f"{bas[1] + bas[2]:.0f} sur 100",
             "Accidents vraiment graves parmi les 20 % qu'il note le plus BAS."),
            (f"{dessins[nom]['mortels']:.0f} sur 100",
             "Accidents mortels retrouvés dans les 10 % les mieux notés. Au hasard : 10.")]


def resumer_notes(mesures):
    modeles = {nom: v for nom, v in mesures.items() if nom != r.REFERENCE}
    if not modeles:
        return ("La référence donne le même score à tous les accidents : elle ne distingue rien. "
                "Cochez un autre modèle pour comparer.")
    return f"Les 3 grands chiffres sont ceux du meilleur modèle : {meilleur(mesures, 'RMSE', -1)}."
