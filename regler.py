"""
SAÉ Sciences des données - Auteur : Nolan Desumeur
Cherche les meilleurs réglages de chaque modèle.

Chaque réglage apprend sur 2019-2022 et est noté (AUC) sur 2023. 2024 n'est jamais lue.
Les valeurs retenues sont à reporter dans modeliser.py.

Lancement : python regler.py   (une dizaine de minutes ou plus)
"""

from itertools import product

import pandas as pd

import modeliser as m
from nettoyer_explorer import titre

# Réglages essayés. La référence « jamais grave » n'en a pas.
GRILLES = {
    "Régression logistique": {"c": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]},
    "Arbre de décision": {"profondeur": [4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 60],
                          "minimum": [5, 10, 25, 50, 100, 200, 500, 1000]},
    "Forêt aléatoire": {"foret_arbres": [100, 300], "foret_minimum": [1, 5, 10, 20, 50, 100]},
}


def chercher(apprentissage, validation, nom, grille):
    variables = m.ESSENTIEL
    categories = [v for v in variables if v in m.CATEGORIES]
    nombres = [v for v in variables if v not in m.CATEGORIES]
    essais = []
    for valeurs in product(*grille.values()):
        reglage = dict(zip(grille, valeurs))
        modele = m.creer_modeles(categories, nombres, **reglage)[nom]
        modele.fit(apprentissage[variables], apprentissage["grave"])
        # on ne note que 2023 : sur l'apprentissage, la part de la commune contiendrait la réponse
        proba = modele.predict_proba(validation[variables])[:, 1]
        essais.append({**reglage, "AUC 2023": m.mesurer(validation["grave"], proba)["AUC"]})
    return pd.DataFrame(essais).sort_values("AUC 2023", ascending=False)


def main():
    print("Script écrit par Nolan Desumeur")
    df = m.charger()
    apprentissage = df[df["an"].isin(m.ANNEES_APPRENTISSAGE)]
    validation = df[df["an"] == m.ANNEE_VALIDATION]
    for nom, grille in GRILLES.items():
        resultats = chercher(apprentissage, validation, nom, grille)
        titre(f"{nom} : {len(resultats)} réglages, les 8 meilleurs")
        print(resultats.head(8).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
