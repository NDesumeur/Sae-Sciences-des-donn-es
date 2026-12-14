"""
SAÉ Sciences des données - Auteur : Nolan Desumeur
Cherche les meilleurs réglages des modèles de CLASSIFICATION.

PRINCIPE
  Un « réglage » est un choix fait avant l'apprentissage (par exemple le nombre de questions que
  l'arbre a le droit de poser). On essaie toutes les valeurs de la liste ci-dessous :
    1. le modèle apprend sur 2019 à 2022 avec ce réglage ;
    2. on le note sur 2023 avec l'AUC (0,5 = hasard, 1 = parfait) ;
    3. on garde le réglage qui a la meilleure note.
  2024 n'est jamais lue ici. Les valeurs retenues sont à reporter dans modeliser.py.

Lancement : python regler.py   (une dizaine de minutes ou plus)
"""

from itertools import product

import pandas as pd

import modeliser
from nettoyer_explorer import titre

# Les réglages essayés. La référence « jamais grave » n'en a pas.
GRILLES = {
    "Régression logistique": {"c": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]},
    "Arbre de décision": {"profondeur": [4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 60],
                          "minimum": [5, 10, 25, 50, 100, 200, 500, 1000]},
    "Forêt aléatoire": {"foret_arbres": [100, 300], "foret_minimum": [1, 5, 10, 20, 50, 100]},
}


def chercher(apprentissage, validation, nom, grille):
    """Essaie toutes les combinaisons de la grille pour un modèle, la meilleure note d'abord."""
    variables = modeliser.ESSENTIEL
    categories = [v for v in variables if v in modeliser.CATEGORIES]
    nombres = [v for v in variables if v not in modeliser.CATEGORIES]
    essais = []
    for valeurs in product(*grille.values()):
        reglage = dict(zip(grille, valeurs))
        modele = modeliser.creer_modeles(categories, nombres, **reglage)[nom]
        modele.fit(apprentissage[variables], apprentissage["grave"])
        # on ne note que 2023 : sur l'apprentissage, la valeur de la commune contiendrait la réponse
        proba = modele.predict_proba(validation[variables])[:, 1]
        essais.append({**reglage, "AUC 2023": modeliser.mesurer(validation["grave"], proba)["AUC"]})
    return pd.DataFrame(essais).sort_values("AUC 2023", ascending=False)


def main():
    print("Script écrit par Nolan Desumeur")
    df = modeliser.charger()
    apprentissage = df[df["an"].isin(modeliser.ANNEES_APPRENTISSAGE)]
    validation = df[df["an"] == modeliser.ANNEE_VALIDATION]
    for nom, grille in GRILLES.items():
        resultats = chercher(apprentissage, validation, nom, grille)
        titre(f"{nom} : {len(resultats)} réglages, les 8 meilleurs")
        print(resultats.head(8).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
