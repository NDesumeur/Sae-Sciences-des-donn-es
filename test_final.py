"""
SAÉ Sciences des données - Auteur : Nolan Desumeur
Étape 6 : le TEST FINAL sur 2024, le « vrai examen ».

POURQUOI UNE ANNÉE À PART ?
  Les informations et les réglages ont été choisis en regardant les résultats de 2023. Les scores de
  2023 sont donc un peu flatteurs : on a gardé ce qui marchait le mieux sur cette année-là.
  2024 n'a servi à aucun choix. Elle montre ce que valent vraiment les modèles sur une année neuve.

LA RÈGLE
  On applique les modèles tels quels et on ne change RIEN à cause des résultats de 2024, sinon ce
  ne serait plus un vrai test.

Les modèles apprennent toujours sur 2019 à 2022.

Lancement : python test_final.py
"""

import pandas as pd

import modeliser
import regression
from nettoyer_explorer import titre

ANNEE_TEST = 2024


def tester(apprentissage, test):
    """Apprend sur `apprentissage`, note les modèles sur `test`.

    Rend deux tableaux (une ligne par modèle) : la classification, puis la régression.
    """
    informations = modeliser.ESSENTIEL
    probas = modeliser.entrainer_sur(apprentissage, test, informations)[1]
    classification = pd.DataFrame({nom: modeliser.mesurer(test["grave"], p) for nom, p in probas.items()}).T
    scores = regression.entrainer_sur(apprentissage, test, informations)[1]
    notes = pd.DataFrame({nom: regression.mesurer(test, p) for nom, p in scores.items()}).T
    return classification, notes


def main():
    print("Script écrit par Nolan Desumeur")
    df = modeliser.charger()
    apprentissage = df[df["an"].isin(modeliser.ANNEES_APPRENTISSAGE)]
    test = df[df["an"] == ANNEE_TEST]
    classification, notes = tester(apprentissage, test)

    titre(f"TEST FINAL {ANNEE_TEST} : {len(test)} accidents, {test['grave'].mean() * 100:.1f} % graves, "
          f"{test['mortel'].mean() * 100:.1f} % mortels")
    print("\n   Classification (grave / pas grave, seuil 50 %) :")
    print(classification.round(3).to_string())
    print("\n   Régression (score 0 à 2) :")
    print(notes.round(4).to_string())


if __name__ == "__main__":
    main()
