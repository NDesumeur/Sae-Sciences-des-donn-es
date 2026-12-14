"""
SAÉ Sciences des données - Auteur : Nolan Desumeur
Étape 7 : le BILAN. On note toutes les méthodes dans un seul tableau.

COMMENT LIRE LES NOTES
  Résultats sur 5  : le gain par rapport à « sans modèle », comparé au meilleur de la même famille.
                     5 = le meilleur, 0 = pas mieux que sans modèle. Mesuré sur 2024, avec l'AUC
                     pour « grave ou pas » et l'erreur RMSE pour le score.
  Simplicité sur 5 : facilité à expliquer la méthode. C'est NOTRE jugement, pas une mesure.
  Rapidité sur 5   : d'après le temps d'apprentissage mesuré (moins de 1 s = 5).
  Note sur 20      : 2 x Résultats + Simplicité + Rapidité. Les résultats comptent donc pour moitié.
  « Sans modèle » ne reçoit pas de note : il sert seulement de point de comparaison.

Les modèles apprennent sur 2019-2022. Aucun réglage n'est changé ici.

Lancement : python bilan.py
"""

import time

import numpy as np
from sklearn.metrics import roc_auc_score

import modeliser
import regression
import test_final
from nettoyer_explorer import titre

# Notre jugement sur la facilité à expliquer chaque méthode, de 1 (difficile) à 5 (évident)
SIMPLICITE = {
    "Régression logistique": 4, "Arbre de décision": 3, "Forêt aléatoire": 2,
    "Régression linéaire": 4, "Arbre de régression": 3, "Forêt de régression": 2,
}
# Temps d'apprentissage en secondes -> note de rapidité
PALIERS = [(1, 5), (3, 4), (10, 3), (60, 2)]


# Les types de route regardés dans l'analyse des erreurs (codes BAAC de la colonne catr)
ROUTES = [("Autoroute", [1]), ("Nationale", [2]), ("Départementale", [3]), ("Communale", [4])]


# Les méthodes qui se correspondent d'une étude à l'autre : (nom court, étude 1, étude 2)
PAIRES = [("Linéaire", "Régression logistique", "Régression linéaire"),
          ("Arbre", "Arbre de décision", "Arbre de régression"),
          ("Forêt", "Forêt aléatoire", "Forêt de régression")]


def note_rapidite(secondes):
    return next((note for limite, note in PALIERS if secondes < limite), 1)


def evaluer(apprentissage, validation, test):
    """Une ligne par méthode, sous forme de dictionnaire."""
    variables = modeliser.ESSENTIEL
    categories = [v for v in variables if v in modeliser.CATEGORIES]
    nombres = [v for v in variables if v not in modeliser.CATEGORIES]
    familles = [
        ("Grave ou pas", modeliser.creer_modeles(categories, nombres), apprentissage["grave"],
         lambda modele, df: modeliser.mesurer(df["grave"], modele.predict_proba(df[variables])[:, 1]), "AUC", 1),
        ("Score 0 à 2", regression.creer_modeles(categories, nombres), regression.score(apprentissage),
         lambda modele, df: regression.mesurer(df, modele.predict(df[variables])), "RMSE", -1),
    ]
    lignes = []
    for famille, modeles, reponse, mesurer, cle, sens in familles:   # sens -1 : plus petit = mieux
        mesures = []
        for nom, modele in modeles.items():
            debut = time.time()
            modele.fit(apprentissage[variables], reponse)
            duree = time.time() - debut
            mesures.append((nom, duree, mesurer(modele, validation), mesurer(modele, test)))
        sans_modele = mesures[0][3][cle]   # le premier de la liste est toujours la référence
        meilleur_gain = max(sens * (m24[cle] - sans_modele) for _, _, _, m24 in mesures)
        for rang, (nom, duree, m23, m24) in enumerate(mesures):
            ligne = {"famille": famille, "méthode": nom, "mesure": cle, "2023": m23[cle], "2024": m24[cle],
                     "détail": m24, "durée": duree, "note": None}
            if rang:
                ligne["résultats"] = 5 * sens * (m24[cle] - sans_modele) / meilleur_gain
                ligne["simplicité"] = SIMPLICITE[nom]
                ligne["rapidité"] = note_rapidite(duree)
                ligne["note"] = 2 * ligne["résultats"] + ligne["simplicité"] + ligne["rapidité"]
            lignes.append(ligne)
    return lignes


def analyser_erreurs(apprentissage, test):
    """Où la forêt « grave ou pas » se trompe-t-elle ? Rend deux choses :
    - les 4 cas possibles, ramenés à 100 accidents de 2024 ;
    - une ligne par type de route : (nom, part de graves, graves repérés, alertes justes)."""
    modeles, probas = modeliser.entrainer_sur(apprentissage, test, modeliser.ESSENTIEL)
    annonce = probas["Forêt aléatoire"] >= 0.5
    reel = (test["grave"] == 1).to_numpy()
    cas = {"graves repérés": 100 * (reel & annonce).mean(), "graves manqués": 100 * (reel & ~annonce).mean(),
           "fausses alertes": 100 * (~reel & annonce).mean(), "non graves bien classés": 100 * (~reel & ~annonce).mean()}
    routes = []
    for nom, codes in ROUTES:
        ici = test["catr"].isin(codes).to_numpy()
        routes.append((nom, reel[ici].mean(), annonce[ici][reel[ici]].mean(),
                       reel[ici][annonce[ici]].mean() if annonce[ici].any() else None))
    return cas, routes


def comparer_etudes(apprentissage, donnees):
    """Ajouter « mortel » abîme-t-il la prévision de « grave » ?

    Étude 1 : le modèle apprend « grave ou pas ». Étude 2 : il apprend la note 0, 1, 2.
    Pour comparer à armes égales, les deux signalent le MÊME NOMBRE d'accidents : ceux que l'étude 1
    annonce « grave » (probabilité d'au moins 50 %) et, pour l'étude 2, les mieux notés.
    Rend une ligne par paire de méthodes et par étude.
    """
    variables = modeliser.ESSENTIEL
    probas = modeliser.entrainer_sur(apprentissage, donnees, variables)[1]
    notes = regression.entrainer_sur(apprentissage, donnees, variables)[1]
    grave, mortel = donnees["grave"].to_numpy(), donnees["mortel"].to_numpy()
    lignes = []
    for famille, etude1, etude2 in PAIRES:
        nombre = int((probas[etude1] >= 0.5).sum())
        for etude, valeurs in [("grave ou pas", probas[etude1]), ("note 0 à 2", notes[etude2])]:
            signales = np.argsort(-valeurs, kind="stable")[:nombre]
            lignes.append({"méthode": famille, "étude": etude, "AUC grave": roc_auc_score(grave, valeurs),
                           "graves repérés": grave[signales].sum() / grave.sum(),
                           "alertes justes": grave[signales].mean(),
                           "AUC mortel": roc_auc_score(mortel, valeurs)})
    return lignes


def tableau_texte(lignes):
    """Le tableau prêt à afficher : une liste de lignes de texte, la première étant les titres."""
    def virgule(valeur, decimales):
        return f"{valeur:.{decimales}f}".replace(".", ",")

    sortie = [["Question", "Méthode", "Mesure", "2023", "2024", "Résultats /5", "Simplicité /5", "Rapidité /5",
               "Note /20"]]
    for x in lignes:
        notes = (["", "", "", "repère"] if x["note"] is None else
                 [virgule(x["résultats"], 1), str(x["simplicité"]), str(x["rapidité"]), virgule(x["note"], 1)])
        nom = "Sans modèle" if x["note"] is None else x["méthode"]
        sortie.append([x["famille"], nom, x["mesure"], virgule(x["2023"], 3), virgule(x["2024"], 3), *notes])
    return sortie


def main():
    print("Script écrit par Nolan Desumeur")
    df = modeliser.charger()
    apprentissage = df[df["an"].isin(modeliser.ANNEES_APPRENTISSAGE)]
    validation = df[df["an"] == modeliser.ANNEE_VALIDATION]
    test = df[df["an"] == test_final.ANNEE_TEST]
    titre("BILAN DE TOUTES LES MÉTHODES (AUC : plus haut = mieux ; RMSE : plus bas = mieux)")
    for ligne in tableau_texte(evaluer(apprentissage, validation, test)):
        print(f"{ligne[0]:<13} {ligne[1]:<23} " + " ".join(f"{c:>13}" for c in ligne[2:]))

    for annee, donnees in [(modeliser.ANNEE_VALIDATION, validation), (test_final.ANNEE_TEST, test)]:
        titre(f"AJOUTER « MORTEL » CHANGE-T-IL LA PRÉVISION DE « GRAVE » ? ({annee})")
        for x in comparer_etudes(apprentissage, donnees):
            print(f"   {x['méthode']:<9} {x['étude']:<13} AUC grave {x['AUC grave']:.3f} | repérés "
                  f"{x['graves repérés']:.1%} | justes {x['alertes justes']:.1%} | AUC mortel {x['AUC mortel']:.3f}")

    cas, routes = analyser_erreurs(apprentissage, test)
    titre("OÙ LA FORÊT SE TROMPE-T-ELLE ? (2024)")
    print("   Sur 100 accidents : " + ", ".join(f"{v:.0f} {nom}" for nom, v in cas.items()))
    for nom, part, reperes, justes in routes:
        print(f"   {nom:<15} {part:.0%} de graves | {reperes:.0%} repérés | {justes:.0%} d'alertes justes")


if __name__ == "__main__":
    main()
