"""
SAÉ Sciences des données - Auteur : Nolan Desumeur
Étape 2 : explorer et nettoyer les données.

Lit accidents_meteo_2019_2024.csv, affiche un aperçu des données, les nettoie
(lignes sans météo, codes -1, valeurs aberrantes, cases vides), regarde la
répartition de "grave" et enregistre accidents_propres.csv.

LES ANNÉES : 2019-2022 servent à apprendre, 2023 à choisir les réglages, 2024 au test final. Les
valeurs utilisées pour remplir les cases vides sont calculées sur 2019-2022 seulement.

Lancement : python nettoyer_explorer.py   (après recuperer_et_relier.py)
"""

import numpy as np
import pandas as pd

# ---- A. PARAMÈTRES ----

FICHIER_ENTREE = "accidents_meteo_2019_2024.csv"
FICHIER_SORTIE = "accidents_propres.csv"

# Colonnes "code" : une valeur = une catégorie (1 = plein jour, 2 = crépuscule...).
# Dans les fichiers BAAC, -1 veut dire "non renseigné".
COLONNES_CODES = ["lum", "int", "atm", "col", "surf", "plan", "prof", "infra", "situ"]

# Les modèles apprennent jusqu'à cette année ; la suite sert à les tester.
DERNIERE_ANNEE_APPRENTISSAGE = 2022

# Vitesses maximales autorisées qui existent vraiment sur les routes françaises.
VITESSES_VALIDES = list(range(10, 131, 10))

# Un âge au-dessus de 100 ans est considéré comme une erreur de saisie.
AGE_MAX_VALIDE = 100

# La France métropolitaine tient dans ce rectangle (degrés) : en dehors = coordonnée fausse.
LAT_MIN, LAT_MAX = 41.0, 52.0
LONG_MIN, LONG_MAX = -5.5, 10.0

# Le vent et l'humidité sont vides pour des départements entiers (92, 93, 94) : on les retire.
COLONNES_A_SUPPRIMER = ["vent_ms", "humidite_pct", "nb_stations"]

# Variables connues seulement après l'accident (voir la partie E).
VARIABLES_APRES_ACCIDENT = ["nb_usagers", "pieton", "sans_equipement", "tous_equipes", "age_min", "age_max"]


# ---- Petites fonctions d'affichage ----

def titre(texte):
    print("\n" + "=" * 78 + f"\n{texte}\n" + "=" * 78)


# ---- B. APERÇU AVANT NETTOYAGE ----

def apercu_brut(df):
    titre("B. APERÇU DES DONNÉES BRUTES")
    print(f"   {len(df)} lignes (1 ligne = 1 accident), {df.shape[1]} colonnes\n")

    print("   Types des colonnes :")
    print(df.dtypes.to_string())

    print("\n   Statistiques des colonnes numériques :")
    print(df.describe().T[["count", "mean", "min", "50%", "max"]].round(2).to_string())

    print("\n   Valeurs manquantes (cases vides) :")
    vides = df.isna().sum()
    print(vides[vides > 0].to_string())

    print("\n   Codes -1 « non renseigné » :")
    # nbv contient du texte (ex. ' -1', '#VALEURMULTI') : on le lit comme un nombre
    nombres = df[COLONNES_CODES + ["vma", "nbv"]].apply(pd.to_numeric, errors="coerce")
    moins_un = (nombres == -1).sum()
    print(moins_un[moins_un > 0].to_string())


# ---- C. NETTOYAGE ----

def nettoyer(df):
    titre("C. NETTOYAGE")
    depart = len(df)

    # 1. Lignes sans météo : on les supprime
    # Cause : certaines stations n'existaient pas encore (ex. Seine-Saint-Denis avant 2022).
    # Cela concerne ~3,5 % des accidents : on garde une base très grande.
    # Limite à signaler : la Seine-Saint-Denis est un peu moins représentée.
    avant = len(df)
    df = df.dropna(subset=["pluie_mm", "temperature_c"]).copy()
    print(f"   1. Lignes sans météo supprimées : {avant - len(df)} ({(avant - len(df)) / avant * 100:.1f} %)")

    # 2. Vent et humidité : on supprime les colonnes
    # Elles sont vides pour des départements entiers (stations qui ne les mesurent pas).
    # Les remplir inventerait des valeurs : on garde seulement pluie et température.
    df = df.drop(columns=COLONNES_A_SUPPRIMER)
    print(f"   2. Colonnes supprimées : {', '.join(COLONNES_A_SUPPRIMER)}")

    # 3. Codes -1 « non renseigné » -> case vide
    # nbv (nombre de voies) est lu comme du texte dans le fichier : on le convertit en nombre,
    # les textes illisibles (ex. '#VALEURMULTI') deviennent des cases vides.
    df["nbv"] = pd.to_numeric(df["nbv"], errors="coerce")
    colonnes = COLONNES_CODES + ["vma", "nbv"]
    df[colonnes] = df[colonnes].replace(-1, np.nan)
    print("   3. Codes -1 remplacés par des cases vides")

    # 4. Valeurs aberrantes -> case vide
    # Vitesse maximale : on ne garde que les vraies vitesses (10, 20, ... 130 km/h).
    vma_fausse = df["vma"].notna() & ~df["vma"].isin(VITESSES_VALIDES)
    df.loc[vma_fausse, "vma"] = np.nan
    # Âge : au-dessus de 100 ans = erreur de saisie.
    ages_faux = int(((df["age_min"] > AGE_MAX_VALIDE) | (df["age_max"] > AGE_MAX_VALIDE)).sum())
    for col in ["age_min", "age_max"]:
        df.loc[df[col] > AGE_MAX_VALIDE, col] = np.nan
    # Coordonnées GPS : en dehors de la métropole = fausses.
    hors_france = ~df["lat"].between(LAT_MIN, LAT_MAX) | ~df["long"].between(LONG_MIN, LONG_MAX)
    hors_france &= df["lat"].notna() | df["long"].notna()  # une case déjà vide n'est pas une erreur
    df.loc[hors_france, ["lat", "long"]] = np.nan
    print(f"   4. Valeurs aberrantes mises à vide : vitesse {vma_fausse.sum()}, "
          f"âge {ages_faux} lignes, "
          f"coordonnées {hors_france.sum()}")

    # 5. Remplir les cases vides restantes
    # Peu de cases sont vides : on remplace par une valeur « typique » pour garder la ligne.
    #   - code (catégorie)     -> la valeur la plus fréquente
    #   - nombre de voies, âge -> la médiane
    #   - vitesse              -> la médiane des routes de même catégorie (autoroute, communale...)
    # Les coordonnées GPS restent vides : on ne s'en sert pas pour le modèle.
    vides = df[COLONNES_CODES + ["vma", "nbv", "age_min", "age_max"]].isna().sum()
    print("   5. Cases vides remplies : " + ", ".join(f"{c} {n}" for c, n in vides[vides > 0].items()))
    # Ces valeurs sont calculées sur les seules années d'apprentissage : le modèle ne doit rien
    # tirer des années qui servent à le tester.
    reference = df[df["an"] <= DERNIERE_ANNEE_APPRENTISSAGE]
    for col in COLONNES_CODES:
        df[col] = df[col].fillna(reference[col].mode()[0])
    df["vma"] = df["vma"].fillna(df["catr"].map(reference.groupby("catr")["vma"].median()))
    df["vma"] = df["vma"].fillna(reference["vma"].median())
    for col in ["nbv", "age_min", "age_max"]:
        df[col] = df[col].fillna(reference[col].median())
    # Les cases vides avaient transformé ces colonnes en décimaux (1.0) : retour aux entiers
    entiers = COLONNES_CODES + ["vma", "nbv", "age_min", "age_max"]
    df[entiers] = df[entiers].astype(int)

    # 6. Nouvelles colonnes utiles
    # heure (0 à 23) et jour de la semaine (0 = lundi) sont plus faciles à utiliser que hrmn.
    df["heure"] = df["hrmn"].str[:2].astype(int)
    df["jour_semaine"] = pd.to_datetime(dict(year=df["an"], month=df["mois"], day=df["jour"])).dt.dayofweek
    print("   6. Colonnes ajoutées : heure, jour_semaine")

    # Contrôle final
    print(f"\n   Bilan : {depart} lignes au départ, {len(df)} à l'arrivée "
          f"({(depart - len(df)) / depart * 100:.1f} % supprimées)")
    cases_vides = df.drop(columns=["lat", "long"]).isna().sum().sum()
    assert cases_vides == 0, "Il reste des cases vides (hors GPS) !"
    assert df["Num_Acc"].is_unique, "Un accident apparaît deux fois !"
    return df


# ---- D. EXPLORATION ----

def explorer(df):
    titre("D. EXPLORATION")

    # (on ne corrige pas ce déséquilibre pour l'instant : on le constate)
    compte = df["grave"].value_counts().sort_index()
    print("   Répartition de « grave » (0 = non grave, 1 = au moins un tué ou hospitalisé) :")
    for valeur, n in compte.items():
        print(f"      {valeur} : {n} accidents ({n / len(df) * 100:.1f} %)")


# ---- E. VARIABLES CONNUES APRÈS L'ACCIDENT ----

def signaler_variables_apres():
    titre("E. VARIABLES CONNUES APRÈS L'ACCIDENT")
    # Les variables tirées du fichier « usagers » décrivent les victimes (nombre de personnes,
    # piéton, âge, équipement) : on ne les connaît qu'APRÈS l'accident. Elles restent dans le
    # fichier propre pour l'analyse, mais les modèles ne les reçoivent jamais. "mortel" est une
    # autre forme de la réponse : il est interdit aussi.
    print(f"   À ne pas donner aux modèles : {', '.join(VARIABLES_APRES_ACCIDENT)}, mortel")
    print("   Le choix des informations données aux modèles est fait dans modeliser.py.")


# ---- PROGRAMME PRINCIPAL ----

def main():
    print("Script écrit par Nolan Desumeur")
    # dtype str : on garde les zéros devant (dep 01, commune 01001) et le texte de nbv
    df = pd.read_csv(FICHIER_ENTREE, sep=";", dtype={"Num_Acc": str, "dep": str, "com": str, "nbv": str},
                     low_memory=False)
    apercu_brut(df)
    df = nettoyer(df)
    explorer(df)
    signaler_variables_apres()

    titre("F. SAUVEGARDE")
    df.to_csv(FICHIER_SORTIE, sep=";", index=False)
    print(f"   Fichier enregistré : {FICHIER_SORTIE} ({len(df)} lignes, {df.shape[1]} colonnes)")


if __name__ == "__main__":
    main()
