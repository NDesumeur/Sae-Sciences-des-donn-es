"""
SAÉ Sciences des données - Auteur : Nolan Desumeur
Étape 1 : récupérer les données et les relier.

- télécharge les accidents (BAAC) de 2019 à 2024 et garde la métropole
- fait une ligne par accident (grave = au moins un tué ou hospitalisé)
- télécharge la météo horaire par département (moyenne des stations)
- convertit l'heure de l'accident en UTC et ajoute la météo correspondante
- enregistre le résultat dans accidents_meteo_2019_2024.csv

Les 6 années sont récupérées ici. Leur rôle vient plus tard : 2019-2022 pour apprendre, 2023 pour
choisir les réglages, 2024 pour le test final.

Lancement : python recuperer_et_relier.py   (pip install pandas requests numpy)
Le premier lancement est long (beaucoup de fichiers météo). Les fichiers déjà
téléchargés sont gardés, on peut donc relancer si ça s'arrête.
Les heures sans mesure météo restent vides, on les traite à l'étape suivante.
"""

import os
import re
import time

import numpy as np
import pandas as pd
import requests

# ---- A. PARAMÈTRES (à modifier si besoin) ----

ANNEES = list(range(2019, 2025))          # 2019 à 2024

# Départements de métropole (la Corse s'écrit 2A et 2B dans les accidents)
DEPARTEMENTS_METRO = [f"{i:02d}" for i in range(1, 96) if i != 20] + ["2A", "2B"]

# Pour faire un essai rapide, on peut mettre par exemple ["69", "13", "33"]
DEPARTEMENTS = DEPARTEMENTS_METRO

# Variables météo gardées : pluie de l'heure (mm), vent (m/s),
# température (°C), humidité (%)
VARIABLES_METEO = {"RR1": "pluie_mm", "FF": "vent_ms",
                   "T": "temperature_c", "U": "humidite_pct"}

# Mettre True pour supprimer les gros fichiers météo une fois résumés
# (le résumé par département est gardé, il est beaucoup plus petit)
SUPPRIMER_METEO_BRUTE = False

DOSSIER_DONNEES = "donnees"
FICHIER_RESULTAT = f"accidents_meteo_{ANNEES[0]}_{ANNEES[-1]}.csv"

ID_ACCIDENTS = "53698f4ca3a729239d2036df"
ID_METEO = "donnees-climatologiques-de-base-horaires"


# ---- B. TÉLÉCHARGEMENT (fonctions communes accidents et météo) ----

def avec_reessais(action):
    """data.gouv.fr renvoie parfois des erreurs 503 passagères : on réessaie."""
    # Jusqu'à ~15 min d'attente au total : assez pour une coupure Internet/DNS
    for essai in range(1, 12):
        attente = min(essai * 20, 120)
        try:
            return action()
        except requests.RequestException as e:
            if essai == 11:
                raise
            print(f"      échec ({e.__class__.__name__}), nouvel essai dans {attente} s")
            time.sleep(attente)


def lister_ressources(id_dataset):
    """Liste les fichiers d'un dataset data.gouv.fr : (titre, lien)."""
    def page(url):
        reponse = requests.get(url, timeout=60)
        reponse.raise_for_status()
        return reponse.json()

    ressources = []
    url = f"https://www.data.gouv.fr/api/2/datasets/{id_dataset}/resources/?page_size=200"
    while url:
        contenu = avec_reessais(lambda: page(url))
        ressources += [(r["title"], r["url"]) for r in contenu["data"]]
        url = contenu.get("next_page")
    return ressources


def telecharger(url, sous_dossier, nom_fichier):
    """Télécharge un fichier une seule fois. Le fichier est d'abord écrit en
    .part : un téléchargement coupé ne laisse donc pas de fichier abîmé."""
    dossier = os.path.join(DOSSIER_DONNEES, sous_dossier)
    os.makedirs(dossier, exist_ok=True)
    chemin = os.path.join(dossier, nom_fichier)

    def ecrire():
        with requests.get(url, stream=True, timeout=300) as reponse:
            reponse.raise_for_status()
            with open(chemin + ".part", "wb") as f:
                for morceau in reponse.iter_content(chunk_size=1024 * 1024):
                    f.write(morceau)

    if not os.path.exists(chemin):
        print(f"      téléchargement de {nom_fichier} ...")
        avec_reessais(ecrire)
        os.replace(chemin + ".part", chemin)
    return chemin


def noms_possibles(titre, url):
    """Un fichier peut être reconnu par son titre ou par le nom dans son lien."""
    return [titre.strip().lower(), os.path.basename(url.split("?")[0]).lower()]


# ---- C. ACCIDENTS (BAAC) ----
# 4 fichiers par an : caract (quand/où), lieux (route), véhicules, usagers (gravité)

# Le nom des fichiers change selon les années :
#   caracteristiques-2019.csv, carcteristiques-2021.csv (avec la faute),
#   caract-2023.csv ...
# On demande le nom exact "type-année.csv", ce qui écarte aussi les autres
# fichiers comme vehicules-immatricules-baac-2023.csv.
MOTIFS_ACCIDENTS = {
    "caract": r"^(caract|carct)[a-z]*",
    "lieux": r"^lieux",
    "vehicules": r"^vehicules",
    "usagers": r"^usagers",
}


def lire_csv_accidents(chemin):
    """Séparateur ';'. L'encodage change selon les années."""
    try:
        df = pd.read_csv(chemin, sep=";", dtype=str, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(chemin, sep=";", dtype=str, encoding="latin-1")
    df.columns = df.columns.str.strip()
    # En 2022, la colonne s'appelle Accident_Id au lieu de Num_Acc
    df = df.rename(columns={"Accident_Id": "Num_Acc"})
    df["Num_Acc"] = df["Num_Acc"].str.strip()
    return df


def charger_fichiers_annee(ressources, annee):
    tables = {}
    for nom, motif in MOTIFS_ACCIDENTS.items():
        regex = re.compile(motif + rf"[-_]{annee}\.csv$")
        url = next((u for t, u in ressources
                    if any(regex.match(n) for n in noms_possibles(t, u))), None)
        if url is None:
            raise SystemExit(f"Fichier '{nom}' introuvable pour {annee} sur data.gouv.fr")
        tables[nom] = lire_csv_accidents(telecharger(url, "accidents", f"{nom}-{annee}.csv"))
    return tables


# Codes du fichier véhicules (colonne catv)
CATV_DEUX_ROUES_MOTORISE = [2, 30, 31, 32, 33, 34, 41, 42, 43]
CATV_VELO = [1, 80]                     # vélo, vélo à assistance électrique
CATV_TROTTINETTE = [50, 60]             # engins de déplacement personnel
CATV_POIDS_LOURD = [13, 14, 15, 16, 17]


def resumer_vehicules(vehicules):
    """Une ligne par véhicule -> une ligne par accident."""
    catv = pd.to_numeric(vehicules["catv"], errors="coerce")
    obs = pd.to_numeric(vehicules["obs"], errors="coerce")
    v = pd.DataFrame({
        "Num_Acc": vehicules["Num_Acc"],
        "moto": catv.isin(CATV_DEUX_ROUES_MOTORISE),
        "velo": catv.isin(CATV_VELO),
        "trottinette": catv.isin(CATV_TROTTINETTE),
        "poids_lourd": catv.isin(CATV_POIDS_LOURD),
        "obstacle_fixe": obs > 0,         # arbre, glissière, mur...
    })
    resume = v.groupby("Num_Acc").agg(
        nb_vehicules=("moto", "size"),
        moto=("moto", "max"),
        velo=("velo", "max"),
        trottinette=("trottinette", "max"),
        poids_lourd=("poids_lourd", "max"),
        obstacle_fixe=("obstacle_fixe", "max"),
    )
    return resume.astype(int).reset_index()


def resumer_usagers(usagers, annee):
    """Une ligne par personne -> une ligne par accident."""
    grav = pd.to_numeric(usagers["grav"], errors="coerce")
    catu = pd.to_numeric(usagers["catu"], errors="coerce")
    secu1 = pd.to_numeric(usagers["secu1"], errors="coerce")
    age = annee - pd.to_numeric(usagers["an_nais"], errors="coerce")
    u = pd.DataFrame({
        "Num_Acc": usagers["Num_Acc"],
        # grav : 1 indemne, 2 tué, 3 hospitalisé, 4 blessé léger
        "grave": grav.isin([2, 3]),
        "mortel": grav == 2,
        "pieton": catu == 3,
        # conducteur ou passager sans aucun équipement (ceinture, casque...)
        "sans_equipement": catu.isin([1, 2]) & (secu1 == 0),
        # secu1 : -1 non renseigné, 8 impossible à déterminer
        "concerne": catu.isin([1, 2]),
        "equipe": catu.isin([1, 2]) & secu1.isin([1, 2, 3, 4, 5, 6, 7, 9]),
        "age": age,
    })
    resume = u.groupby("Num_Acc").agg(
        nb_usagers=("grave", "size"),
        grave=("grave", "max"),
        mortel=("mortel", "max"),
        pieton=("pieton", "max"),
        sans_equipement=("sans_equipement", "max"),
        nb_concernes=("concerne", "sum"),
        nb_equipes=("equipe", "sum"),
        age_min=("age", "min"),
        age_max=("age", "max"),
    ).reset_index()
    # tous équipés = au moins un conducteur ou passager, et tous notés avec un équipement.
    # Ni "sans_equipement" ni "tous_equipes" -> on ne sait pas.
    resume["tous_equipes"] = (resume["nb_concernes"] > 0) & (resume["nb_equipes"] == resume["nb_concernes"])
    resume = resume.drop(columns=["nb_concernes", "nb_equipes"])
    for col in ["grave", "mortel", "pieton", "sans_equipement", "tous_equipes"]:
        resume[col] = resume[col].astype(int)
    return resume


def construire_annee(tables, annee):
    caract, lieux = tables["caract"], tables["lieux"]
    vehicules, usagers = tables["vehicules"], tables["usagers"]

    # Vérification : chaque véhicule et chaque usager a bien un accident
    orph_veh = (~vehicules["Num_Acc"].isin(caract["Num_Acc"])).sum()
    orph_usa = (~usagers["Num_Acc"].isin(caract["Num_Acc"])).sum()

    # 1. Départements : métropole seulement (outre-mer écarté)
    # On garde la métropole ("1" devient "01", 2A et 2B restent tels quels)
    caract = caract.copy()
    caract["dep"] = caract["dep"].str.strip().str.zfill(2)
    total = len(caract)
    caract = caract[caract["dep"].isin(DEPARTEMENTS)]

    # 2. Lieux : une seule ligne par accident
    # Un accident à un carrefour a une ligne par route : on garde la première
    doublons_lieux = lieux["Num_Acc"].duplicated().sum()
    lieux = lieux.drop_duplicates("Num_Acc")
    col_lieux = ["Num_Acc", "catr", "vma", "surf", "plan", "prof", "infra", "situ", "nbv"]
    lieux = lieux[[c for c in col_lieux if c in lieux.columns]]

    # 3. Colonnes de "caract" gardées, puis jointure avec les 3 autres tables
    col_caract = ["Num_Acc", "jour", "mois", "an", "hrmn", "lum", "dep", "com",
                  "agg", "int", "atm", "col", "lat", "long"]
    df = caract[[c for c in col_caract if c in caract.columns]]

    # validate="one_to_one" : pandas s'arrête si un accident apparaît deux fois
    df = df.merge(lieux, on="Num_Acc", how="left", validate="one_to_one")
    df = df.merge(resumer_vehicules(vehicules), on="Num_Acc", how="left",
                  validate="one_to_one")
    df = df.merge(resumer_usagers(usagers, annee), on="Num_Acc", how="left",
                  validate="one_to_one")

    print(f"   {annee} : {total} accidents, {len(df)} en métropole | "
          f"lieux en double retirés : {doublons_lieux} | "
          f"véhicules sans accident : {orph_veh} | usagers sans accident : {orph_usa} | "
          f"accidents sans véhicule : {df['nb_vehicules'].isna().sum()} | "
          f"sans usager : {df['nb_usagers'].isna().sum()}")
    return df


def ajouter_heure_utc(df):
    """Heure de l'accident (heure française) -> heure UTC arrondie à l'heure pile.
    Ex : 18h40 en hiver -> 17h UTC ; 18h40 en été -> 16h UTC."""
    hrmn = df["hrmn"].str.strip().str.replace(":", "", regex=False).str.zfill(4)
    texte = (df["an"].str.strip() + df["mois"].str.strip().str.zfill(2)
             + df["jour"].str.strip().str.zfill(2) + hrmn)
    heure_locale = pd.to_datetime(texte, format="%Y%m%d%H%M", errors="coerce")

    # Changement d'heure d'octobre : l'heure entre 2h et 3h existe deux fois,
    # on la compte en heure d'hiver. En mars, l'heure qui n'existe pas est
    # avancée. Aucun accident n'est perdu.
    df["heure_utc"] = (heure_locale
                       .dt.tz_localize("Europe/Paris",
                                       ambiguous=np.zeros(len(df), dtype=bool),
                                       nonexistent="shift_forward")
                       .dt.tz_convert("UTC")
                       .dt.floor("h"))
    # Les coordonnées sont écrites avec une virgule
    for col in ["lat", "long"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].str.replace(",", "."), errors="coerce")
    return df


# ---- D. MÉTÉO (Météo-France) : relevés horaires, en UTC, par département ----

def codes_meteo(dep):
    """Codes à essayer côté Météo-France. Pour la Corse, on essaie 2A/2B puis 20."""
    return [dep, "20"] if dep in ("2A", "2B") else [dep]


def fichiers_meteo(ressources, dep, debut, fin):
    """Fichiers météo d'un département dont la période touche [debut, fin].
    Ex : H_69_2010-2019.csv.gz, H_69_previous-2020-2024.csv.gz"""
    for code in codes_meteo(dep):
        trouves = {}
        for titre, url in ressources:
            for nom in noms_possibles(titre, url):
                m = re.search(rf"^h_{code.lower()}_\D*(\d{{4}})-(\d{{4}})", nom)
                if m and int(m.group(1)) <= fin and int(m.group(2)) >= debut:
                    trouves[url] = f"H_{code}_{m.group(1)}-{m.group(2)}.csv.gz"
                    break
        if trouves:
            return [(nom, url) for url, nom in trouves.items()]
    return []


def meteo_departement(ressources, dep, debut, fin):
    """Météo moyenne du département pour chaque heure (en UTC).
    Le résultat est gardé dans un petit fichier pour ne pas tout refaire."""
    dossier = os.path.join(DOSSIER_DONNEES, "meteo_departements")
    os.makedirs(dossier, exist_ok=True)
    resume_chemin = os.path.join(dossier, f"meteo_{dep}_{debut}-{fin}.csv")
    if os.path.exists(resume_chemin):
        resume = pd.read_csv(resume_chemin)
        resume["heure_utc"] = pd.to_datetime(resume["heure_utc"], utc=True)
        return resume

    fichiers = fichiers_meteo(ressources, dep, debut, fin)
    if not fichiers:
        return None

    morceaux = []
    for nom, url in fichiers:
        chemin = telecharger(url, "meteo_brute", nom)
        colonnes = pd.read_csv(chemin, sep=";", nrows=0).columns
        utiles = ["NUM_POSTE", "AAAAMMJJHH"] + [c for c in VARIABLES_METEO if c in colonnes]
        # Lecture par blocs : les fichiers 2010-2019 sont gros, on ne garde
        # que les années qui nous intéressent
        for bloc in pd.read_csv(chemin, sep=";", usecols=utiles, chunksize=500_000,
                                dtype={"NUM_POSTE": str, "AAAAMMJJHH": str}):
            annee = bloc["AAAAMMJJHH"].str[:4].astype(int)
            # debut - 1 : minuit heure française du 1er janvier = 23h UTC la veille
            morceaux.append(bloc[annee.between(debut - 1, fin)])
        if SUPPRIMER_METEO_BRUTE:
            os.remove(chemin)

    meteo = pd.concat(morceaux)
    # Deux fichiers peuvent se chevaucher : une mesure par station et par heure
    meteo = meteo.drop_duplicates(["NUM_POSTE", "AAAAMMJJHH"])
    meteo["heure_utc"] = pd.to_datetime(meteo["AAAAMMJJHH"], format="%Y%m%d%H", utc=True)

    mesures = [c for c in VARIABLES_METEO if c in meteo.columns]
    resume = meteo.groupby("heure_utc")[mesures].mean()   # les cases vides sont ignorées
    resume["nb_stations"] = meteo.groupby("heure_utc")["NUM_POSTE"].nunique()
    resume = resume.rename(columns=VARIABLES_METEO).reset_index()
    resume.to_csv(resume_chemin, index=False)
    return resume


def charger_meteo(departements, debut, fin):
    ressources = lister_ressources(ID_METEO)
    print(f"   {len(ressources)} fichiers météo listés sur data.gouv.fr")
    morceaux, sans_meteo = [], []
    for i, dep in enumerate(departements, 1):
        print(f"   [{i}/{len(departements)}] département {dep}")
        resume = meteo_departement(ressources, dep, debut, fin)
        if resume is None:
            sans_meteo.append(dep)
            continue
        resume["dep"] = dep
        morceaux.append(resume)
    if sans_meteo:
        print(f"   ATTENTION, pas de fichier météo pour : {', '.join(sans_meteo)}")
    if not morceaux:
        raise SystemExit("Aucun fichier météo trouvé.")
    return pd.concat(morceaux, ignore_index=True)


# ---- E. PROGRAMME PRINCIPAL ----

def main():
    print("Script écrit par Nolan Desumeur")
    debut, fin = ANNEES[0], ANNEES[-1]

    print(f"\n[1] Accidents {debut}-{fin} (une ligne par accident)")
    ressources = lister_ressources(ID_ACCIDENTS)
    annees = [construire_annee(charger_fichiers_annee(ressources, a), a) for a in ANNEES]
    accidents = pd.concat(annees, ignore_index=True)
    assert accidents["Num_Acc"].is_unique, "Un même accident apparaît deux fois !"
    accidents = ajouter_heure_utc(accidents)
    print(f"   total : {len(accidents)} accidents | "
          f"date/heure illisible : {accidents['heure_utc'].isna().sum()}")

    print(f"\n[2] Météo horaire {debut}-{fin}")
    meteo = charger_meteo(sorted(accidents["dep"].unique()), debut, fin)

    # Jointure : département + heure UTC
    print("\n[3] Lien accidents <-> météo (département + date + heure UTC)")
    df = accidents.merge(meteo, on=["dep", "heure_utc"], how="left",
                         validate="many_to_one")
    assert len(df) == len(accidents), "La jointure météo a créé ou perdu des lignes !"

    # Vérifications : part d'accidents avec météo, et cases météo vides
    trouve = df["nb_stations"].notna()
    print(f"   accidents avec une ligne météo trouvée : {trouve.mean() * 100:.1f} %")
    print("   heures sans mesure (case vide), par variable :")
    for col in VARIABLES_METEO.values():
        if col in df.columns:
            print(f"      {col:<14} {df[col].isna().mean() * 100:5.1f} % vide")

    print("\n[4] Résumé par année")
    par_annee = df.groupby("an").agg(accidents=("Num_Acc", "size"),
                                     part_graves=("grave", "mean"))
    par_annee["meteo_trouvee"] = trouve.groupby(df["an"]).mean()
    for an, ligne in par_annee.iterrows():
        print(f"   {an} : {int(ligne['accidents']):>6} accidents | "
              f"graves : {ligne['part_graves'] * 100:4.1f} % | "
              f"météo trouvée : {ligne['meteo_trouvee'] * 100:5.1f} %")

    print(f"\n   {len(df)} lignes, {df.shape[1]} colonnes")
    apercu = ["Num_Acc", "dep", "hrmn", "lum", "moto", "sans_equipement",
              "grave", "pluie_mm", "vent_ms", "temperature_c"]
    print(df[[c for c in apercu if c in df.columns]].head().to_string(index=False))

    df.to_csv(FICHIER_RESULTAT, sep=";", index=False)
    print(f"\nFichier enregistré : {FICHIER_RESULTAT}")


if __name__ == "__main__":
    main()
