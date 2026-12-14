"""
SAÉ Sciences des données - Auteur : Nolan Desumeur
Étape 3 : analyser et visualiser.

Fait des graphiques dans le dossier graphiques/ et classe les variables selon
ce qu'elles apprennent sur la gravité d'un accident.

Ce programme DÉCRIT les données de 2019 à 2024 (comptages et pourcentages). Il n'entraîne aucun
modèle : le découpage apprentissage (2019-2022) / choix (2023) / test (2024) est dans modeliser.py.

Lancement : python analyser_visualiser.py   (après nettoyer_explorer.py)
Installation : pip install pandas matplotlib
"""

import os

import matplotlib

matplotlib.use("Agg")  # dessine dans des fichiers, sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FICHIER_PROPRE = "accidents_propres.csv"
# Pour COMPTER les accidents : le fichier brut, car le nettoyage supprime les lignes sans météo
FICHIER_COMPLET = "accidents_meteo_2019_2024.csv"
DOSSIER = "graphiques"

PRINCIPAL, SECOND, GRIS = "#4a6274", "#b7834f", "#555555"
APRES_ACCIDENT = ["nb_usagers", "pieton", "sans_equipement", "age_min", "age_max"]
# Noms lisibles pour les graphiques
NOMS_VARIABLES = {
    "dep": "Département", "catr": "Catégorie de route", "vma": "Vitesse maximale", "agg": "En agglomération",
    "col": "Type de collision", "nbv": "Nombre de voies", "nb_vehicules": "Nombre de véhicules",
    "situ": "Emplacement sur la route", "obstacle_fixe": "Obstacle fixe", "plan": "Tracé (courbe)",
    "age_min": "Âge du plus jeune", "age_max": "Âge du plus âgé", "nb_usagers": "Nombre d'usagers",
    "int": "Type d'intersection", "lum": "Luminosité", "prof": "Pente", "jour_semaine": "Jour de la semaine",
    "sans_equipement": "Équipement de sécurité", "heure": "Heure", "mois": "Mois", "temperature_c": "Température",
    "moto": "Moto", "pluie_mm": "Pluie", "atm": "Météo notée (BAAC)", "velo": "Vélo",
    "trottinette": "Trottinette", "surf": "État de la chaussée", "poids_lourd": "Poids lourd", "an": "Année",
    "infra": "Aménagement", "jour": "Jour du mois", "pieton": "Piéton",
}
NOMS_MOIS = ["Janv", "Févr", "Mars", "Avr", "Mai", "Juin", "Juil", "Août", "Sept", "Oct", "Nov", "Déc"]

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.axisbelow": True, "grid.color": "#e4e4e4",
                     "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"]})


def enregistrer(nom):
    """Met en page le graphique en cours et l'enregistre dans le dossier graphiques/."""
    plt.tight_layout()
    plt.savefig(os.path.join(DOSSIER, nom), dpi=150)
    plt.close()


def barres(ax, valeurs, etiquettes, titre, format_valeur="{:.0f}"):
    """Barres verticales avec la valeur écrite au-dessus."""
    dessin = ax.bar(etiquettes, valeurs, color=PRINCIPAL, width=0.7)
    if len(valeurs) <= 12:  # au-delà, les nombres se chevauchent
        ax.bar_label(dessin, labels=[format_valeur.format(v) for v in valeurs], padding=2, fontsize=8,
                     bbox={"fc": "white", "ec": "none", "pad": 1})
    ax.set_title(titre)
    ax.grid(axis="y")


def quatre_cas(df, a, b, noms, titre, fichier, non_a=None):
    """Part de graves pour les 4 combinaisons de deux conditions vrai/faux."""
    non_a = ~a if non_a is None else non_a
    cas = [df[a & b], df[a & ~b], df[non_a & b], df[non_a & ~b]]
    parts = [c["grave"].mean() * 100 for c in cas]
    etiquettes = [f"{nom}\n({len(c):,} accidents)".replace(",", " ") for nom, c in zip(noms, cas)]
    fig, ax = plt.subplots(figsize=(9, 5))
    barres(ax, parts, etiquettes, titre, "{:.1f} %")
    ax.axhline(df["grave"].mean() * 100, color=GRIS, linestyle="--", label="moyenne de tous les accidents")
    ax.set_ylabel("Accidents graves (%)")
    ax.set_ylim(0, max(parts) * 1.25)
    ax.legend(frameon=False)
    ax.tick_params(axis="x", labelsize=8)
    enregistrer(fichier)
    print(f"\n   {titre}")
    for nom, c, p in zip(noms, cas, parts):
        print(f"      {nom.replace(chr(10), ' '):<40} {p:5.1f} %  ({len(c)} accidents)")


def graphiques_comptage(complet):
    """Compte les accidents (par année, mois, heure...), sur le fichier complet."""
    annees = complet["an"].nunique()
    par_mois = complet["mois"].value_counts().sort_index() / annees
    fig, ax = plt.subplots(figsize=(9, 4.5))
    barres(ax, par_mois.values, NOMS_MOIS,
           f"Nombre moyen d'accidents par mois ({complet['an'].min()}-{complet['an'].max()})")
    ax.set_ylabel("Accidents (moyenne par an)")
    enregistrer("2_accidents_par_mois.png")

    par_an = complet["an"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    barres(ax, par_an.values, par_an.index.astype(str), "Nombre d'accidents par année (métropole)")
    ax.set_ylabel("Accidents")
    enregistrer("3_accidents_par_annee.png")


def en_categories(df):
    """Regroupe les nombres en classes pour comparer toutes les variables de la même façon."""
    c = df.drop(columns=["Num_Acc", "grave", "mortel", "hrmn", "heure_utc", "com", "lat", "long"]).copy()
    # équipement en trois groupes : sans / tous équipés / inconnu
    c["sans_equipement"] = np.select([c["sans_equipement"] == 1, c["tous_equipes"] == 1], ["sans", "équipés"], "inconnu")
    c = c.drop(columns="tous_equipes")
    c["pluie_mm"] = pd.cut(c["pluie_mm"], [-1, 0, 0.5, 2, np.inf])
    c["temperature_c"] = pd.cut(c["temperature_c"], [-np.inf, 0, 5, 10, 15, 20, 25, 30, np.inf])
    for col in ["age_min", "age_max"]:
        c[col] = pd.cut(c[col], [-1, 14, 18, 25, 35, 45, 55, 65, 75, np.inf])
    for col, maximum in [("nb_usagers", 6), ("nb_vehicules", 4), ("nbv", 6)]:
        c[col] = c[col].clip(upper=maximum)
    return c


def utilite(categories, grave):
    """Score d'une variable : de combien de points la part de graves de chaque catégorie
    s'écarte de la moyenne, pondéré par le nombre d'accidents de la catégorie.
    0 = connaître la variable n'apprend rien."""
    moyenne = grave.mean()
    scores = {}
    for col in categories:
        groupes = grave.groupby(categories[col], observed=True).agg(["size", "mean"])
        scores[col] = (groupes["size"] * (groupes["mean"] - moyenne).abs()).sum() / len(grave) * 100
    return pd.Series(scores).sort_values()


def graphique_utilite(scores):
    """Classe les variables de la plus utile à la moins utile."""
    couleurs = [SECOND if v in APRES_ACCIDENT else PRINCIPAL for v in scores.index]
    fig, ax = plt.subplots(figsize=(9, 9))
    dessin = ax.barh([NOMS_VARIABLES.get(v, v) for v in scores.index], scores.values, color=couleurs)
    ax.bar_label(dessin, fmt="%.1f", padding=2, fontsize=8)
    ax.set_title("Score de chaque variable")
    ax.set_xlabel("Écart moyen à la part globale d'accidents graves (points)")
    ax.grid(axis="x")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=PRINCIPAL), plt.Rectangle((0, 0), 1, 1, color=SECOND)],
              labels=["connue au moment de l'accident", "connue seulement après"], loc="lower right", frameon=False)
    enregistrer("5_utilite_variables.png")


def graphique_utile_inutile(df):
    """Même échelle partout : en haut les barres varient beaucoup, en bas elles sont presque plates."""
    panneaux = [
        ("catr", "Utile : type de route", {1: "Auto-\nroute", 2: "Natio-\nnale", 3: "Départe-\nmentale", 4: "Commu-\nnale"}),
        ("lum", "Utile : luminosité", {1: "Jour", 2: "Aube/\ncrép.", 3: "Nuit sans\néclairage", 5: "Nuit\néclairée"}),
        ("obstacle_fixe", "Utile : obstacle fixe heurté", {0: "Non", 1: "Oui"}),
        ("pluie", "Peu utile : pluie", {False: "Sans", True: "Avec"}),
        ("temperature", "Peu utile : température", {t: t for t in ["< 5 °C", "5-15 °C", "15-25 °C", "> 25 °C"]}),
        ("jour", "Peu utile : jour du mois", {i: str(i) if i % 5 == 1 else " " * i for i in range(1, 32)}),
    ]
    df = df.assign(pluie=df["pluie_mm"] > 0,
                   temperature=pd.cut(df["temperature_c"], [-np.inf, 5, 15, 25, np.inf],
                                      labels=["< 5 °C", "5-15 °C", "15-25 °C", "> 25 °C"]).astype(str))
    fig, axes = plt.subplots(3, 2, figsize=(9, 10), sharey=True)
    # axes.T : les 3 variables utiles à gauche, les 3 peu utiles à droite
    for ax, (col, titre, noms) in zip(axes.T.flat, panneaux):
        # reindex et pas [liste] : une liste [False, True] serait prise comme un filtre
        parts = df.groupby(col)["grave"].mean().reindex(list(noms)) * 100
        barres(ax, parts.values, list(noms.values()), titre)
        ax.axhline(df["grave"].mean() * 100, color=GRIS, linestyle="--")
        ax.tick_params(axis="x", labelsize=8)
    axes[0, 0].set_ylim(0, 70)
    for ax in axes[:, 0]:
        ax.set_ylabel("Accidents graves (%)")
    fig.suptitle("Part d'accidents graves (pointillés : moyenne générale)")
    enregistrer("6_utile_ou_inutile.png")


def tableau_couleurs(ax, tableau, titre, texte):
    """Tableau coloré (plus foncé = plus grave)."""
    image = ax.imshow(tableau.values, cmap="Greys", aspect="auto")
    ax.set_xticks(range(tableau.shape[1]), tableau.columns)
    ax.set_yticks(range(tableau.shape[0]), tableau.index)
    ax.set_title(titre)
    ax.spines[:].set_visible(False)
    if texte:
        seuil = np.nanmean([tableau.values.min(), tableau.values.max()])
        for (i, j), v in np.ndenumerate(tableau.values):
            ax.text(j, i, f"{v:.0f} %", ha="center", va="center", color="white" if v > seuil else "black")
    plt.colorbar(image, ax=ax, label="Accidents graves (%)")


def graphique_route_luminosite(df):
    """Part de graves selon le type de route et la luminosité."""
    routes = {1: "Autoroute", 2: "Nationale", 3: "Départementale", 4: "Communale"}
    lumieres = {1: "Jour", 2: "Aube /\ncrépuscule", 3: "Nuit sans\néclairage", 5: "Nuit\néclairée"}
    tableau = df.pivot_table(index="catr", columns="lum", values="grave", aggfunc="mean")
    tableau = tableau.loc[list(routes), list(lumieres)].rename(index=routes, columns=lumieres) * 100
    fig, ax = plt.subplots(figsize=(9, 5))
    tableau_couleurs(ax, tableau, "Gravité selon le type de route et la luminosité", texte=True)
    enregistrer("7_route_et_luminosite.png")


def graphique_jour_heure(df):
    """Part de graves selon le jour de la semaine et l'heure."""
    tableau = df.pivot_table(index="jour_semaine", columns="heure", values="grave", aggfunc="mean") * 100
    tableau.index = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    tableau_couleurs(ax, tableau, "Gravité selon le jour et l'heure", texte=False)
    ax.set_xlabel("Heure de l'accident")
    enregistrer("8_jour_et_heure.png")


def liste_facteurs(df):
    """Les facteurs étudiés : pour chacun, quels accidents sont concernés."""
    return {
        "Sans équipement de sécurité": df["sans_equipement"] == 1,
        "Nuit sans éclairage": df["lum"] == 3,
        "Route départementale": df["catr"] == 3,
        "Hors agglomération": df["agg"] == 1,
        "Obstacle fixe heurté": df["obstacle_fixe"] == 1,
        "Poids lourd impliqué": df["poids_lourd"] == 1,
        "Moto impliquée": df["moto"] == 1,
        "Vélo impliqué": df["velo"] == 1,
        "Trottinette impliquée": df["trottinette"] == 1,
        "Piéton impliqué": df["pieton"] == 1,
        "Pluie": df["pluie_mm"] > 0,
        "Chaussée mouillée": df["surf"] == 2,
    }


def graphique_facteurs(df, cible="grave", nom_cible="graves", fichier="9_facteurs.png"):
    """Effet ET fréquence : un facteur rare peut être très dangereux."""
    facteurs = liste_facteurs(df)
    moyenne = df[cible].mean() * 100
    t = pd.DataFrame({nom: (df.loc[m, cible].mean() * 100, m.mean() * 100) for nom, m in facteurs.items()},
                     index=["part", "frequence"]).T.sort_values("part")
    etiquettes = [f"{nom}  ({f:.1f} % des accidents)" for nom, f in zip(t.index, t["frequence"])]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hlines(etiquettes, moyenne, t["part"], color=PRINCIPAL, linewidth=2)
    ax.plot(t["part"], etiquettes, "o", color=PRINCIPAL, markersize=8)
    for y, v in enumerate(t["part"]):
        ax.annotate(f"{v:.1f} %", (v, y), xytext=(9 if v >= moyenne else -9, 0), textcoords="offset points",
                    va="center", ha="left" if v >= moyenne else "right", fontsize=8)
    ax.axvline(moyenne, color=GRIS, linestyle="--", label=f"moyenne ({moyenne:.1f} %)")
    ax.margins(x=0.12)
    ax.set_xlabel(f"Accidents {nom_cible} quand le facteur est présent (%)")
    ax.set_title(f"Part d'accidents {nom_cible} selon le facteur")
    ax.grid(axis="x")
    ax.legend(loc="lower right", frameon=False)
    enregistrer(fichier)
    print(f"\n   Facteurs ({nom_cible}), moyenne {moyenne:.1f} % :")
    print(t.round(1).to_string())


def graphique_carte(df):
    """Carte de la part d'accidents graves."""
    points = df.dropna(subset=["lat", "long"])
    fig, ax = plt.subplots(figsize=(8, 7))
    # mincnt : on ne colore pas les cases avec trop peu d'accidents pour être fiables
    cases = ax.hexbin(points["long"], points["lat"], C=points["grave"] * 100, reduce_C_function=np.mean,
                      gridsize=35, mincnt=50, cmap="Greys")
    ax.set_aspect(1.45)  # 1 degré de longitude est plus court qu'un degré de latitude
    ax.axis("off")
    ax.set_title("Part d'accidents graves selon le lieu (cases d'au moins 50 accidents)")
    plt.colorbar(cases, ax=ax, label="Accidents graves (%)", shrink=0.8)
    enregistrer("10_carte.png")


ROUTES = {1: "Autoroute", 2: "Nationale", 3: "Départementale", 4: "Communale"}


def graphique_conditions_egales(df):
    """Effet d'un facteur à l'intérieur d'un même type de route."""
    comparaisons = [
        ("Pluie", df["pluie_mm"] == 0, df["pluie_mm"] > 0, "Sans pluie", "Avec pluie"),
        ("Éclairage la nuit", df["lum"] == 5, df["lum"] == 3, "Nuit éclairée", "Nuit sans éclairage"),
        ("Obstacle fixe", df["obstacle_fixe"] == 0, df["obstacle_fixe"] == 1, "Sans obstacle", "Obstacle heurté"),
        ("Équipement de sécurité", df["tous_equipes"] == 1, df["sans_equipement"] == 1, "Tous équipés",
         "Au moins un sans"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.5), sharey=True)
    position = np.arange(len(ROUTES))
    for ax, (titre, temoin, facteur, nom_temoin, nom_facteur) in zip(axes.flat, comparaisons):
        print(f"\n   {titre} : {nom_temoin} / {nom_facteur} (part de graves, nombre d'accidents)")
        for decalage, masque, nom, couleur in [(-0.2, temoin, nom_temoin, PRINCIPAL), (0.2, facteur, nom_facteur, SECOND)]:
            g = df[masque].groupby("catr")["grave"].agg(["mean", "size"]).reindex(list(ROUTES))
            dessin = ax.bar(position + decalage, g["mean"] * 100, 0.38, color=couleur, label=nom)
            ax.bar_label(dessin, fmt="%.0f", padding=2, fontsize=8)
            print(g.rename(index=ROUTES).assign(mean=lambda x: (x["mean"] * 100).round(1)).to_string())
        ax.set_xticks(position, ROUTES.values())
        ax.set_title(titre)
        ax.grid(axis="y")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    axes[0, 0].set_ylim(0, 90)
    for ax in axes[:, 0]:
        ax.set_ylabel("Accidents graves (%)")
    fig.suptitle("Comparaison à type de route égal")
    enregistrer("11_conditions_egales.png")


def graphique_route_vitesse(df):
    """Part de graves selon le type de route et la vitesse autorisée."""
    vitesses = [30, 50, 70, 80, 90, 110, 130]
    d = df[df["catr"].isin(list(ROUTES)) & df["vma"].isin(vitesses)]
    g = d.groupby(["catr", "vma"])["grave"].agg(["mean", "size"])
    # moins de 200 accidents : case laissée vide, le pourcentage serait trop incertain
    tableau = (g["mean"].where(g["size"] >= 200) * 100).unstack().reindex(index=list(ROUTES), columns=vitesses)
    tableau = tableau.rename(index=ROUTES)
    print("\n   Part de graves par route et vitesse :")
    print(tableau.round(1).to_string())
    fig, ax = plt.subplots(figsize=(10, 4.5))
    image = ax.imshow(tableau.values, cmap="Greys", aspect="auto")
    ax.set_xticks(range(len(vitesses)), vitesses)
    ax.set_yticks(range(len(tableau)), tableau.index)
    ax.spines[:].set_visible(False)
    seuil = (np.nanmin(tableau.values) + np.nanmax(tableau.values)) / 2
    for (i, j), v in np.ndenumerate(tableau.values):
        if not np.isnan(v):
            ax.text(j, i, f"{v:.0f} %", ha="center", va="center", color="white" if v > seuil else "black")
    ax.set_xlabel("Vitesse maximale autorisée (km/h)")
    ax.set_title("Gravité selon la route et la vitesse autorisée (cases vides : moins de 200 accidents)")
    plt.colorbar(image, ax=ax, label="Accidents graves (%)")
    enregistrer("12_route_et_vitesse.png")


def eclairage_a_lieu_egal(df):
    """La nuit : éclairée / sans éclairage, à type de route ET agglomération égaux."""
    nuit = df[df["lum"].isin([3, 5]) & df["catr"].isin(list(ROUTES))]
    g = nuit.groupby(["agg", "catr", "lum"])[["grave", "mortel"]]
    print("\n   Nuit (agg 1 = hors agglomération ; lum 3 = sans éclairage, 5 = éclairée) :")
    print((g.mean() * 100).round(1).assign(accidents=g.size()).to_string())


def biais_meteo():
    """Les accidents sans météo, supprimés au nettoyage, ressemblent-ils aux autres ?"""
    d = pd.read_csv(FICHIER_COMPLET, sep=";", usecols=["dep", "grave", "mortel", "pluie_mm", "temperature_c"],
                    dtype={"dep": str})
    supprime = d["pluie_mm"].isna() | d["temperature_c"].isna()
    print("\n   Biais des lignes sans météo :")
    for nom, groupe in [("tous", d), ("gardés", d[~supprime]), ("supprimés", d[supprime])]:
        print(f"      {nom:<10} {len(groupe):>7} accidents | graves {groupe['grave'].mean() * 100:.2f} % | "
              f"mortels {groupe['mortel'].mean() * 100:.2f} %")
    par_dep = d.assign(supprime=supprime).groupby("dep").agg(
        total=("grave", "size"), supprimes=("supprime", "sum"), part_graves=("grave", "mean"))
    print(par_dep.sort_values("supprimes", ascending=False).head(6).to_string())


def graphique_niveaux(df):
    """Trois niveaux : on prend la pire blessure de chaque accident."""
    niveau = df["grave"] + df["mortel"]  # 0 = ni tué ni hospitalisé, 1 = hospitalisé, 2 = tué
    masques = {"TOUS LES ACCIDENTS": df["grave"] >= 0, **liste_facteurs(df)}
    t = pd.DataFrame({nom: niveau[m].value_counts(normalize=True) * 100 for nom, m in masques.items()}).T[[0, 1, 2]]
    assert np.allclose(t.sum(axis=1), 100), "Les trois niveaux doivent faire 100 %"
    t = t.sort_values([2, 1])  # le plus mortel en haut
    print("\n   Trois niveaux de gravité (%) :")
    print(t.round(1).to_string())

    fig, ax = plt.subplots(figsize=(11, 7))
    gauche = np.zeros(len(t))
    niveaux = [(0, "Blessés légers au pire", "#dddddd", "black"),
               (1, "Au moins un hospitalisé, aucun tué", "#999999", "black"),
               (2, "Au moins un tué", "#333333", "white")]
    for code, nom, couleur, encre in niveaux:
        ax.barh(t.index, t[code], left=gauche, color=couleur, edgecolor="white", linewidth=1.5, label=nom)
        for y, (debut, v) in enumerate(zip(gauche, t[code])):
            if v >= 4 and code != 2:  # la part des tués est écrite à droite
                ax.text(debut + v / 2, y, f"{v:.0f} %", ha="center", va="center", color=encre, fontsize=9)
        gauche += t[code].values
    for y, v in enumerate(t[2]):  # la part des tués, lisible même quand la barre est fine
        ax.text(101, y, f"{v:.1f} %", va="center", fontsize=9, fontweight="bold")
    ax.text(101, len(t) - 0.3, "Tués", fontsize=9, fontweight="bold")
    ax.get_yticklabels()[list(t.index).index("TOUS LES ACCIDENTS")].set_fontweight("bold")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Répartition des accidents (chaque barre = 100 % des accidents concernés)")
    ax.set_title("Répartition des accidents selon la blessure la plus grave", pad=40)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=9)
    enregistrer("14_niveaux_de_gravite.png")


def main():
    """Lit les données puis fabrique tous les graphiques, un par un."""
    print("Script écrit par Nolan Desumeur")
    os.makedirs(DOSSIER, exist_ok=True)
    df = pd.read_csv(FICHIER_PROPRE, sep=";", dtype={"Num_Acc": str, "dep": str, "com": str})
    complet = pd.read_csv(FICHIER_COMPLET, sep=";", usecols=["an", "mois"])

    quatre_cas(df, df["tous_equipes"] == 1, df["pluie_mm"] > 0,
               ["Tous équipés\navec pluie", "Tous équipés\nsans pluie",
                "Au moins un sans\navec pluie", "Au moins un sans\nsans pluie"],
               "Accidents graves selon l'équipement de sécurité et la pluie", "1_securite_pluie.png",
               non_a=df["sans_equipement"] == 1)  # les cas inconnus ne sont dans aucune barre

    graphiques_comptage(complet)

    # Faible luminosité = aube, crépuscule ou nuit ; mauvaise route = chaussée pas « normale »
    quatre_cas(df, df["lum"] != 1, df["surf"] != 1,
               ["Faible luminosité\nmauvaise route", "Faible luminosité\nbonne route",
                "Bonne luminosité\nmauvaise route", "Bonne luminosité\nbonne route"],
               "Accidents graves selon la luminosité et l'état de la chaussée", "4_luminosite_route.png")

    scores = utilite(en_categories(df), df["grave"])
    assert scores.between(0, 100).all(), "Score impossible"
    print("\n   Utilité de chaque variable (la plus utile en premier) :")
    print(scores[::-1].round(2).to_string())
    graphique_utilite(scores)
    graphique_utile_inutile(df)
    graphique_route_luminosite(df)
    graphique_jour_heure(df)
    graphique_facteurs(df)
    graphique_carte(df)
    graphique_conditions_egales(df)
    graphique_route_vitesse(df)
    graphique_facteurs(df, "mortel", "mortels", "13_facteurs_mortels.png")
    print(f"\n   Part globale d'accidents mortels : {df['mortel'].mean() * 100:.2f} % ({df['mortel'].sum()})")
    graphique_niveaux(df)
    eclairage_a_lieu_egal(df)
    biais_meteo()
    print(f"\n   Graphiques enregistrés dans le dossier « {DOSSIER} »")


if __name__ == "__main__":
    main()
