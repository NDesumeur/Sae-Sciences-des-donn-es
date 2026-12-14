"""
SAÉ Sciences des données - Auteur : Nolan Desumeur
Dessins des onglets « Graphiques » de l'application. Aucun calcul de modèle ici : on reçoit des
nombres déjà prêts (préparés par calculs.py) et on les dessine.

- dessiner()       : onglet « Graphiques (grave) », la classification
- dessiner_score() : onglet « Graphiques (score) », la régression
"""

from matplotlib import rcParams

rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"]})

MESURES = ["Bonnes réponses", "Graves repérés", "Alertes justes", "AUC"]
COULEURS = ["#b5b5b5", "#4a6274", "#b7834f", "#6f8a6a"]  # référence, linéaire / logistique, arbre, forêt
ORDRE = ["Référence (jamais grave)", "Régression logistique", "Arbre de décision", "Forêt aléatoire"]
ORDRE_SCORE = ["Référence (score moyen)", "Régression linéaire", "Arbre de régression", "Forêt de régression"]
# Les quatre cas possibles, avec leur couleur
CAS = [("graves repérés", "#4a6274"), ("graves manqués", "#b7834f"), ("fausses alertes", "#e3cdb4"),
       ("non graves bien classés", "#dcdcdc")]


def barres_groupees(ax, groupes, series, textes):
    """series : [(nom, couleur, valeurs)] ; une barre par série dans chaque groupe."""
    largeur = 0.8 / len(series)
    for i, (nom, couleur, valeurs) in enumerate(series):
        positions = [x + (i - (len(series) - 1) / 2) * largeur for x in range(len(groupes))]
        dessin = ax.bar(positions, valeurs, largeur, color=couleur, label=nom)
        ax.bar_label(dessin, labels=textes[i], padding=2, fontsize=8)
    ax.set_xticks(range(len(groupes)), groupes)
    ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)


def dessiner(figure, resultats, sous_titre):
    """resultats : {nom du modèle: {"mesures": [4 parts entre 0 et 1], "cas": [4 nombres sur 100]}}"""
    figure.clear()
    noms = [n for n in ORDRE if n in resultats]
    haut, bas = figure.subplots(2, 1, height_ratios=[3, 2])

    series = [(n, COULEURS[ORDRE.index(n)], [v or 0 for v in resultats[n]["mesures"]]) for n in noms]
    textes = [["aucune\nalerte" if v is None else f"{v:.2f}" if j == 3 else f"{v:.0%}"
               for j, v in enumerate(resultats[n]["mesures"])] for n in noms]
    barres_groupees(haut, MESURES, series, textes)
    haut.set_ylim(0, 1.15)
    haut.set_title(f"Comparaison des modèles : plus la barre est haute, mieux c'est ({sous_titre})", loc="left")
    haut.legend(frameon=False, ncols=len(noms), loc="upper left", fontsize=9)

    debut = [0] * len(noms)
    for j, (libelle, couleur) in enumerate(CAS):
        valeurs = [resultats[n]["cas"][j] for n in noms]
        barres = bas.barh(noms, valeurs, left=debut, color=couleur, label=libelle)
        bas.bar_label(barres, labels=[f"{v:.0f}" if v >= 3 else "" for v in valeurs], label_type="center",
                      color="white" if j < 2 else "black", fontsize=10)
        debut = [d + v for d, v in zip(debut, valeurs)]
    bas.invert_yaxis()
    bas.set_xlim(0, 100)
    bas.set_xticks([])
    bas.set_title("Ce que deviennent 100 accidents de 2023 (nombres arrondis)", loc="left", pad=26)
    bas.legend(frameon=False, ncols=len(CAS), loc="lower left", bbox_to_anchor=(0, 1), fontsize=9)
    bas.spines[["top", "right", "bottom", "left"]].set_visible(False)
    bas.tick_params(left=False)


# Les 3 niveaux de gravité (nom, couleur de la barre, couleur du texte) : du plus clair au plus grave
NIVEAUX = [("léger ou indemne", "#d9dee3", "black"), ("hospitalisé", "#e0a458", "black"), ("tué", "#8c2d2d", "white")]
# Les 5 groupes, du score le plus bas au plus haut
ETIQUETTES = ["1\nplus bas", "2", "3", "4", "5\nplus haut"]


def nombre(valeur, decimales=0):
    return f"{valeur:.{decimales}f}".replace(".", ",")


def barres_de_score(ax, groupes):
    """Les 5 barres d'un modèle. groupes : pour chaque groupe, les % réellement à 0, 1 et 2."""
    bas = [0] * 5
    for niveau, (libelle, couleur, encre) in enumerate(NIVEAUX):
        valeurs = [groupe[niveau] for groupe in groupes]
        barres = ax.bar(ETIQUETTES, valeurs, bottom=bas, color=couleur, width=0.78, label=libelle)
        if niveau < 2:  # la part des tués est écrite au-dessus, lisible même quand la tranche est fine
            ax.bar_label(barres, labels=[f"{v:.0f} %" if v >= 6 else "" for v in valeurs], label_type="center",
                         color=encre, fontsize=9)
        bas = [b + v for b, v in zip(bas, valeurs)]
    for x, groupe in enumerate(groupes):
        ax.text(x, 101.5, f"{nombre(groupe[2], 0 if groupe[2] >= 2 else 1)} %", ha="center", va="bottom",
                color="#8c2d2d", fontsize=9, fontweight="bold")
    ax.set_ylim(0, 109)
    ax.set_yticks([])
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(bottom=False, labelsize=9)


def dessiner_score(figure, resultats, sous_titre):
    """resultats : {nom du modèle: {"rmse", "mortels" (sur 100), "groupes": 5 listes de 3 pourcentages}}

    En haut, un graphique par modèle. En bas, les modèles comparés sur deux questions.
    """
    figure.clear()
    noms = [n for n in ORDRE_SCORE if n in resultats]
    modeles = [n for n in noms if n != ORDRE_SCORE[0]]  # la référence ne classe rien : pas de barres
    if not modeles:
        figure.text(0.5, 0.5, "La référence ne classe rien : cochez un autre modèle.", ha="center", fontsize=12)
        return
    haut, bas = figure.subfigures(2, 1, height_ratios=[1.8, 1])

    for i, (ax, nom) in enumerate(zip(haut.subplots(1, len(modeles), squeeze=False)[0], modeles)):
        barres_de_score(ax, resultats[nom]["groupes"])
        ax.set_title(nom, fontsize=11, fontweight="bold", color=COULEURS[ORDRE_SCORE.index(nom)])
        if i == 0:
            legende = ax.get_legend_handles_labels()
    # le titre est celui de la légende : ils ne peuvent pas se chevaucher
    haut.legend(*legende, loc="outside upper center", ncols=3, frameon=False, fontsize=9,
                title="Ce qui s'est vraiment passé, selon la note donnée par chaque modèle",
                title_fontproperties={"weight": "bold", "size": 13})
    haut.supxlabel("Les accidents de 2023 sont rangés par note puis coupés en 5 groupes égaux (1 = notes les plus "
                   "basses, 5 = les plus hautes).\nEn rouge au-dessus de chaque barre : la part de tués. Un bon modèle "
                   f"a des barres qui foncent de 1 à 5. ({sous_titre})", fontsize=9, color="#555555")

    for ax, (cle, titre, decimales) in zip(bas.subplots(1, 2), [
            ("mortels", "Accidents mortels retrouvés, sur 100  (plus = mieux)", 0),
            ("rmse", "Erreur sur la note  (moins = mieux)", 3)]):
        valeurs = [resultats[n][cle] for n in noms]
        barres = ax.barh(noms, valeurs, color=[COULEURS[ORDRE_SCORE.index(n)] for n in noms], height=0.65)
        ax.bar_label(barres, labels=[nombre(v, decimales) for v in valeurs], padding=4, fontsize=9)
        ax.set_title(titre, loc="left", fontsize=10)
        ax.set_xlim(0, max(valeurs) * 1.15)
        ax.set_xticks([])
        ax.invert_yaxis()
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.tick_params(left=False, labelsize=9)
