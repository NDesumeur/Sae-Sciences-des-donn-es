"""
SAÉ Sciences des données - Auteur : Nolan Desumeur
Application pour essayer les modèles : voir des accidents, choisir les réglages,
lancer l'apprentissage et comparer les résultats.

Apprend sur 2019-2022 et teste sur 2023. 2024 reste de côté.

Lancement : python application.py   (après nettoyer_explorer.py)
"""

import ctypes
import os
import sys
import time
import tkinter as tk
import warnings
from concurrent.futures import ThreadPoolExecutor
from tkinter import messagebox, ttk

import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import modeliser as m
from aide import PARTIES
from graphiques_appli import dessiner

# sans effet : l'onglet « Graphiques » n'a pas encore de taille tant qu'on ne l'a pas ouvert
warnings.filterwarnings("ignore", message="constrained_layout not applied")

NOMS = {
    "dep": "Département", "com": "Commune", "mois": "Mois", "jour_semaine": "Jour de la semaine", "heure": "Heure",
    "lum": "Luminosité", "agg": "Agglomération", "int": "Intersection", "atm": "Météo notée",
    "catr": "Catégorie de route", "vma": "Vitesse autorisée", "surf": "État de la chaussée", "plan": "Courbe",
    "prof": "Pente", "infra": "Aménagement", "nbv": "Nombre de voies", "pluie_mm": "Pluie (mm)",
    "temperature_c": "Température", "col": "Type de collision", "situ": "Emplacement",
    "nb_vehicules": "Nombre de véhicules", "moto": "Moto", "velo": "Vélo", "trottinette": "Trottinette",
    "poids_lourd": "Poids lourd", "obstacle_fixe": "Obstacle fixe",
}

# Textes affichés à la place des codes dans le tableau d'exemples
CODES = {
    "lum": {1: "jour", 2: "aube / crépuscule", 3: "nuit sans éclairage", 4: "nuit, éclairage éteint",
            5: "nuit éclairée"},
    "agg": {1: "hors agglo", 2: "en agglo"},
    "catr": {1: "autoroute", 2: "nationale", 3: "départementale", 4: "communale", 5: "hors réseau public",
             6: "parking", 7: "route métropolitaine", 9: "autre"},
    "col": {1: "frontale", 2: "par l'arrière", 3: "par le côté", 4: "en chaîne", 5: "multiple", 6: "autre",
            7: "sans collision"},
    "moto": {0: "non", 1: "oui"},
    "velo": {0: "non", 1: "oui"},
    "poids_lourd": {0: "non", 1: "oui"},
}

EXEMPLE = ["dep", "com", "catr", "vma", "agg", "col", "moto", "velo", "poids_lourd", "heure", "lum"]
VARIABLES_AVANT = m.CATEGORIES_AVANT + m.NOMBRES_AVANT
MODELES = ["Référence (jamais grave)", "Régression logistique", "Arbre de décision", "Forêt aléatoire"]

GROUPES = {
    "Lieu": ["dep", "com", "agg", "int"],
    "Moment": ["mois", "jour_semaine", "heure", "lum"],
    "Route": ["catr", "vma", "nbv", "surf", "plan", "prof", "infra"],
    "Météo": ["atm", "pluie_mm", "temperature_c"],
    "Accident": ["col", "situ", "nb_vehicules", "obstacle_fixe"],
    "Véhicules": ["moto", "velo", "trottinette", "poids_lourd"],
}

# Réglages de base = ceux de scikit-learn si on ne précise rien. Profondeur 0 = sans limite.
REGLAGES_BASE = {"c": 1.0, "profondeur": 0, "minimum": 1, "foret_arbres": 100, "foret_minimum": 1}
REGLAGES_MEILLEURS = {"c": m.C_LOGISTIQUE, "profondeur": m.PROFONDEUR_ARBRE, "minimum": m.MINIMUM_FEUILLE,
                      "foret_arbres": m.FORET_ARBRES, "foret_minimum": m.FORET_MINIMUM}

# Libellé et bornes de chaque réglage affiché
CHAMPS = {
    "c": ("Régression : C", 0.01, 10, 0.01),
    "profondeur": ("Arbre : profondeur (0 = sans limite)", 0, 100, 1),
    "minimum": ("Arbre : accidents minimum par groupe", 1, 2000, 5),
    "foret_arbres": ("Forêt : nombre d'arbres", 10, 1000, 50),
    "foret_minimum": ("Forêt : accidents minimum par groupe", 1, 2000, 5),
}


# ---- A. CALCUL (sans interface) ----

def charger(suivre=lambda part: None):
    """Lit les données par morceaux pour pouvoir afficher l'avancement réel."""
    taille = os.path.getsize(m.FICHIER)
    morceaux = []
    with open(m.FICHIER, "rb") as fichier:
        for morceau in pd.read_csv(fichier, sep=";", dtype={"dep": str, "com": str}, chunksize=20000):
            morceaux.append(morceau)
            suivre(fichier.tell() / taille)
    return pd.concat(morceaux, ignore_index=True)


def decrire(variables):
    """Nom court des informations cochées, pour distinguer les lancements dans le tableau."""
    for nom, base in [("les 9", m.ESSENTIEL), ("les 26", m.TOUTES), ("avant", VARIABLES_AVANT)]:
        retirees = [NOMS[v] for v in base if v not in variables]
        if set(variables) <= set(base) and len(retirees) <= 3:
            return nom if not retirees else f"{nom} sans {', '.join(retirees)}"
    if len(variables) <= 3:
        return "seulement " + ", ".join(NOMS[v] for v in variables)
    return f"{len(variables)} au choix"


def entrainer(apprentissage, validation, exemples, variables, choisis, seuil, reglages, suivre=lambda i, nom: None):
    """Entraîne les modèles choisis. Rend les lignes du tableau, les probabilités des exemples et les
    valeurs à dessiner."""
    categories = [v for v in variables if v in m.CATEGORIES]
    nombres = [v for v in variables if v not in m.CATEGORIES]
    profondeur = reglages["profondeur"] or None
    modeles = m.creer_modeles(categories, nombres, **{**reglages, "profondeur": profondeur})
    textes = {"Régression logistique": f"C = {reglages['c']:g}",
              "Arbre de décision": f"{profondeur or 'sans limite'} / {reglages['minimum']}",
              "Forêt aléatoire": f"{reglages['foret_arbres']} arbres / {reglages['foret_minimum']}"}
    reel = validation["grave"] == 1
    lignes, probas, dessins = [], {}, {}
    for i, nom in enumerate(choisis):
        suivre(i, nom)
        debut = time.time()
        modele = modeles[nom].fit(apprentissage[variables], apprentissage["grave"])
        proba = modele.predict_proba(validation[variables])[:, 1]
        predit = proba >= seuil
        mesures = m.mesurer(validation["grave"], proba, seuil)
        lignes.append([
            nom, decrire(variables), textes.get(nom, "-"), f"{seuil:.0%}",
            f"{mesures['bonnes réponses']:.1%}", f"{mesures['graves repérés']:.1%}",
            f"{mesures['alertes justes']:.1%}" if predit.any() else "aucune alerte",
            f"{mesures['AUC']:.3f}", int((reel & ~predit).sum()), int((~reel & predit).sum()),
            f"{time.time() - debut:.1f} s",
        ])
        probas[nom] = modele.predict_proba(exemples[variables])[:, 1]
        dessins[nom] = {
            "mesures": [mesures["bonnes réponses"], mesures["graves repérés"],
                        mesures["alertes justes"] if predit.any() else None, mesures["AUC"]],
            # les quatre cas, ramenés à 100 accidents
            "cas": [100 * (a & b).mean() for a, b in [(reel, predit), (reel, ~predit), (~reel, predit),
                                                       (~reel, ~predit)]],
        }
    return lignes, probas, dessins


# ---- B. INTERFACE ----
# Apparence standard du système : pas de couleurs ajoutées.

def tableau(parent, colonnes, largeurs, hauteur, echelle):
    cadre = ttk.Frame(parent)
    t = ttk.Treeview(cadre, columns=colonnes, show="headings", height=hauteur)
    for colonne, largeur in zip(colonnes, largeurs):
        t.heading(colonne, text=colonne)
        t.column(colonne, width=int(largeur * echelle), minwidth=int(largeur * echelle), anchor="center")
    barre = ttk.Scrollbar(cadre, orient="horizontal", command=t.xview)
    t.configure(xscrollcommand=barre.set)
    barre.pack(side="bottom", fill="x")
    t.pack(fill="both", expand=True)
    cadre.pack(fill="both", expand=True)
    return t


def page_comprendre(parent, echelle):
    """Onglet d'explications : le texte vient de aide.py."""
    texte = tk.Text(parent, wrap="word", font=("Segoe UI", 10), borderwidth=0,
                    padx=int(24 * echelle), pady=int(12 * echelle), spacing1=2, spacing3=int(5 * echelle))
    barre = ttk.Scrollbar(parent, command=texte.yview)
    texte.configure(yscrollcommand=barre.set)
    barre.pack(side="right", fill="y")
    texte.pack(fill="both", expand=True)
    texte.tag_configure("titre", font=("Segoe UI", 13, "bold"), spacing1=int(14 * echelle))
    texte.tag_configure("mot", font=("Segoe UI", 10, "bold"))
    for titre, lignes in PARTIES:
        texte.insert("end", titre + "\n", "titre")
        for mot, explication in lignes:
            if mot:
                texte.insert("end", mot + " : ", "mot")
            texte.insert("end", explication + "\n")
    texte.configure(state="disabled")
    return texte


class Application:
    def __init__(self, fenetre, df):
        self.fenetre = fenetre
        self.apprentissage = df[df["an"].isin(m.ANNEES_APPRENTISSAGE)]
        self.validation = df[df["an"] == m.ANNEE_VALIDATION]
        self.calcul = ThreadPoolExecutor(max_workers=1)
        self.probas = {}
        fenetre.title("Gravité des accidents - essai des modèles")
        echelle = fenetre.winfo_fpixels("1i") / 96
        ttk.Style(fenetre).configure("Treeview", rowheight=int(22 * echelle))
        fenetre.geometry(f"{int(1250 * echelle)}x{int(700 * echelle)}")

        # Barre d'avancement, en bas de la fenêtre
        pied = ttk.Frame(fenetre, padding=(8, 4))
        pied.pack(side="bottom", fill="x")
        self.avancement = ttk.Progressbar(pied, length=int(260 * echelle), mode="determinate")
        self.avancement.pack(side="left")
        self.etat = ttk.Label(pied, text=f"Prêt. Apprentissage : {len(self.apprentissage)} accidents (2019-2022). "
                                         f"Test : {len(self.validation)} accidents (2023).")
        self.etat.pack(side="left", padx=8)

        self.onglets = ttk.Notebook(fenetre)
        self.onglets.pack(fill="both", expand=True, padx=4, pady=(4, 0))
        essai, graphiques, comprendre = (ttk.Frame(self.onglets) for _ in range(3))
        self.onglets.add(essai, text="  Essayer  ")
        self.onglets.add(graphiques, text="  Graphiques  ")
        self.onglets.add(comprendre, text="  Comprendre  ")
        self.texte_aide = page_comprendre(comprendre, echelle)
        self.figure = Figure(dpi=100 * echelle, layout="constrained")
        self.figure.text(0.5, 0.5, "Lancez les modèles dans l'onglet « Essayer » pour voir les graphiques.",
                         ha="center")
        self.dessin = FigureCanvasTkAgg(self.figure, master=graphiques)
        self.dessin.get_tk_widget().pack(fill="both", expand=True)

        gauche = ttk.Frame(essai, padding=(8, 8, 0, 0))
        gauche.pack(side="left", fill="y")

        zone = ttk.LabelFrame(gauche, text="Modèles et réglages", padding=8)
        zone.pack(fill="x")
        self.modeles = {}
        for i, nom in enumerate(MODELES):
            self.modeles[nom] = tk.BooleanVar(value=True)
            ttk.Checkbutton(zone, text=nom, variable=self.modeles[nom]).grid(row=i, column=0, columnspan=2, sticky="w")
        self.seuil = tk.IntVar(value=50)
        self.reglages = {cle: (tk.DoubleVar if isinstance(valeur, float) else tk.IntVar)()
                         for cle, valeur in REGLAGES_MEILLEURS.items()}
        champs = [("Annoncer « grave » à partir de (%)", self.seuil, 5, 95, 5)]
        champs += [(texte, self.reglages[cle], bas, haut, pas) for cle, (texte, bas, haut, pas) in CHAMPS.items()]
        for i, (texte, valeur, bas, haut, pas) in enumerate(champs, start=len(MODELES)):
            ttk.Label(zone, text=texte).grid(row=i, column=0, sticky="w", padx=(0, 8), pady=1)
            ttk.Spinbox(zone, textvariable=valeur, from_=bas, to=haut, increment=pas, width=7).grid(row=i, column=1)
        # les « from_ » des Spinbox remplacent la valeur de départ : on la remet
        self.regler(REGLAGES_MEILLEURS)
        self.seuil.set(50)
        boutons = ttk.Frame(zone)
        boutons.grid(row=len(MODELES) + len(champs), column=0, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Button(boutons, text="Meilleurs réglages", command=lambda: self.regler(REGLAGES_MEILLEURS)).pack(side="left")
        ttk.Button(boutons, text="Réglages de base", command=lambda: self.regler(REGLAGES_BASE)).pack(side="left", padx=4)

        zone = ttk.LabelFrame(gauche, text="Informations données aux modèles", padding=8)
        zone.pack(fill="x", pady=8)
        boutons = ttk.Frame(zone)
        boutons.pack(anchor="w")
        for texte, choix in [("Les 9", m.ESSENTIEL), ("Les 26", m.TOUTES), ("Avant", VARIABLES_AVANT), ("Aucune", [])]:
            ttk.Button(boutons, text=texte, width=9, command=lambda c=choix: self.cocher(c)).pack(side="left", padx=(0, 2))
        cases = ttk.Frame(zone)
        cases.pack(anchor="w")
        colonnes = [ttk.Frame(cases), ttk.Frame(cases)]
        for colonne in colonnes:
            colonne.pack(side="left", anchor="n", padx=(0, 14))
        self.variables = {}
        for i, (groupe, liste) in enumerate(GROUPES.items()):
            colonne = colonnes[i % 2]
            ttk.Label(colonne, text=groupe + " :").pack(anchor="w", pady=(6, 0))
            for variable in liste:
                self.variables[variable] = tk.BooleanVar(value=variable in m.ESSENTIEL)
                ttk.Checkbutton(colonne, text=NOMS[variable], variable=self.variables[variable]).pack(anchor="w")
        self.bouton = ttk.Button(gauche, text="Lancer les modèles", command=self.lancer)
        self.bouton.pack(fill="x", ipady=4)

        droite = ttk.Frame(essai, padding=8)
        droite.pack(side="left", fill="both", expand=True)

        zone = ttk.LabelFrame(droite, text="Exemples d'accidents de 2023 (jamais vus à l'apprentissage)", padding=8)
        zone.pack(fill="x")
        ttk.Button(zone, text="Voir d'autres accidents", command=self.nouveaux_exemples).pack(anchor="w", pady=(0, 6))
        # la réalité et les probabilités d'abord, pour qu'elles restent visibles sans faire défiler
        titres = ["Réalité", "Régression", "Arbre", "Forêt"] + [NOMS[c] for c in EXEMPLE]
        self.table_exemples = tableau(zone, titres,
                                      [75, 80, 55, 55, 90, 65, 130, 105, 90, 100, 45, 45, 75, 50, 130], 8, echelle)

        zone = ttk.LabelFrame(droite, text="Résultats (chaque lancement ajoute des lignes)", padding=8)
        zone.pack(fill="both", expand=True, pady=(8, 0))
        ttk.Button(zone, text="Vider le tableau", command=lambda: self.table_resultats.delete(
            *self.table_resultats.get_children())).pack(anchor="w", pady=(0, 6))
        ttk.Label(zone, text="Repérés : part des accidents graves trouvés.   Alertes justes : part des annonces "
                             "« grave » exactes.   AUC : 0,5 = hasard, 1 = parfait.").pack(side="bottom", anchor="w")
        self.table_resultats = tableau(
            zone, ["Modèle", "Informations", "Réglages", "Seuil", "Bonnes rép.", "Repérés", "Alertes justes", "AUC",
                   "Manqués", "Fausses al.", "Durée"],
            [160, 90, 120, 45, 80, 65, 90, 50, 65, 70, 55], 8, echelle)

        self.nouveaux_exemples()

    def nouveaux_exemples(self):
        self.exemples = self.validation.sample(8)
        self.probas = {}  # elles concernaient les anciens exemples
        self.afficher_exemples()

    def afficher_exemples(self):
        self.table_exemples.delete(*self.table_exemples.get_children())
        for i, (_, ligne) in enumerate(self.exemples.iterrows()):
            valeurs = ["GRAVE" if ligne["grave"] else "pas grave"]
            valeurs += [f"{self.probas[n][i]:.0%}" if n in self.probas else "à lancer" for n in MODELES[1:]]
            valeurs += [CODES[c].get(ligne[c], ligne[c]) if c in CODES else ligne[c] for c in EXEMPLE]
            self.table_exemples.insert("", "end", values=valeurs)

    def cocher(self, choix):
        for variable, case in self.variables.items():
            case.set(variable in choix)

    def regler(self, reglages):
        for cle, valeur in reglages.items():
            self.reglages[cle].set(valeur)

    def lancer(self):
        variables = [v for v, case in self.variables.items() if case.get()]
        choisis = [n for n, case in self.modeles.items() if case.get()]
        # même ordre que modeliser.py : la forêt tire ses colonnes au sort, l'ordre change un peu ses résultats
        variables = next((liste for liste in m.COMPARAISONS.values() if set(liste) == set(variables)), variables)
        try:
            seuil = self.seuil.get()
            reglages = {cle: variable.get() for cle, variable in self.reglages.items()}
        except tk.TclError:
            return messagebox.showwarning("Réglage", "Les réglages doivent être des nombres.")
        if not variables or not choisis:
            return messagebox.showwarning("Réglage", "Cochez au moins une information et un modèle.")
        hors_bornes = [texte for cle, (texte, bas, haut, _) in CHAMPS.items() if not bas <= reglages[cle] <= haut]
        if not 0 < seuil < 100:
            hors_bornes.append("Seuil (entre 1 et 99)")
        if hors_bornes:
            return messagebox.showwarning("Réglage", "Valeur hors limites : " + ", ".join(hors_bornes))
        self.bouton.state(["disabled"])
        self.avancement.configure(maximum=len(choisis), value=0)
        self.etape = (0, choisis[0])
        exemples = self.exemples
        # le calcul note où il en est ; seule la fenêtre touche à l'affichage
        tache = self.calcul.submit(entrainer, self.apprentissage, self.validation, exemples, variables, choisis,
                                   seuil / 100, reglages, lambda i, nom: setattr(self, "etape", (i, nom)))
        genre = ("meilleurs réglages" if reglages == REGLAGES_MEILLEURS else
                 "réglages de base" if reglages == REGLAGES_BASE else "réglages personnalisés")
        sous_titre = f"informations : {decrire(variables)}, seuil {seuil} %, {genre}"
        self.attendre(tache, exemples, len(choisis), time.time(), sous_titre)

    def attendre(self, tache, exemples, total, debut, sous_titre):
        if not tache.done():
            fait, nom = self.etape
            self.avancement["value"] = fait
            self.etat.config(text=f"Apprentissage : {nom} (modèle {fait + 1} sur {total}), {time.time() - debut:.0f} s")
            return self.fenetre.after(100, self.attendre, tache, exemples, total, debut, sous_titre)
        self.bouton.state(["!disabled"])
        if tache.exception():
            self.etat.config(text="Échec.")
            return messagebox.showerror("Erreur", str(tache.exception()))
        lignes, probas, dessins = tache.result()
        dessiner(self.figure, dessins, sous_titre)
        self.dessin.draw_idle()
        for ligne in lignes:
            self.table_resultats.see(self.table_resultats.insert("", "end", values=ligne))
        if exemples is self.exemples:
            self.probas = probas
            self.afficher_exemples()
        self.avancement["value"] = total
        self.etat.config(text=f"Terminé en {time.time() - debut:.0f} s. Voir aussi l'onglet « Graphiques ».")


# ---- PROGRAMME PRINCIPAL ----

def charger_avec_barre(fenetre):
    fenetre.title("Gravité des accidents")
    cadre = ttk.Frame(fenetre, padding=24)
    cadre.pack()
    texte = ttk.Label(cadre, text="Lecture des données : 0 %")
    texte.pack(anchor="w")
    barre = ttk.Progressbar(cadre, length=360, maximum=1)
    barre.pack(pady=6)

    def suivre(part):
        barre["value"] = part
        texte.config(text=f"Lecture des données : {part:.0%}")
        fenetre.update()

    fenetre.update()
    df = charger(suivre)
    cadre.destroy()
    return df


def main():
    print("Script écrit par Nolan Desumeur")
    if sys.platform == "win32":
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # texte net sur les écrans agrandis
    fenetre = tk.Tk()
    Application(fenetre, charger_avec_barre(fenetre))
    if sys.platform == "win32":
        fenetre.state("zoomed")
    fenetre.mainloop()


if __name__ == "__main__":
    main()
