# =====================================================================
#  PROJET FINAL FD – Interface web avec Streamlit
#  Algorithmes : k-NN | Naive Bayes | Arbres (C4.5 / CART) |
#                Régression linéaire (simple et multiple) | Réseau de neurones (MLP)
#  Prétraitement manuel colonne par colonne.
#  Lancer avec :   python -m streamlit run app.py
# =====================================================================

# ---------------------------------------------------------------------
# PARTIE 1 : IMPORTATION DES BIBLIOTHÈQUES
# ---------------------------------------------------------------------
import io
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
from scipy.io import arff

from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler, OneHotEncoder, label_binarize
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc,
                             mean_absolute_error, mean_squared_error, r2_score)

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Projet FD - Fouille de données", page_icon="📊", layout="wide")

PAGES = ["0. Accueil", "1. Données", "2. Prétraitement", "3. Partition",
         "4. k-NN", "5. Naive Bayes", "6. Arbres C4.5 / CART",
         "7. Régression linéaire", "8. Réseau de neurones", "9. Comparaison"]


# ---------------------------------------------------------------------
# PARTIE 2 : ÉTAT DE L'APPLICATION (mémoire entre les clics)
# ---------------------------------------------------------------------
def initialiser_etat():
    valeurs = {"df": None, "df_orig": None, "history": [], "msg": None, "split": None,
               "split_id": 0, "res": {}, "nom_fichier": None, "fichier_id": None}
    for cle, val in valeurs.items():
        if cle not in st.session_state:
            st.session_state[cle] = val


def definir_dataset(df, nom):
    """Enregistre un nouveau dataset et remet tout à zéro."""
    st.session_state.df = df
    st.session_state.df_orig = df.copy()
    st.session_state.history = []
    st.session_state.split = None
    st.session_state.res = {}
    st.session_state.split_id += 1
    st.session_state.nom_fichier = nom


def afficher(df):
    """Affiche un tableau sans erreur (convertit les colonnes texte en str)."""
    d = df.copy()
    for c in d.columns:
        if d[c].dtype == object:
            d[c] = d[c].map(lambda v: None if pd.isna(v) else str(v))
    st.dataframe(d)


def figure_vers_page(fig):
    st.pyplot(fig)
    plt.close(fig)


# ---------------------------------------------------------------------
# PARTIE 3 : CHARGEMENT DES FICHIERS (CSV, ARFF, EXCEL)
# ---------------------------------------------------------------------
def est_texte(serie):
    """Vrai si la colonne contient du texte (compatible avec toutes les versions de pandas)."""
    return (not pd.api.types.is_numeric_dtype(serie) and not pd.api.types.is_bool_dtype(serie)
            and not pd.api.types.is_datetime64_any_dtype(serie))


def nettoyer_apres_chargement(df, nominales=()):
    """Nettoie les noms de colonnes, remplace '?' par NaN, convertit en nombres si possible."""
    df = df.copy()
    noms, vus = [], {}
    for c in df.columns:
        c = str(c).strip().strip("'\"")
        vus[c] = vus.get(c, 0) + 1
        noms.append(c if vus[c] == 1 else f"{c}_{vus[c]}")
    df.columns = noms
    for col in df.columns:
        if est_texte(df[col]):
            df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else v)
            df[col] = df[col].replace(["?", "", "NA", "N/A", "nan", "NaN", "null", "NULL", "None"], np.nan)
            if col not in nominales:
                essai = df[col].map(lambda v: v.replace(",", ".") if isinstance(v, str) else v)   # 70,5 -> 70.5
                converti = pd.to_numeric(essai, errors="coerce")
                if df[col].notna().sum() > 0 and converti.notna().sum() == df[col].notna().sum():
                    df[col] = converti
    return df


def lire_arff_manuel(texte):
    """Lecture simple d'un fichier ARFF (utilisée si scipy échoue)."""
    noms, nominales, lignes, dans_data = [], set(), [], False
    for ligne in texte.splitlines():
        l = ligne.strip()
        if not l or l.startswith("%"):
            continue
        if l.lower().startswith("@attribute"):
            reste = l[len("@attribute"):].strip()
            if reste[0] in "'\"":
                fin = reste.find(reste[0], 1)
                nom, suite = reste[1:fin], reste[fin + 1:]
            else:
                nom, suite = reste.split()[0], reste[len(reste.split()[0]):]
            noms.append(nom)
            if "{" in suite:
                nominales.add(nom)
        elif l.lower().startswith("@data"):
            dans_data = True
        elif dans_data and not l.startswith("@"):
            lignes.append(l)
    df = pd.read_csv(io.StringIO("\n".join(lignes)), header=None, names=noms,
                     na_values=["?"], quotechar="'", skipinitialspace=True)
    return df, nominales


def lire_fichier(fichier):
    """Lit un fichier téléversé (.csv, .arff, .xlsx) et renvoie un DataFrame propre."""
    nom = fichier.name.lower()
    brut = fichier.getvalue()
    nominales = set()
    if nom.endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(brut))
    else:
        try:
            texte = brut.decode("utf-8-sig")
        except UnicodeDecodeError:
            texte = brut.decode("latin-1")
        if nom.endswith(".arff"):
            try:
                data, meta = arff.loadarff(io.StringIO(texte))
                df = pd.DataFrame(data)
                for col in df.columns:
                    if df[col].dtype == object:          # attribut nominal (lu en bytes)
                        df[col] = df[col].map(lambda v: v.decode("utf-8") if isinstance(v, bytes) else v)
                        nominales.add(str(col).strip().strip("'\""))
            except Exception:
                df, nominales = lire_arff_manuel(texte)
        else:
            df = pd.read_csv(io.StringIO(texte), sep=None, engine="python")
    return nettoyer_apres_chargement(df, nominales)


def charger_exemple(nom):
    """Datasets d'exemple intégrés à scikit-learn."""
    if nom == "Iris":
        d = datasets.load_iris(as_frame=True)
        df = d.frame.drop(columns="target")
        df["class"] = d.target_names[d.target.values]
    elif nom == "Wine":
        d = datasets.load_wine(as_frame=True)
        df = d.frame.drop(columns="target")
        df["class"] = d.target_names[d.target.values]
    elif nom == "Breast Cancer (TP5)":
        d = datasets.load_breast_cancer(as_frame=True)
        df = d.frame.drop(columns="target")
        df["class"] = d.target_names[d.target.values]
    else:  # Diabetes (TP4, régression)
        df = datasets.load_diabetes(as_frame=True).frame
    return df


# ---------------------------------------------------------------------
# PARTIE 4 : PRÉPARATION AUTOMATIQUE POUR LES MODÈLES + PARTITION
# ---------------------------------------------------------------------
def preparer_donnees(df, cible, tache, taille_test, graine, stratifier, classe_positive):
    """Sépare X / y, partitionne en apprentissage / test et rend les données utilisables
    par les modèles (valeurs manquantes restantes imputées, texte encodé en one-hot)."""
    infos = []
    df = df.copy()
    garde = df[cible].notna()
    if (~garde).sum() > 0:
        infos.append(f"{int((~garde).sum())} ligne(s) sans valeur pour la cible ont été supprimées.")
    df = df[garde]
    y_brut = df[cible]
    X = df.drop(columns=[cible]).replace([np.inf, -np.inf], np.nan)

    for col in list(X.columns):
        s = X[col]
        if s.isna().all():
            X = X.drop(columns=col)
            infos.append(f"Colonne « {col} » ignorée (entièrement vide).")
        elif s.dtype == bool:
            X[col] = s.astype(int)
        elif not pd.api.types.is_numeric_dtype(s) and s.nunique() > 30:
            X = X.drop(columns=col)
            infos.append(f"Colonne « {col} » ignorée (texte avec {s.nunique()} valeurs différentes : identifiant ?).")
    if X.shape[1] == 0:
        raise ValueError("Aucune variable explicative utilisable.")

    noms_classes, pos = None, None
    if tache == "Classification":
        y_txt = y_brut.copy()
        if pd.api.types.is_numeric_dtype(y_txt) and (y_txt.dropna() % 1 == 0).all():
            y_txt = y_txt.astype(int)
        le = LabelEncoder()
        y = le.fit_transform(y_txt.astype(str))
        noms_classes = [str(c) for c in le.classes_]
        if len(noms_classes) < 2:
            raise ValueError("La cible doit contenir au moins 2 classes.")
        if len(noms_classes) > 50:
            raise ValueError("Plus de 50 classes : la cible semble numérique continue, choisissez « Régression ».")
        if len(noms_classes) == 2:
            pos = noms_classes.index(classe_positive) if classe_positive in noms_classes else 1
    else:
        y = pd.to_numeric(y_brut, errors="coerce")
        ok = y.notna().values
        if (~ok).sum() > 0:
            infos.append(f"{int((~ok).sum())} ligne(s) dont la cible n'est pas numérique ont été supprimées.")
        X, y = X[ok], y[ok].values.astype(float)
        if len(y) < 10:
            raise ValueError("Cible numérique introuvable : choisissez une autre colonne ou « Classification ».")

    if len(y) < 10:
        raise ValueError("Pas assez de lignes pour faire une partition.")

    strat = y if (tache == "Classification" and stratifier) else None
    try:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=taille_test, random_state=graine, stratify=strat)
    except ValueError:
        if strat is not None:
            infos.append("Stratification impossible (une classe a trop peu d'exemples) : partition aléatoire simple.")
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=taille_test, random_state=graine)
    Xtr, Xte = Xtr.copy(), Xte.copy()

    cols_num = [c for c in Xtr.columns if pd.api.types.is_numeric_dtype(Xtr[c])]
    cols_cat = [c for c in Xtr.columns if c not in cols_num]
    for c in cols_cat:
        Xtr[c] = Xtr[c].map(lambda v: str(v) if pd.notna(v) else np.nan)
        Xte[c] = Xte[c].map(lambda v: str(v) if pd.notna(v) else np.nan)

    n_manq = int(Xtr.isna().sum().sum() + Xte.isna().sum().sum())
    if n_manq > 0:
        infos.append(f"{n_manq} valeur(s) manquante(s) restante(s) : imputées automatiquement "
                     "(médiane pour les nombres, mode pour le texte). Utilisez la page Prétraitement pour les traiter vous-même.")
    if cols_cat:
        infos.append(f"{len(cols_cat)} colonne(s) texte encodée(s) automatiquement en one-hot : " + ", ".join(cols_cat[:8]) +
                     ("..." if len(cols_cat) > 8 else ""))

    morceaux = []
    if cols_num:
        morceaux.append(("num", SimpleImputer(strategy="median"), cols_num))
    if cols_cat:
        try:
            enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            enc = OneHotEncoder(handle_unknown="ignore", sparse=False)
        morceaux.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", enc)]), cols_cat))
    ct = ColumnTransformer(morceaux)
    Xtr_t = ct.fit_transform(Xtr)
    Xte_t = ct.transform(Xte)
    noms = [n.split("__", 1)[1] for n in ct.get_feature_names_out()]

    return {"X_train": pd.DataFrame(Xtr_t, columns=noms), "X_test": pd.DataFrame(Xte_t, columns=noms),
            "y_train": np.asarray(ytr), "y_test": np.asarray(yte), "tache": tache, "cible": cible,
            "class_names": noms_classes, "pos_label": pos, "features": noms,
            "infos": infos, "graine": graine, "id": st.session_state.split_id}


def exiger_partition(tache):
    sp = st.session_state.split
    if sp is None:
        st.warning("Faites d'abord la partition des données (page « 3. Partition »).")
        st.stop()
    if sp["tache"] != tache:
        st.warning(f"La partition actuelle est de type « {sp['tache']} ». Refaites la partition en choisissant « {tache} » (page 3).")
        st.stop()
    return sp


# ---------------------------------------------------------------------
# PARTIE 5 : FONCTIONS D'ÉVALUATION (communes à tous les algorithmes)
# ---------------------------------------------------------------------
def evaluer(sp, y_vrai, y_pred):
    """Accuracy, Précision, Rappel, F1 (binaire : classe positive choisie ; sinon moyenne macro)."""
    binaire = len(sp["class_names"]) == 2
    if binaire:
        neg = 1 - sp["pos_label"]
        kw = dict(average="binary", pos_label=sp["pos_label"], labels=[neg, sp["pos_label"]], zero_division=0)
    else:
        kw = dict(average="macro", zero_division=0)
    return {"Accuracy": accuracy_score(y_vrai, y_pred),
            "Précision": precision_score(y_vrai, y_pred, **kw),
            "Rappel": recall_score(y_vrai, y_pred, **kw),
            "F1-score": f1_score(y_vrai, y_pred, **kw)}


def comptes_binaires(sp, y_vrai, y_pred):
    pos = sp["pos_label"]
    tn, fp, fn, tp = confusion_matrix(y_vrai, y_pred, labels=[1 - pos, pos]).ravel()
    return {"TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn)}


def figure_matrice(sp, y_vrai, y_pred, titre):
    n = len(sp["class_names"])
    taille = 4 if n <= 4 else min(9, 3 + 0.5 * n)
    fig, ax = plt.subplots(figsize=(taille, taille * 0.9))
    ConfusionMatrixDisplay.from_predictions(y_vrai, y_pred, labels=list(range(n)),
                                            display_labels=sp["class_names"], ax=ax, colorbar=False)
    ax.set_title(titre)
    if n > 6:
        plt.setp(ax.get_xticklabels(), rotation=45)
    fig.tight_layout()
    return fig


def montrer_matrices(sp, predictions):
    """predictions : dict {nom du modèle: y_pred}"""
    noms = list(predictions)
    for debut in range(0, len(noms), 2):
        cols = st.columns(2)
        for col, nom in zip(cols, noms[debut:debut + 2]):
            with col:
                figure_vers_page(figure_matrice(sp, sp["y_test"], predictions[nom], nom))


def graphique_barres(tableau, titre):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    tableau.plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_title(titre)
    ax.set_ylabel("Score")
    ax.grid(axis="y")
    plt.setp(ax.get_xticklabels(), rotation=0)
    ax.legend(loc="lower right")
    fig.tight_layout()
    figure_vers_page(fig)


def mise_a_l_echelle(Xtr, Xte, methode="standard"):
    sc = StandardScaler() if methode == "standard" else MinMaxScaler()
    a = sc.fit_transform(Xtr)
    b = sc.transform(Xte)
    if methode == "minmax":
        b = np.clip(b, 0, 1)
    return a, b


def entropie(v):
    p = np.bincount(v) / len(v)
    p = p[p > 0]
    return -(p * np.log2(p)).sum()


def meilleur_gain_ratio(x, y, max_seuils=50):
    """Meilleur seuil d'un attribut selon le Gain Ratio (critère de C4.5)."""
    h = entropie(y)
    valeurs = np.unique(x)
    if len(valeurs) < 2:
        return 0.0, 0.0, np.nan
    seuils = (valeurs[:-1] + valeurs[1:]) / 2
    if len(seuils) > max_seuils:
        seuils = seuils[np.linspace(0, len(seuils) - 1, max_seuils).astype(int)]
    meilleur = (0.0, 0.0, np.nan)
    for s in seuils:
        gauche = x <= s
        w = gauche.mean()
        gain = h - w * entropie(y[gauche]) - (1 - w) * entropie(y[~gauche])
        info = -(w * np.log2(w) + (1 - w) * np.log2(1 - w))
        gr = gain / info
        if gr > meilleur[0]:
            meilleur = (gr, gain, s)
    return meilleur


def resume_partition(sp):
    st.caption(f"Cible : **{sp['cible']}** | Tâche : **{sp['tache']}** | "
               f"Apprentissage : **{len(sp['y_train'])}** | Test : **{len(sp['y_test'])}** | "
               f"Variables : **{len(sp['features'])}**")


# ---------------------------------------------------------------------
# PARTIE 6 : BARRE LATÉRALE (chargement du dataset + navigation)
# ---------------------------------------------------------------------
def barre_laterale():
    st.sidebar.title("📊 Projet FD")
    st.sidebar.subheader("Charger un dataset")
    fichier = st.sidebar.file_uploader("Fichier (.csv, .arff, .xlsx)", type=["csv", "arff", "xlsx", "xls", "txt"],
                                       key="uploader")
    if fichier is not None:
        ident = (fichier.name, fichier.size)
        if st.session_state.fichier_id != ident:
            try:
                definir_dataset(lire_fichier(fichier), fichier.name)
                st.session_state.fichier_id = ident
                st.session_state.msg = f"Fichier « {fichier.name} » chargé avec succès."
            except Exception as e:
                st.sidebar.error(f"Impossible de lire le fichier : {e}")

    exemple = st.sidebar.selectbox("Ou un dataset d'exemple", ["—", "Iris", "Wine", "Breast Cancer (TP5)", "Diabetes (TP4, régression)"],
                                   key="exemple")
    if st.sidebar.button("Charger l'exemple", key="btn_exemple") and exemple != "—":
        definir_dataset(charger_exemple(exemple), exemple)
        st.session_state.msg = f"Exemple « {exemple} » chargé."

    if st.session_state.df is not None:
        st.sidebar.success(f"Dataset : {st.session_state.nom_fichier}\n\n{st.session_state.df.shape[0]} lignes × {st.session_state.df.shape[1]} colonnes")
    st.sidebar.divider()
    return st.sidebar.radio("Navigation", PAGES, key="page")


# ---------------------------------------------------------------------
# PARTIE 7 : PAGE ACCUEIL
# ---------------------------------------------------------------------
def page_accueil():
    st.title("📊 Projet final – Fouille de données")
    st.markdown("""
Cette application regroupe **tous les algorithmes étudiés en cours** et le **prétraitement manuel** des données.

**Comment l'utiliser (dans l'ordre) :**
1. **Charger un dataset** dans la barre de gauche (fichier `.csv`, `.arff` ou `.xlsx`), ou choisir un exemple.
2. **1. Données** : explorer le dataset (aperçu, statistiques, valeurs manquantes, doublons, graphiques).
3. **2. Prétraitement** : choisir **une colonne**, puis appliquer l'opération voulue (valeurs manquantes, suppression, normalisation, codification, discrétisation, valeurs aberrantes...).
4. **3. Partition** : choisir la colonne cible et séparer en apprentissage / test.
5. **Algorithmes** (pages 4 à 8) : cliquer sur le bouton pour lancer l'algorithme et voir les résultats.
6. **9. Comparaison** : comparer tous les algorithmes de classification.

| Page | Contenu |
|---|---|
| 4. k-NN | k-plus proches voisins, k variable, courbe de précision, meilleur k (TP1) |
| 5. Naive Bayes | GaussianNB et MultinomialNB, comparaison (TP3) |
| 6. Arbres | C4.5 (entropie) et CART (Gini), élagage, arbre visualisé (TP4 arbres) |
| 7. Régression linéaire | Simple et multiple, équations, MAE / RMSE / R² (TP4 régression) |
| 8. Réseau de neurones | MLP, convergence, métriques, ROC / AUC (TP5) |
""")
    if st.session_state.df is None:
        st.info("👈 Commencez par charger un dataset dans la barre de gauche.")


# ---------------------------------------------------------------------
# PARTIE 8 : PAGE DONNÉES (exploration)
# ---------------------------------------------------------------------
def page_donnees():
    df = st.session_state.df
    st.header("1. Exploration des données")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Lignes", df.shape[0])
    c2.metric("Colonnes", df.shape[1])
    c3.metric("Valeurs manquantes", int(df.isnull().sum().sum()))
    c4.metric("Doublons", int(df.duplicated().sum()))

    st.subheader("Aperçu des données")
    n = st.slider("Nombre de lignes à afficher", 5, 50, 5, key="nb_lignes")
    afficher(df.head(n))

    st.subheader("Types, valeurs distinctes et valeurs manquantes")
    resume = pd.DataFrame({"Type": df.dtypes.astype(str), "Valeurs distinctes": df.nunique(),
                           "Manquantes": df.isnull().sum(), "% manquantes": (df.isnull().mean() * 100).round(1)})
    afficher(resume.reset_index().rename(columns={"index": "Colonne"}))

    st.subheader("Statistiques descriptives")
    num = df.select_dtypes(include=np.number).columns.tolist()
    if num:
        choix = st.multiselect("Colonnes numériques à décrire", num, default=num[:8], key="stat_cols")
        if choix:
            d = df[choix].describe().T
            d = d.rename(columns={"mean": "moyenne", "std": "écart-type", "min": "minimum", "50%": "médiane", "max": "maximum"})
            afficher(d.round(3).reset_index().rename(columns={"index": "Colonne"}))
    else:
        st.info("Aucune colonne numérique.")

    st.subheader("Visualisation d'une colonne")
    col = st.selectbox("Colonne", list(df.columns), key="viz_col")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    if pd.api.types.is_numeric_dtype(df[col]) and df[col].nunique() > 15:
        ax.hist(df[col].dropna(), bins=30)
        ax.set_ylabel("Effectif")
    else:
        df[col].astype(str).value_counts().head(25).sort_index().plot(kind="bar", ax=ax)
        ax.set_ylabel("Effectif")
    ax.set_title(col)
    fig.tight_layout()
    figure_vers_page(fig)

    st.subheader("Corrélations")
    if len(num) >= 2:
        choix2 = st.multiselect("Colonnes pour la matrice de corrélation (max 15)", num, default=num[:8], key="corr_cols")
        if len(choix2) >= 2:
            choix2 = choix2[:15]
            corr = df[choix2].corr().round(2)
            fig, ax = plt.subplots(figsize=(7, 5.5))
            im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
            fig.colorbar(im)
            ax.set_xticks(range(len(corr)))
            ax.set_yticks(range(len(corr)))
            ax.set_xticklabels(corr.columns, rotation=45, ha="right")
            ax.set_yticklabels(corr.columns)
            for i in range(len(corr)):
                for j in range(len(corr)):
                    ax.text(j, i, corr.iloc[i, j], ha="center", va="center", fontsize=7)
            fig.tight_layout()
            figure_vers_page(fig)


# ---------------------------------------------------------------------
# PARTIE 9 : PAGE PRÉTRAITEMENT (manuel, une colonne à la fois)
# ---------------------------------------------------------------------
def appliquer(nouveau_df, message):
    """Enregistre l'opération (avec possibilité d'annuler) puis rafraîchit la page."""
    st.session_state.history.append(st.session_state.df.copy())
    st.session_state.df = nouveau_df
    st.session_state.split = None
    st.session_state.res = {}
    st.session_state.split_id += 1
    st.session_state.msg = message
    st.rerun()


def page_pretraitement():
    df = st.session_state.df
    st.header("2. Prétraitement manuel")
    st.write("Choisissez **une colonne**, puis l'opération à appliquer. Chaque opération peut être annulée.")

    # Boutons globaux
    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("↩ Annuler la dernière opération", key="btn_annuler"):
            if st.session_state.history:
                st.session_state.df = st.session_state.history.pop()
                st.session_state.split = None
                st.session_state.res = {}
                st.session_state.split_id += 1
                st.session_state.msg = "Dernière opération annulée."
                st.rerun()
            else:
                st.warning("Aucune opération à annuler.")
    with b2:
        if st.button("🔄 Revenir au dataset d'origine", key="btn_reset"):
            st.session_state.df = st.session_state.df_orig.copy()
            st.session_state.history = []
            st.session_state.split = None
            st.session_state.res = {}
            st.session_state.split_id += 1
            st.session_state.msg = "Dataset d'origine restauré."
            st.rerun()
    with b3:
        st.download_button("⬇ Télécharger le dataset prétraité (CSV)", df.to_csv(index=False).encode("utf-8"),
                           file_name="dataset_pretraite.csv", mime="text/csv", key="btn_dl")

    # Choix de la colonne
    if st.session_state.get("col_pre") not in list(df.columns):
        st.session_state["col_pre"] = df.columns[0]
    colonne = st.selectbox("Colonne à traiter", list(df.columns), key="col_pre")
    serie = df[colonne]
    est_num = pd.api.types.is_numeric_dtype(serie)

    i1, i2, i3, i4 = st.columns(4)
    i1.metric("Type", str(serie.dtype))
    i2.metric("Valeurs distinctes", int(serie.nunique()))
    i3.metric("Manquantes", int(serie.isna().sum()))
    i4.metric("Doublons (dataset)", int(df.duplicated().sum()))
    if est_num and serie.notna().any():
        st.caption(f"Min = {serie.min():.4g} | Max = {serie.max():.4g} | Moyenne = {serie.mean():.4g} | "
                   f"Médiane = {serie.median():.4g} | Écart-type = {serie.std():.4g}")
    else:
        st.caption("Valeurs les plus fréquentes : " + ", ".join(f"{k} ({v})" for k, v in serie.astype(str).value_counts().head(5).items()))

    onglets = st.tabs(["Valeurs manquantes", "Suppression", "Normalisation", "Codification",
                       "Discrétisation", "Valeurs aberrantes", "Conversion / Renommer"])

    # --- Onglet 1 : valeurs manquantes
    with onglets[0]:
        options = ["Remplacer par la moyenne", "Remplacer par la médiane",
                   "Remplacer par le mode (valeur la plus fréquente)", "Remplacer par une valeur constante"]
        choix = st.radio("Méthode", options, key="mv_choix")
        cste = st.text_input("Valeur constante", "0", key="mv_cste") if choix == options[3] else None
        if st.button("Appliquer", key="btn_mv"):
            erreur = None
            nouveau = df.copy()
            if serie.isna().sum() == 0:
                erreur = "Cette colonne n'a aucune valeur manquante."
            elif choix in options[:2] and not est_num:
                erreur = "La moyenne et la médiane n'existent que pour une colonne numérique."
            else:
                if choix == options[0]:
                    valeur = serie.mean()
                elif choix == options[1]:
                    valeur = serie.median()
                elif choix == options[2]:
                    valeur = serie.mode().iloc[0]
                else:
                    try:
                        valeur = float(cste) if est_num else cste
                    except ValueError:
                        valeur, erreur = None, "La valeur constante doit être un nombre pour une colonne numérique."
                if erreur is None:
                    nouveau[colonne] = serie.fillna(valeur)
            if erreur:
                st.error(erreur)
            else:
                appliquer(nouveau, f"Valeurs manquantes de « {colonne} » remplacées par {valeur}.")

    # --- Onglet 2 : suppression
    with onglets[1]:
        options = ["Supprimer cette colonne",
                   "Supprimer les lignes où cette colonne est manquante",
                   "Supprimer les lignes ayant au moins une valeur manquante (toutes colonnes)",
                   "Supprimer les lignes en double",
                   "Supprimer les lignes où cette colonne vaut une valeur donnée"]
        choix = st.radio("Opération", options, key="sup_choix")
        val_sup = st.text_input("Valeur à supprimer", "", key="sup_val") if choix == options[4] else None
        if st.button("Appliquer", key="btn_sup"):
            nouveau = df.copy()
            erreur, msg = None, ""
            if choix == options[0]:
                if df.shape[1] == 1:
                    erreur = "Impossible de supprimer la seule colonne du dataset."
                else:
                    nouveau = df.drop(columns=colonne)
                    msg = f"Colonne « {colonne} » supprimée."
            elif choix == options[1]:
                nouveau = df[serie.notna()]
                msg = f"{len(df) - len(nouveau)} ligne(s) supprimée(s)."
            elif choix == options[2]:
                nouveau = df.dropna()
                msg = f"{len(df) - len(nouveau)} ligne(s) supprimée(s)."
            elif choix == options[3]:
                nouveau = df.drop_duplicates()
                msg = f"{len(df) - len(nouveau)} doublon(s) supprimé(s)."
            else:
                if est_num:
                    try:
                        masque = serie == float(val_sup)
                    except ValueError:
                        masque, erreur = None, "Entrez un nombre valide."
                else:
                    masque = serie.astype(str) == val_sup
                if erreur is None:
                    nouveau = df[~masque.fillna(False)]
                    msg = f"{len(df) - len(nouveau)} ligne(s) supprimée(s)."
            if erreur:
                st.error(erreur)
            elif len(nouveau) == 0:
                st.error("Cette opération supprimerait toutes les lignes : elle est refusée.")
            else:
                appliquer(nouveau.reset_index(drop=True), msg)

    # --- Onglet 3 : normalisation
    with onglets[2]:
        if not est_num:
            st.info("La normalisation n'est possible que pour une colonne numérique.")
        else:
            choix = st.radio("Méthode", ["Min-Max (valeurs entre 0 et 1)", "Z-score (moyenne 0, écart-type 1)"], key="norm_choix")
            garder = st.checkbox("Garder la colonne d'origine (créer une nouvelle colonne)", key="norm_garder")
            if st.button("Appliquer", key="btn_norm"):
                if serie.dropna().nunique() < 2:
                    st.error("La colonne est constante : normalisation impossible.")
                else:
                    if choix.startswith("Min-Max"):
                        res = (serie - serie.min()) / (serie.max() - serie.min())
                        suffixe = "_minmax"
                    else:
                        res = (serie - serie.mean()) / serie.std(ddof=0)
                        suffixe = "_zscore"
                    nouveau = df.copy()
                    nouveau[colonne + suffixe if garder else colonne] = res
                    appliquer(nouveau, f"Colonne « {colonne} » normalisée ({choix.split(' (')[0]}).")

    # --- Onglet 4 : codification
    with onglets[3]:
        choix = st.radio("Méthode", ["Label Encoding (une catégorie = un nombre)", "One-Hot Encoding (une colonne 0/1 par catégorie)"],
                         key="cod_choix")
        garder = st.checkbox("Garder la colonne d'origine (Label Encoding)", key="cod_garder")
        if st.button("Appliquer", key="btn_cod"):
            if choix.startswith("Label"):
                cat = serie.astype("category")
                codes = cat.cat.codes.astype(float).where(cat.cat.codes >= 0, np.nan)
                if codes.notna().all():
                    codes = codes.astype(int)
                nouveau = df.copy()
                nouveau[colonne + "_code" if garder else colonne] = codes
                mapping = {str(c): i for i, c in enumerate(cat.cat.categories)}
                apercu = ", ".join(f"{k}→{v}" for k, v in list(mapping.items())[:12]) + ("..." if len(mapping) > 12 else "")
                appliquer(nouveau, f"Label Encoding de « {colonne} » : {apercu}")
            else:
                if serie.nunique() > 50:
                    st.error(f"Trop de modalités ({serie.nunique()}) pour un One-Hot Encoding (maximum 50).")
                else:
                    nouveau = pd.get_dummies(df, columns=[colonne], prefix=colonne, dtype=int)
                    appliquer(nouveau, f"One-Hot Encoding de « {colonne} » : {nouveau.shape[1] - df.shape[1] + 1} nouvelles colonnes.")

    # --- Onglet 5 : discrétisation
    with onglets[4]:
        if not est_num:
            st.info("La discrétisation n'est possible que pour une colonne numérique.")
        else:
            methode = st.radio("Méthode", ["Largeur égale (intervalles de même taille)", "Fréquence égale (même nombre de valeurs par groupe)"],
                               key="dis_methode")
            nb = st.slider("Nombre de groupes", 2, 10, 3, key="dis_nb")
            etiq = st.radio("Étiquettes", ["Nombres (0, 1, 2...)", "Texte (faible, moyen, élevé... ou C1, C2...)"], key="dis_etiq")
            garder = st.checkbox("Garder la colonne d'origine (créer une nouvelle colonne)", key="dis_garder")
            if st.button("Appliquer", key="btn_dis"):
                try:
                    if methode.startswith("Largeur"):
                        codes = pd.cut(serie, bins=nb, labels=False)
                    else:
                        codes = pd.qcut(serie.rank(method="first"), q=nb, labels=False)
                    if etiq.startswith("Texte"):
                        noms = ["faible", "moyen", "élevé"] if nb == 3 else [f"C{i + 1}" for i in range(nb)]
                        codes = codes.map(lambda v: noms[int(v)] if pd.notna(v) else np.nan)
                    elif codes.notna().all():
                        codes = codes.astype(int)
                    nouveau = df.copy()
                    nouveau[colonne + "_disc" if garder else colonne] = codes
                    appliquer(nouveau, f"Colonne « {colonne} » discrétisée en {nb} groupes.")
                except Exception as e:
                    st.error(f"Discrétisation impossible : {e}")

    # --- Onglet 6 : valeurs aberrantes
    with onglets[5]:
        if not est_num:
            st.info("Les valeurs aberrantes ne se traitent que sur une colonne numérique.")
        else:
            facteur = st.slider("Facteur IQR (1.5 = standard)", 1.0, 3.0, 1.5, 0.1, key="out_fact")
            q1, q3 = serie.quantile(0.25), serie.quantile(0.75)
            iqr = q3 - q1
            bas, haut = q1 - facteur * iqr, q3 + facteur * iqr
            masque = (serie < bas) | (serie > haut)
            st.write(f"Bornes : **[{bas:.4g} ; {haut:.4g}]** → **{int(masque.sum())}** valeur(s) aberrante(s) détectée(s).")
            choix = st.radio("Action", ["Remplacer par les bornes", "Supprimer les lignes aberrantes", "Remplacer par la médiane"], key="out_choix")
            if st.button("Appliquer", key="btn_out"):
                if masque.sum() == 0:
                    st.warning("Aucune valeur aberrante avec ce facteur.")
                else:
                    nouveau = df.copy()
                    if choix.startswith("Remplacer par les bornes"):
                        nouveau[colonne] = serie.clip(bas, haut)
                    elif choix.startswith("Supprimer"):
                        nouveau = df[~masque].reset_index(drop=True)
                    else:
                        nouveau[colonne] = serie.where(~masque, serie.median())
                    appliquer(nouveau, f"{int(masque.sum())} valeur(s) aberrante(s) de « {colonne} » traitée(s).")

    # --- Onglet 7 : conversion / renommer
    with onglets[6]:
        choix = st.radio("Opération", ["Convertir en nombres", "Convertir en texte", "Renommer la colonne"], key="conv_choix")
        nouveau_nom = st.text_input("Nouveau nom", colonne, key="conv_nom") if choix == "Renommer la colonne" else None
        if st.button("Appliquer", key="btn_conv"):
            nouveau = df.copy()
            if choix == "Convertir en nombres":
                conv = pd.to_numeric(serie, errors="coerce")
                perdus = int(conv.isna().sum() - serie.isna().sum())
                nouveau[colonne] = conv
                appliquer(nouveau, f"« {colonne} » convertie en nombres ({perdus} valeur(s) non convertible(s) → manquantes).")
            elif choix == "Convertir en texte":
                nouveau[colonne] = serie.map(lambda v: str(v) if pd.notna(v) else np.nan)
                appliquer(nouveau, f"« {colonne} » convertie en texte.")
            else:
                nom = (nouveau_nom or "").strip()
                if not nom:
                    st.error("Entrez un nom.")
                elif nom != colonne and nom in df.columns:
                    st.error("Ce nom existe déjà.")
                else:
                    appliquer(nouveau.rename(columns={colonne: nom}), f"« {colonne} » renommée en « {nom} ».")

    st.subheader("Dataset actuel")
    st.caption(f"{df.shape[0]} lignes × {df.shape[1]} colonnes | {int(df.isnull().sum().sum())} valeur(s) manquante(s) | "
               f"{len(st.session_state.history)} opération(s) appliquée(s)")
    afficher(df.head(8))


# ---------------------------------------------------------------------
# PARTIE 10 : PAGE PARTITION
# ---------------------------------------------------------------------
def page_partition():
    df = st.session_state.df
    st.header("3. Choix de la cible et partition apprentissage / test")
    if st.session_state.get("cible") not in list(df.columns):
        st.session_state["cible"] = df.columns[-1]
    cible = st.selectbox("Colonne cible (à prédire)", list(df.columns), key="cible")

    numerique = pd.api.types.is_numeric_dtype(df[cible])
    defaut = 1 if (numerique and df[cible].nunique() > 15) else 0
    tache = st.radio("Type de problème", ["Classification", "Régression"], index=defaut, horizontal=True,
                     key=f"tache_{cible}")

    classe_pos = None
    if tache == "Classification":
        valeurs = df[cible].dropna()
        if pd.api.types.is_numeric_dtype(valeurs) and (valeurs % 1 == 0).all():
            valeurs = valeurs.astype(int)
        classes = sorted(valeurs.astype(str).unique())
        st.caption(f"{len(classes)} classe(s) : " + ", ".join(classes[:15]) + ("..." if len(classes) > 15 else ""))
        if len(classes) == 2:
            classe_pos = st.selectbox("Classe positive (pour la précision, le rappel et le F1)", classes,
                                      index=1, key=f"pos_{cible}")

    c1, c2, c3 = st.columns(3)
    taille = c1.slider("Part de test", 0.1, 0.5, 0.2, 0.05, key="taille_test")
    graine = c2.number_input("random_state", 0, 9999, 42, key="graine")
    stratifier = c3.checkbox("Stratifier (mêmes proportions de classes)", value=True, key="stratif")

    if st.button("✂ Partitionner les données", key="btn_partition"):
        try:
            st.session_state.split = preparer_donnees(df, cible, tache, taille, int(graine), stratifier, classe_pos)
            st.session_state.res = {}
        except Exception as e:
            st.session_state.split = None
            st.error(f"Partition impossible : {e}")

    sp = st.session_state.split
    if sp is not None:
        st.success("Partition effectuée.")
        resume_partition(sp)
        for info in sp["infos"]:
            st.info(info)
        if sp["tache"] == "Classification":
            rep = pd.DataFrame({"Apprentissage": pd.Series(sp["y_train"]).map(lambda i: sp["class_names"][i]).value_counts(),
                                "Test": pd.Series(sp["y_test"]).map(lambda i: sp["class_names"][i]).value_counts()}).fillna(0).astype(int)
            st.write("Répartition des classes :")
            afficher(rep.reset_index().rename(columns={"index": "Classe"}))
        st.write("Aperçu des données d'apprentissage prêtes pour les modèles :")
        afficher(sp["X_train"].iloc[:, :12].head(5))


# ---------------------------------------------------------------------
# PARTIE 11 : PAGE k-NN
# ---------------------------------------------------------------------
def page_knn():
    sp = exiger_partition("Classification")
    st.header("4. k plus proches voisins (k-NN)")
    resume_partition(sp)
    c1, c2, c3 = st.columns(3)
    k_min, k_max = c1.slider("Valeurs de k", 1, 30, (1, 10), key=f"knn_k_{sp['id']}")
    distance = c2.selectbox("Distance", ["euclidean", "manhattan"], key="knn_dist")
    critere = c3.selectbox("Mesure pour choisir le meilleur k", ["Précision", "Accuracy", "Rappel", "F1-score"], key="knn_crit")
    normaliser = st.checkbox("Normaliser les données avant (StandardScaler)", value=False, key="knn_norm")

    if st.button("▶ Lancer k-NN", key="btn_knn"):
        Xtr, Xte = sp["X_train"].values, sp["X_test"].values
        if normaliser:
            Xtr, Xte = mise_a_l_echelle(Xtr, Xte, "standard")
        lignes, preds = [], {}
        ks = [k for k in range(k_min, k_max + 1) if k <= len(Xtr)]
        if not ks:
            st.error(f"k doit être inférieur ou égal au nombre d'exemples d'apprentissage ({len(Xtr)}).")
            st.stop()
        barre = st.progress(0.0, text="Calcul en cours...")
        for i, k in enumerate(ks):
            modele = KNeighborsClassifier(n_neighbors=k, metric=distance).fit(Xtr, sp["y_train"])
            p = modele.predict(Xte)
            preds[k] = p
            ligne = {"k": k}
            if len(sp["class_names"]) == 2:
                ligne.update(comptes_binaires(sp, sp["y_test"], p))
            ligne.update(evaluer(sp, sp["y_test"], p))
            lignes.append(ligne)
            barre.progress((i + 1) / len(ks), text=f"k = {k}")
        barre.empty()
        tab = pd.DataFrame(lignes).set_index("k")
        meilleur = int(tab[critere].idxmax())
        st.session_state.res["knn"] = {"tab": tab, "meilleur": meilleur, "pred": preds[meilleur], "critere": critere}

    r = st.session_state.res.get("knn")
    if r:
        st.subheader("Résultats pour chaque k")
        afficher(r["tab"].round(3).reset_index())
        fig, ax = plt.subplots(figsize=(8, 4))
        for m in ["Précision", "Accuracy", "Rappel", "F1-score"]:
            ax.plot(r["tab"].index, r["tab"][m], marker="o", label=m)
        ax.axvline(r["meilleur"], color="red", linestyle="--", alpha=0.5)
        ax.set_xlabel("k")
        ax.set_ylabel("Score")
        ax.set_title("Performances en fonction de k")
        ax.grid(True)
        ax.legend()
        figure_vers_page(fig)
        valeur = r["tab"].loc[r["meilleur"], r["critere"]]
        st.success(f"Meilleur k = **{r['meilleur']}** ({r['critere']} = {valeur:.3f})")
        montrer_matrices(sp, {f"Matrice de confusion (k = {r['meilleur']})": r["pred"]})
        with st.expander("Rappel sur k-NN"):
            st.markdown("""
- **Principe :** pour chaque exemple de test, on calcule la distance à tous les exemples d'apprentissage, on garde les **k plus proches** et on prend la **classe majoritaire**.
- **Avantages :** simple, pas d'entraînement. **Inconvénients :** lent sur de grands datasets, sensible au choix de k, au bruit et à l'échelle des variables (d'où l'intérêt de normaliser).
- Un **petit k** est sensible au bruit ; un **grand k** lisse trop. Le meilleur k est souvent intermédiaire.
""")


# ---------------------------------------------------------------------
# PARTIE 12 : PAGE NAIVE BAYES
# ---------------------------------------------------------------------
def page_bayes():
    sp = exiger_partition("Classification")
    st.header("5. Naive Bayes : GaussianNB et MultinomialNB")
    resume_partition(sp)
    alpha = st.slider("Lissage de Laplace (alpha) pour MultinomialNB", 0.0, 5.0, 1.0, 0.1, key="nb_alpha")
    st.caption("GaussianNB utilise les données telles quelles (loi normale). MultinomialNB demande des valeurs positives : "
               "les données sont ramenées entre 0 et 1 (Min-Max) avant.")

    if st.button("▶ Lancer GaussianNB et MultinomialNB", key="btn_nb"):
        Xtr, Xte = sp["X_train"].values, sp["X_test"].values        # tableaux denses
        gnb = GaussianNB().fit(Xtr, sp["y_train"])
        p_g = gnb.predict(Xte)
        Xtr_m, Xte_m = mise_a_l_echelle(Xtr, Xte, "minmax")
        mnb = MultinomialNB(alpha=alpha).fit(Xtr_m, sp["y_train"])
        p_m = mnb.predict(Xte_m)
        metr = {"GaussianNB": evaluer(sp, sp["y_test"], p_g), "MultinomialNB": evaluer(sp, sp["y_test"], p_m)}
        comptes = None
        if len(sp["class_names"]) == 2:
            comptes = {"GaussianNB": comptes_binaires(sp, sp["y_test"], p_g), "MultinomialNB": comptes_binaires(sp, sp["y_test"], p_m)}
        st.session_state.res["nb"] = {"metr": metr, "preds": {"GaussianNB": p_g, "MultinomialNB": p_m}, "comptes": comptes}

    r = st.session_state.res.get("nb")
    if r:
        st.subheader("Tableau comparatif")
        tab = pd.DataFrame(r["metr"]).round(3)
        afficher(tab.reset_index().rename(columns={"index": "Mesure"}))
        if r["comptes"]:
            st.write("Matrices de confusion (valeurs) :")
            afficher(pd.DataFrame(r["comptes"]).reset_index().rename(columns={"index": ""}))
        graphique_barres(tab, "GaussianNB vs MultinomialNB")
        montrer_matrices(sp, r["preds"])
        f1g, f1m = r["metr"]["GaussianNB"]["F1-score"], r["metr"]["MultinomialNB"]["F1-score"]
        if abs(f1g - f1m) < 1e-9:
            st.success("Égalité entre GaussianNB et MultinomialNB (même F1-score).")
        else:
            st.success(f"Meilleur algorithme (F1-score) : **{'GaussianNB' if f1g > f1m else 'MultinomialNB'}** "
                       f"({max(f1g, f1m):.3f} contre {min(f1g, f1m):.3f})")
        with st.expander("Avantages et inconvénients"):
            st.markdown("""
**GaussianNB** : adapté aux **valeurs numériques continues** (loi normale par classe), rapide. Inconvénient : l'hypothèse de loi normale est souvent fausse ; il n'accepte pas les matrices creuses (conversion en format dense).

**MultinomialNB** : adapté aux **comptages, catégories et textes**, très rapide, accepte les matrices creuses. Inconvénient : exige des valeurs positives ; perte d'information si on discrétise des nombres continus.

**Limite commune :** l'hypothèse d'**indépendance** des variables (« naïf »). Le meilleur algorithme dépend du **type de données**.
""")


# ---------------------------------------------------------------------
# PARTIE 13 : PAGE ARBRES DE DÉCISION (C4.5 et CART)
# ---------------------------------------------------------------------
def page_arbres():
    sp = exiger_partition("Classification")
    st.header("6. Arbres de décision : C4.5 et CART")
    resume_partition(sp)
    c1, c2 = st.columns(2)
    alpha = c1.slider("Élagage (ccp_alpha) : 0 = pas d'élagage", 0.0, 0.1, 0.02, 0.005, key="arb_alpha")
    prof = c2.selectbox("Profondeur maximale", ["Illimitée"] + list(range(2, 16)), key="arb_prof")
    md = None if prof == "Illimitée" else int(prof)
    st.caption("C4.5 : critère **entropie** (gain d'information). CART : **indice de Gini**, arbres binaires. "
               "Les deux sont construits avec scikit-learn ; le Gain Ratio de C4.5 est calculé à part ci-dessous. "
               "Si l'accuracy baisse trop après l'élagage, diminuez ccp_alpha (surtout avec beaucoup de classes ou de variables).")

    if st.button("▶ Construire les arbres C4.5 et CART", key="btn_arb"):
        g = sp["graine"]
        modeles = {}
        for nom, crit in [("C4.5", "entropy"), ("CART", "gini")]:
            modeles[nom + " complet"] = DecisionTreeClassifier(criterion=crit, max_depth=md, random_state=g).fit(sp["X_train"].values, sp["y_train"])
            modeles[nom + " élagué"] = DecisionTreeClassifier(criterion=crit, max_depth=md, ccp_alpha=alpha, random_state=g).fit(sp["X_train"].values, sp["y_train"])
        preds = {n: m.predict(sp["X_test"].values) for n, m in modeles.items()}
        metr = {n: evaluer(sp, sp["y_test"], p) for n, p in preds.items()}
        st.session_state.res["arbres"] = {"modeles": modeles, "preds": preds, "metr": metr}

    r = st.session_state.res.get("arbres")
    if r:
        st.subheader("Effet de l'élagage")
        struct = pd.DataFrame({"Feuilles": {n: m.get_n_leaves() for n, m in r["modeles"].items()},
                               "Profondeur": {n: m.get_depth() for n, m in r["modeles"].items()},
                               "Accuracy (test)": {n: r["metr"][n]["Accuracy"] for n in r["modeles"]}}).round(3)
        afficher(struct.reset_index().rename(columns={"index": "Arbre"}))

        st.subheader("Comparaison C4.5 / CART (arbres élagués)")
        tab = pd.DataFrame({"C4.5": r["metr"]["C4.5 élagué"], "CART": r["metr"]["CART élagué"]}).round(3)
        afficher(tab.reset_index().rename(columns={"index": "Mesure"}))
        graphique_barres(tab, "C4.5 vs CART")
        montrer_matrices(sp, {"C4.5 (élagué)": r["preds"]["C4.5 élagué"], "CART (élagué)": r["preds"]["CART élagué"]})
        f1c, f1g = r["metr"]["C4.5 élagué"]["F1-score"], r["metr"]["CART élagué"]["F1-score"]
        if abs(f1c - f1g) < 1e-9:
            st.success("Égalité (même F1-score) : on préfère l'arbre le plus petit.")
        else:
            st.success(f"Meilleur algorithme (F1-score) : **{'C4.5' if f1c > f1g else 'CART'}** ({max(f1c, f1g):.3f} contre {min(f1c, f1g):.3f})")

        st.subheader("Visualisation de l'arbre")
        v1, v2 = st.columns(2)
        quel = v1.radio("Arbre à afficher", ["C4.5 élagué", "CART élagué", "C4.5 complet", "CART complet"], horizontal=True, key="arb_quel")
        prof_aff = v2.slider("Profondeur affichée", 1, 6, 3, key="arb_aff")
        modele = r["modeles"][quel]
        fig, ax = plt.subplots(figsize=(16, 8))
        plot_tree(modele, feature_names=sp["features"], class_names=sp["class_names"], filled=True,
                  max_depth=prof_aff, fontsize=8, ax=ax)
        figure_vers_page(fig)
        with st.expander("Arbre en texte"):
            st.code(export_text(modele, feature_names=list(sp["features"]), max_depth=8))

        with st.expander("Gain Ratio des attributs (critère de C4.5)"):
            Xtr = sp["X_train"]
            cols = list(Xtr.columns)
            if len(cols) > 40:
                cols = list(Xtr.var().sort_values(ascending=False).index[:40])
                st.caption("Dataset large : calcul sur les 40 variables ayant la plus grande variance.")
            lignes = []
            for c in cols:
                gr, gain, seuil = meilleur_gain_ratio(Xtr[c].values, sp["y_train"])
                lignes.append([c, seuil, gain, gr])
            gr_tab = pd.DataFrame(lignes, columns=["Attribut", "Meilleur seuil", "Gain", "Gain Ratio"]).sort_values("Gain Ratio", ascending=False).round(3)
            afficher(gr_tab.head(15))
        with st.expander("Rappel sur C4.5 et CART"):
            st.markdown("""
- **C4.5** : choisit l'attribut avec le meilleur **Gain Ratio** (gain d'information corrigé), gère les attributs numériques et catégoriels, utilise l'**élagage**.
- **CART** : utilise l'**indice de Gini**, construit des arbres **binaires**, sert aussi à la régression, utilise l'élagage (coût-complexité).
- **Élagage** : supprime les branches peu utiles pour limiter le **sur-apprentissage**.
""")


# ---------------------------------------------------------------------
# PARTIE 14 : PAGE RÉGRESSION LINÉAIRE (simple et multiple)
# ---------------------------------------------------------------------
def mesures_regression(y_vrai, y_pred):
    mse = mean_squared_error(y_vrai, y_pred)
    return {"MAE": mean_absolute_error(y_vrai, y_pred), "MSE": mse, "RMSE": mse ** 0.5, "R²": r2_score(y_vrai, y_pred)}


def page_regression():
    sp = exiger_partition("Régression")
    st.header("7. Régression linéaire simple et multiple")
    resume_partition(sp)
    Xtr, Xte, ytr, yte = sp["X_train"], sp["X_test"], sp["y_train"], sp["y_test"]

    with np.errstate(all="ignore"):
        corr = Xtr.apply(lambda c: np.corrcoef(c, ytr)[0, 1] if c.std() > 0 else 0.0).fillna(0.0)
    defaut = list(Xtr.columns).index(corr.abs().idxmax())
    var = st.selectbox("Variable explicative pour la régression simple (par défaut : la plus corrélée à la cible)",
                       list(Xtr.columns), index=defaut, key=f"reg_var_{sp['id']}")
    st.caption("En régression la cible est continue : on évalue avec MAE, MSE, RMSE et R² (Accuracy, Précision, Rappel et matrice de confusion sont des mesures de classification).")

    if st.button("▶ Lancer les régressions simple et multiple", key="btn_reg"):
        simple = LinearRegression().fit(Xtr[[var]], ytr)
        multiple = LinearRegression().fit(Xtr, ytr)
        res = {"var": var, "simple": simple, "multiple": multiple,
               "p_simple": simple.predict(Xte[[var]]), "p_multiple": multiple.predict(Xte)}
        res["m_simple"] = mesures_regression(yte, res["p_simple"])
        res["m_multiple"] = mesures_regression(yte, res["p_multiple"])
        res["tr_simple"] = r2_score(ytr, simple.predict(Xtr[[var]]))
        res["tr_multiple"] = r2_score(ytr, multiple.predict(Xtr))
        st.session_state.res["reg"] = res

    r = st.session_state.res.get("reg")
    if r:
        v = r["var"]
        a, b = r["simple"].coef_[0], r["simple"].intercept_
        st.subheader(f"Régression linéaire simple ({v})")
        st.latex(rf"Y = {a:.2f} \times X + {b:.2f}")
        st.write(f"**Y** = cible « {sp['cible']} » | **X** = « {v} » | **a** (pente) = {a:.3f} | **b** (constante) = {b:.3f}")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.scatter(Xte[v], yte, s=14, label="Données de test")
        x_ligne = np.linspace(Xtr[v].min(), Xtr[v].max(), 100)
        ax.plot(x_ligne, a * x_ligne + b, color="red", label="Droite de régression")
        ax.set_xlabel(v)
        ax.set_ylabel(sp["cible"])
        ax.legend()
        ax.grid(True)
        figure_vers_page(fig)

        st.subheader("Régression linéaire multiple")
        coef = pd.Series(r["multiple"].coef_, index=Xtr.columns)
        st.write(f"**b₀ (constante)** = {r['multiple'].intercept_:.3f}")
        tri = coef.reindex(coef.abs().sort_values(ascending=False).index)
        afficher(pd.DataFrame({"Variable": tri.index, "Coefficient": tri.values.round(3)}).head(30))
        if len(coef) <= 30:
            eq = f"Y = {r['multiple'].intercept_:.2f}" + "".join(f" + ({c:.1f} × {n})" for n, c in coef.items())
            st.code(eq)
        top = tri.head(15).sort_values()
        fig, ax = plt.subplots(figsize=(7, max(3, 0.3 * len(top))))
        top.plot(kind="barh", ax=ax)
        ax.set_title("Coefficients (les plus grands en valeur absolue)")
        ax.grid(axis="x")
        fig.tight_layout()
        figure_vers_page(fig)

        st.subheader("Évaluation sur le jeu de test")
        tab = pd.DataFrame({"Régression simple": r["m_simple"], "Régression multiple": r["m_multiple"]}).round(3)
        afficher(tab.reset_index().rename(columns={"index": "Mesure"}))
        st.write(f"R² apprentissage : simple = {r['tr_simple']:.3f} | multiple = {r['tr_multiple']:.3f}")
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
        for ax, p, titre in [(axes[0], r["p_simple"], "Simple"), (axes[1], r["p_multiple"], "Multiple")]:
            ax.scatter(yte, p, s=14)
            ax.plot([yte.min(), yte.max()], [yte.min(), yte.max()], color="red")
            ax.set_xlabel("Valeur réelle")
            ax.set_ylabel("Valeur prédite")
            ax.set_title(titre)
            ax.grid(True)
        fig.tight_layout()
        figure_vers_page(fig)
        r2s, r2m = r["m_simple"]["R²"], r["m_multiple"]["R²"]
        st.success(f"Meilleur modèle (R²) : **{'régression multiple' if r2m > r2s else 'régression simple'}** ({max(r2s, r2m):.3f} contre {min(r2s, r2m):.3f})")
        with st.expander("Rappel"):
            st.markdown("""
- **Simple** : Y = aX + b (une variable). **Multiple** : Y = b₀ + b₁X₁ + … + bₙXₙ (plusieurs variables).
- **MAE** : erreur absolue moyenne ; **MSE** : erreur quadratique moyenne ; **RMSE** = √MSE ; **R²** : part de la variabilité expliquée (1 = parfait, 0 = prédire la moyenne).
- **Attention** à la **multicolinéarité** : des variables très corrélées rendent leurs coefficients instables.
""")


# ---------------------------------------------------------------------
# PARTIE 15 : PAGE RÉSEAU DE NEURONES (MLP)
# ---------------------------------------------------------------------
def analyser_tailles(texte):
    nombres = [int(x) for x in re.split(r"[,; ]+", texte.strip()) if x]
    if not nombres or any(n <= 0 for n in nombres):
        raise ValueError("Entrez des entiers positifs séparés par des virgules.")
    return nombres


def courbe_roc(sp, modele, Xte):
    """Renvoie (fpr, tpr, auc). Binaire : classe positive. Multi-classes : micro-moyenne."""
    proba = modele.predict_proba(Xte)
    classes = list(modele.classes_)
    if len(sp["class_names"]) == 2 and sp["pos_label"] in classes:
        y_bin = (sp["y_test"] == sp["pos_label"]).astype(int)
        score = proba[:, classes.index(sp["pos_label"])]
    else:
        y_bin = label_binarize(sp["y_test"], classes=classes).ravel()
        score = proba.ravel()
    fpr, tpr, _ = roc_curve(y_bin, score)
    return fpr, tpr, auc(fpr, tpr)


def page_mlp():
    sp = exiger_partition("Classification")
    st.header("8. Réseau de neurones (MLP)")
    resume_partition(sp)
    onglet1, onglet2 = st.tabs(["Modèle MLP (TP5)", "Influence du nombre de neurones (ROC / AUC)"])

    with onglet1:
        c1, c2, c3 = st.columns(3)
        archi = c1.text_input("Couches cachées (ex : 16, 8)", "16, 8", key="mlp_archi")
        activation = c2.selectbox("Fonction d'activation", ["relu", "tanh", "logistic"], key="mlp_act")
        max_iter = c3.number_input("Itérations maximales", 50, 5000, 500, 50, key="mlp_iter")
        if st.button("▶ Entraîner le MLP", key="btn_mlp"):
            try:
                tailles = tuple(analyser_tailles(archi))
            except ValueError as e:
                st.error(str(e))
                tailles = None
            if tailles:
                with st.spinner("Entraînement en cours..."):
                    Xtr, Xte = mise_a_l_echelle(sp["X_train"].values, sp["X_test"].values, "standard")
                    mlp = MLPClassifier(hidden_layer_sizes=tailles, activation=activation, max_iter=int(max_iter),
                                        random_state=sp["graine"]).fit(Xtr, sp["y_train"])
                    pred = mlp.predict(Xte)
                    res = {"tailles": tailles, "n_iter": mlp.n_iter_, "max_iter": int(max_iter), "pred": pred,
                           "metr": evaluer(sp, sp["y_test"], pred), "perte": mlp.loss_curve_,
                           "proba": mlp.predict_proba(Xte)[:5], "classes": list(mlp.classes_)}
                    try:
                        res["roc"] = courbe_roc(sp, mlp, Xte)
                    except Exception:
                        res["roc"] = None
                    st.session_state.res["mlp"] = res

        r = st.session_state.res.get("mlp")
        if r:
            st.write(f"Architecture : entrée ({len(sp['features'])}) → " + " → ".join(map(str, r["tailles"])) + f" → sortie ({len(sp['class_names'])} classes)")
            if r["n_iter"] < r["max_iter"]:
                st.success(f"Convergence atteinte après {r['n_iter']} itérations (maximum : {r['max_iter']}).")
            else:
                st.warning(f"Le réseau n'a pas convergé en {r['max_iter']} itérations : augmentez le nombre d'itérations.")
            if len(sp["class_names"]) == 2:
                afficher(pd.DataFrame([comptes_binaires(sp, sp["y_test"], r["pred"])]))
            afficher(pd.DataFrame([r["metr"]]).round(3))
            col_a, col_b = st.columns(2)
            with col_a:
                fig, ax = plt.subplots(figsize=(5, 3.8))
                ax.plot(r["perte"])
                ax.set_xlabel("Itération")
                ax.set_ylabel("Perte (loss)")
                ax.set_title("Courbe d'apprentissage")
                ax.grid(True)
                figure_vers_page(fig)
            with col_b:
                figure_vers_page(figure_matrice(sp, sp["y_test"], r["pred"], "Matrice de confusion"))
            if r["roc"]:
                fpr, tpr, aire = r["roc"]
                fig, ax = plt.subplots(figsize=(5, 4))
                ax.plot(fpr, tpr, label=f"AUC = {aire:.3f}")
                ax.plot([0, 1], [0, 1], "--", color="gray")
                ax.set_xlabel("FP rate")
                ax.set_ylabel("TP rate")
                ax.set_title("Courbe ROC" + ("" if len(sp["class_names"]) == 2 else " (micro-moyenne)"))
                ax.legend()
                ax.grid(True)
                figure_vers_page(fig)
            with st.expander("Probabilités prédites (5 premiers exemples du test)"):
                afficher(pd.DataFrame(r["proba"], columns=[f"P({sp['class_names'][c]})" for c in r["classes"]]).round(3))

    with onglet2:
        st.write("Réseau avec **une seule couche cachée** dont on fait varier le nombre de neurones. Une courbe ROC par modèle.")
        c1, c2 = st.columns(2)
        txt = c1.text_input("Nombres de neurones (séparés par des virgules)", "1, 5, 10, 20", key="mlp_liste")
        it2 = c2.number_input("Itérations maximales", 50, 5000, 500, 50, key="mlp_iter2")
        if st.button("▶ Lancer l'étude", key="btn_mlp2"):
            try:
                liste = analyser_tailles(txt)
            except ValueError as e:
                st.error(str(e))
                liste = None
            if liste:
                Xtr, Xte = mise_a_l_echelle(sp["X_train"].values, sp["X_test"].values, "standard")
                lignes, courbes = [], {}
                barre = st.progress(0.0, text="Entraînement...")
                for i, n in enumerate(liste):
                    mlp = MLPClassifier(hidden_layer_sizes=(n,), max_iter=int(it2), random_state=sp["graine"]).fit(Xtr, sp["y_train"])
                    pred = mlp.predict(Xte)
                    ligne = {"Neurones": n, "Accuracy": accuracy_score(sp["y_test"], pred)}
                    try:
                        fpr, tpr, aire = courbe_roc(sp, mlp, Xte)
                        courbes[n] = (fpr, tpr, aire)
                        ligne["AUC"] = aire
                    except Exception:
                        ligne["AUC"] = np.nan
                    lignes.append(ligne)
                    barre.progress((i + 1) / len(liste), text=f"{n} neurone(s)")
                barre.empty()
                st.session_state.res["mlp2"] = {"tab": pd.DataFrame(lignes).set_index("Neurones"), "courbes": courbes}

        r2 = st.session_state.res.get("mlp2")
        if r2:
            afficher(r2["tab"].round(3).reset_index())
            fig, ax = plt.subplots(figsize=(7, 5))
            for n, (fpr, tpr, aire) in r2["courbes"].items():
                ax.plot(fpr, tpr, label=f"{n} neurones (AUC = {aire:.3f})")
            ax.plot([0, 1], [0, 1], "--", color="gray")
            ax.set_xlabel("FP rate (taux de faux positifs)")
            ax.set_ylabel("TP rate (taux de vrais positifs)")
            ax.set_title("Courbes ROC")
            ax.legend()
            ax.grid(True)
            figure_vers_page(fig)
            if r2["tab"]["AUC"].notna().any():
                st.success(f"Meilleure AUC : **{int(r2['tab']['AUC'].idxmax())} neurone(s)** ({r2['tab']['AUC'].max():.3f})")


# ---------------------------------------------------------------------
# PARTIE 16 : PAGE COMPARAISON DE TOUS LES ALGORITHMES
# ---------------------------------------------------------------------
def page_comparaison():
    sp = exiger_partition("Classification")
    st.header("9. Comparaison des algorithmes de classification")
    resume_partition(sp)
    st.caption("Chaque algorithme est lancé avec des paramètres standards sur la même partition.")
    c1, c2 = st.columns(2)
    k = c1.slider("k pour k-NN", 1, 20, 5, key="cmp_k")
    alpha = c2.slider("Élagage des arbres (ccp_alpha)", 0.0, 0.05, 0.005, 0.005, key="cmp_alpha")
    if st.button("▶ Comparer tous les algorithmes", key="btn_cmp"):
        Xtr, Xte = sp["X_train"].values, sp["X_test"].values
        Xtr_s, Xte_s = mise_a_l_echelle(Xtr, Xte, "standard")
        Xtr_m, Xte_m = mise_a_l_echelle(Xtr, Xte, "minmax")
        g = sp["graine"]
        ytr = sp["y_train"]
        with st.spinner("Calcul en cours..."):
            preds = {
                f"k-NN (k={k})": KNeighborsClassifier(n_neighbors=min(k, len(ytr))).fit(Xtr_s, ytr).predict(Xte_s),
                "GaussianNB": GaussianNB().fit(Xtr, ytr).predict(Xte),
                "MultinomialNB": MultinomialNB().fit(Xtr_m, ytr).predict(Xte_m),
                "C4.5": DecisionTreeClassifier(criterion="entropy", ccp_alpha=alpha, random_state=g).fit(Xtr, ytr).predict(Xte),
                "CART": DecisionTreeClassifier(criterion="gini", ccp_alpha=alpha, random_state=g).fit(Xtr, ytr).predict(Xte),
                "MLP (16, 8)": MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=500, random_state=g).fit(Xtr_s, ytr).predict(Xte_s),
            }
        st.session_state.res["cmp"] = {"preds": preds, "metr": {n: evaluer(sp, sp["y_test"], p) for n, p in preds.items()}}

    r = st.session_state.res.get("cmp")
    if r:
        tab = pd.DataFrame(r["metr"]).T.round(3)
        afficher(tab.reset_index().rename(columns={"index": "Algorithme"}))
        graphique_barres(tab, "Comparaison des algorithmes")
        meilleur = tab["F1-score"].idxmax()
        st.success(f"Meilleur algorithme selon le F1-score : **{meilleur}** ({tab.loc[meilleur, 'F1-score']:.3f})")
        montrer_matrices(sp, {meilleur: r["preds"][meilleur]})


# ---------------------------------------------------------------------
# PARTIE 17 : PROGRAMME PRINCIPAL
# ---------------------------------------------------------------------
def main():
    initialiser_etat()
    page = barre_laterale()
    if st.session_state.msg:
        st.success(st.session_state.msg)
        st.session_state.msg = None
    if page == PAGES[0]:
        page_accueil()
        return
    if st.session_state.df is None:
        st.info("👈 Chargez d'abord un dataset (fichier ou exemple) dans la barre de gauche.")
        return
    {PAGES[1]: page_donnees, PAGES[2]: page_pretraitement, PAGES[3]: page_partition,
     PAGES[4]: page_knn, PAGES[5]: page_bayes, PAGES[6]: page_arbres,
     PAGES[7]: page_regression, PAGES[8]: page_mlp, PAGES[9]: page_comparaison}[page]()


main()
