# Guide : projet final FD (interface Streamlit)

## 1. Mettre en place le projet (une seule fois)

1. Sur ton Bureau, crée un dossier nommé **projet_fd**.
2. Mets dedans ces 3 fichiers : **app.py**, **requirements.txt**, **lancer_projet.bat**.
   - Si tu préfères copier-coller : crée un fichier `app.py` (avec VS Code ou le Bloc-notes), ouvre le `app.py` téléchargé, fais **Ctrl + A** puis **Ctrl + C**, colle dans ton fichier avec **Ctrl + V**, et enregistre.
3. Ouvre **CMD dans ce dossier** : ouvre le dossier dans l'explorateur Windows, clique sur la barre d'adresse, tape `cmd` puis Entrée.
4. Installe les bibliothèques :
   ```
   pip install -r requirements.txt
   ```

## 2. Lancer le site

Dans le même CMD :
```
python -m streamlit run app.py
```
Le navigateur s'ouvre sur **http://localhost:8501**. Si Streamlit demande un e-mail, appuie sur Entrée. Pour arrêter : **Ctrl + C** dans CMD.

Raccourci : double-clique sur **lancer_projet.bat** (il installe puis lance).

## 3. Utiliser le site (dans l'ordre)

| Étape | Page | Ce que tu fais |
|---|---|---|
| 1 | Barre de gauche | **Charger le fichier** du dataset (.csv, .arff ou .xlsx), ou un exemple |
| 2 | 1. Données | Voir l'aperçu, les statistiques, les valeurs manquantes, les doublons, les graphiques |
| 3 | 2. Prétraitement | Choisir **une colonne**, puis une opération (voir ci-dessous) et cliquer sur **Appliquer** |
| 4 | 3. Partition | Choisir la **colonne cible**, le type (Classification / Régression), puis **Partitionner** |
| 5 | 4 à 8 | Cliquer sur le bouton de l'algorithme : k-NN, Naive Bayes, Arbres, Régression, MLP |
| 6 | 9. Comparaison | Comparer tous les algorithmes de classification |

### Opérations de prétraitement (page 2, une colonne à la fois)
- **Valeurs manquantes** : moyenne, médiane, mode, valeur constante.
- **Suppression** : la colonne, les lignes à valeur manquante, les doublons, les lignes ayant une valeur donnée.
- **Normalisation** : Min-Max, Z-score.
- **Codification** : Label Encoding, One-Hot Encoding.
- **Discrétisation** : largeur égale, fréquence égale.
- **Valeurs aberrantes** : méthode IQR (remplacer par les bornes, supprimer, remplacer par la médiane).
- **Conversion / Renommer** : convertir en nombres ou en texte, renommer une colonne.
- Boutons **Annuler**, **Revenir au dataset d'origine** et **Télécharger le dataset prétraité**.

### Si le prétraitement n'est pas fait
Avant les modèles, l'application prépare **automatiquement** ce qui reste (valeurs manquantes imputées par médiane ou mode, texte encodé en one-hot) et l'indique à la page 3. Pour la présentation, fais le prétraitement toi-même.

## 4. Le jour de la présentation

1. Lance le site **avant** de passer (aucune connexion internet n'est nécessaire).
2. **La veille**, quand la prof donne le dataset : charge-le, passe toutes les pages une fois, vérifie la colonne cible et le type (Classification ou Régression).
3. Dans la page 3, vérifie la **classe positive** si la cible a 2 classes (elle sert à la précision, au rappel et au F1).
4. Les gros datasets (comme MNIST, 5000 × 785) prennent quelques secondes par algorithme : attends la fin du calcul.

## 5. Problèmes fréquents

| Problème | Solution |
|---|---|
| `streamlit n'est pas reconnu` | Utilise toujours `python -m streamlit run app.py` |
| `ModuleNotFoundError` | `pip install -r requirements.txt` |
| Le port est déjà utilisé | `python -m streamlit run app.py --server.port 8502` |
| Message « Faites d'abord la partition » | Va à la page 3 et clique sur **Partitionner** |
| Message « Refaites la partition en choisissant Régression » | La régression (page 7) demande une cible numérique et le type « Régression » à la page 3 |
| La page est bloquée | Appuie sur **F5** (les données chargées seront à recharger) |
| Un fichier ne se lit pas | Vérifie qu'il est en .csv, .arff ou .xlsx |

## 6. Structure du code (pour expliquer à la prof)

Le fichier `app.py` est découpé en parties numérotées :

| Partie | Contenu |
|---|---|
| 1 | Importation des bibliothèques |
| 2 | État de l'application (mémoire entre les clics) |
| 3 | Chargement des fichiers (CSV, ARFF, Excel) |
| 4 | Préparation automatique et partition apprentissage / test |
| 5 | Fonctions d'évaluation (accuracy, précision, rappel, F1, matrice de confusion) |
| 6 | Barre latérale (chargement et navigation) |
| 7 à 9 | Pages Accueil, Données, Prétraitement |
| 10 | Page Partition |
| 11 | Page k-NN |
| 12 | Page Naive Bayes |
| 13 | Page Arbres (C4.5 et CART) |
| 14 | Page Régression linéaire |
| 15 | Page Réseau de neurones (MLP) |
| 16 | Page Comparaison |
| 17 | Programme principal |
