# Reconstruction d'articles de journaux anciens

Sur une page de journal numérisée, l'OCR fournit des centaines de lignes de texte, sans dire à quel article chacune appartient. Ce projet les regroupe par article, remet le texte dans l'ordre de lecture et permet de chercher un sujet dans la page.

| La page colorée par article | Un article retrouvé dans le scan |
|---|---|
| ![Page colorée](docs/app-1.jpg) | ![Article sélectionné](docs/app-3.jpg) |

## Résultats

Évaluation sur 19 pages de test (5 éditions jamais vues à l'entraînement). La métrique est l'ARI (*Adjusted Rand Index*) calculé par page : 1 correspond au regroupement exact, 0 au niveau du hasard.

| Méthode | ARI moyen | ARI médian | Groupes par page |
|---|---:|---:|---:|
| **Graphe (LightGBM)** | **0,530** | **0,569** | 48 |
| HDBSCAN (position + texte) | 0,441 | 0,459 | 18 |
| Clustering agglomératif (position + texte) | 0,433 | 0,464 | 22 |
| Référence : une région XML = un article | 0,110 | 0,087 | 346 |

Les paramètres de chaque méthode ont été choisis sur les 32 pages de validation.

## Méthode

1. Lecture des lignes et de leurs coordonnées dans le fichier PAGE-XML.
2. Pour chaque ligne, création de paires avec ses 8 plus proches voisines.
3. Un classifieur LightGBM estime si les deux lignes d'une paire appartiennent au même article, à partir de :
   - la similarité sémantique (`paraphrase-multilingual-MiniLM-L12-v2`) ;
   - la géométrie, relative à la taille de la page ;
   - la mise en page et le texte : titre entre les deux lignes, hauteur des caractères, ponctuation, majuscules.
4. Les paires dont la probabilité atteint 0,55 forment un graphe ; ses composantes connexes sont les articles.
5. Chaque article est lu colonne par colonne, puis exporté en TXT, JSON et PAGE-XML.

### Ce qui a fait progresser la méthode par graphe

Tous les choix ont été faits sur les 32 pages de validation.

| Étape | ARI validation |
|---|---:|
| Version initiale (distances en pixels) | 0,525 |
| Distances relatives à la page | 0,573 |
| Ajout des indices de mise en page et de texte | **0,627** |

Deux pistes ont été écartées : la détection de communautés (Louvain) n'améliorait pas le score, et l'appartenance à la même région XML n'ajoutait rien (+0,0001).

Sur le test, la version initiale obtenait 0,476 et la version finale 0,530.

### Méthodes non supervisées

La distance entre deux lignes combine l'écart horizontal, l'espace vertical et la différence de sens (SBERT). HDBSCAN et le clustering agglomératif travaillent sur cette matrice de distances.

La position apporte l'essentiel : avec la position seule, la validation atteint déjà 0,476 (agglomératif) et 0,467 (HDBSCAN), contre 0,478 avec le texte pour les deux. Avec le texte seul, la première version du projet obtenait moins de 0,02 sur le test.

## Partir de l'image : effet de l'OCR

Tesseract (modèle français) permet de traiter une page sans PAGE-XML.

**Prétraitement**, comparé sur 60 lignes de chacune des 32 pages de validation :

| Prétraitement des lignes | CER | WER |
|---|---:|---:|
| **Aucun (niveaux de gris)** | **36,6 %** | **50,4 %** |
| Contraste | 36,6 % | 50,4 % |
| Marge | 40,2 % | 55,2 % |
| Agrandissement ×2 | 43,5 % | 55,0 % |
| Contraste, agrandissement et marge | 47,2 % | 58,8 % |

Aucun prétraitement testé n'améliore la lecture. Un premier essai sur une seule page suggérait l'inverse : il ne se généralisait pas.

**Reconnaissance sur le test** (20 803 lignes) : CER 34,7 %, WER 52,8 %, par rapport au texte du PAGE-XML.

**Effet sur la reconstruction des articles** (19 pages de test) :

| Entrée | ARI moyen |
|---|---:|
| Lignes et texte du PAGE-XML | 0,530 |
| Lignes du PAGE-XML, texte lu par Tesseract | 0,514 |
| Image seule : détection et lecture par Tesseract | 0,424 |

La reconstruction résiste bien aux erreurs de lecture (-0,016), mais beaucoup moins à la détection des lignes : Tesseract n'en retrouve que 78,1 %, et le score baisse à 0,424. Une ligne non retrouvée est comptée comme un groupe isolé. Le modèle de regroupement n'a pas été réentraîné sur des lignes détectées par Tesseract.

## Limites

- Le jeu de test est petit (19 pages) et issu d'une seule collection.
- L'écart entre validation (0,627) et test (0,530) montre que le score dépend des éditions évaluées.
- Sans PAGE-XML, la détection des lignes par Tesseract fait nettement baisser le score.
- Un seul lien erroné suffit à fusionner deux articles.
- L'ordre de lecture repose sur une règle géométrique, non évaluée quantitativement.

## Données

[NewsEye / READ, journaux français (BnF), séparation d'articles](https://zenodo.org/records/4600636), G. Mühlberger et G. Hackl, licence CC BY 4.0. Ce projet utilise 183 pages (38 éditions), réparties par édition : 132 pages pour l'entraînement, 32 pour la validation, 19 pour le test.

Placer les fichiers XML dans `data/raw/AS_TrainingSet_BnF_NewsEye_v2/`.

## Installation

Python 3.12.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Pour l'OCR, installer aussi [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) avec le français.

## Reproduire les résultats

```powershell
python scripts/split_dataset.py
python scripts/prepare_graph_dataset.py
python scripts/train_graph_model.py
python scripts/tune_baselines.py
python scripts/compare_methods_test.py
python scripts/evaluate_ocr.py preprocessing
python scripts/evaluate_ocr.py test
```

## Utilisation

Application web, sur http://127.0.0.1:7860 :

```powershell
python app.py
```

Déposer le scan de la page, son fichier PAGE-XML, ou les deux. Sans XML, Tesseract lit l'image. Avec le scan, un clic sur un article affiche son découpage dans l'image et son texte. Le dossier `examples/` contient une page de test (*Le Gaulois*, 15 juillet 1869, scan réduit, issue du jeu de données ci-dessous) pour essayer sans rien télécharger.

En ligne de commande :

```powershell
python main.py --xml "examples/18690715_1-0001.xml" --method graph
```

La ligne de commande calcule aussi des scores : elle attend une page annotée.

Avec Docker :

```bash
docker build -t articles .
docker run -p 7860:7860 articles
```

## Tests

```powershell
python -m unittest discover -s tests -v
```

## Structure

```text
app.py            application Gradio
main.py           pipeline en ligne de commande
config/           paramètres
src/              lecture XML, OCR, indices, regroupement, export
scripts/          préparation des données, entraînement, évaluation
models/           modèle LightGBM entraîné
examples/         une page pour essayer
docs/             captures d'écran
tests/            tests unitaires
```