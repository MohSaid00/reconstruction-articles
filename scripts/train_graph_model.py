
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

from src.features.layout_features import add_page_features
from src.preprocessing.extract_xml import extract_page_xml
from src.preprocessing.prepare_blocks import prepare_blocks
from src.clustering.graph_lightgbm import (
    train_graph_model,
    FEATURE_COLUMNS
)

from sklearn.metrics import precision_recall_fscore_support

SPLIT_FILE = Path("data/processed/dataset_split.json")
TRAIN_FILE = Path("data/processed/graph_train.csv")
VALIDATION_FILE = Path("data/processed/graph_validation.csv")
MODEL_FILE = Path("models/graph_lightgbm.joblib")


def add_features(pairs, xml_files):
    """Complète les paires du CSV avec les indices de mise en page."""
    paths = [Path(name.replace("\\", "/")) for name in xml_files]
    pages = {path.name: path for path in paths}

    return pd.concat([
        add_page_features(
            group,
            prepare_blocks(extract_page_xml(pages[filename]))
        )
        for filename, group in pairs.groupby("filename")
    ], ignore_index=True)


def main():
    print("Chargement des datasets...")

    split = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    train = add_features(pd.read_csv(TRAIN_FILE), split["train"])
    validation = add_features(pd.read_csv(VALIDATION_FILE), split["validation"])

    print(f"Train      : {len(train):,} paires")
    print(f"Validation : {len(validation):,} paires")

    X_train = train[FEATURE_COLUMNS]
    y_train = train["label"].astype(int)

    X_val = validation[FEATURE_COLUMNS]
    y_val = validation["label"].astype(int)

    print("\nEntraînement LightGBM...")

    model = train_graph_model(train)

    print("\nÉvaluation sur la validation...")

    probabilities = model.predict_proba(X_val)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    print("\nAnalyse des seuils :")

    for threshold in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        predictions = (probabilities >= threshold).astype(int)

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_val,
            predictions,
            average="binary",
            zero_division=0
        )

        print(
            f"Seuil {threshold:.1f} | "
            f"Précision: {precision:.3f} | "
            f"Rappel: {recall:.3f} | "
            f"F1: {f1:.3f}"
        )

    print("\nMatrice de confusion :")
    predictions = (probabilities >= 0.5).astype(int)
    print(confusion_matrix(y_val, predictions))

    print("\nRapport de classification :")
    print(classification_report(y_val, predictions))

    print(f"ROC-AUC : {roc_auc_score(y_val, probabilities):.4f}")
    print(
        f"Average Precision : "
        f"{average_precision_score(y_val, probabilities):.4f}"
    )

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)

    print(f"\nModèle sauvegardé : {MODEL_FILE}")


if __name__ == "__main__":
    main()
