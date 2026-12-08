"""
Règle HDBSCAN et Agglomerative (texte + position) sur la validation.

    python scripts/tune_baselines.py
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import GRAPH_EMBEDDING_MODEL, DEFAULT_DEVICE
from src.clustering.spatial import (
    distance_matrix, agglomerative_tree, cut_tree, hdbscan_labels
)
from src.embeddings.sbert_embeddings import SBERTEncoder
from src.preprocessing.extract_xml import extract_page_xml
from src.preprocessing.prepare_blocks import prepare_blocks

BEST_PATH = ROOT / "config/baselines.json"
X_WEIGHTS = [0.5, 1, 2, 3]
TEXT_WEIGHTS = [0.0, 0.05, 0.15]
LINKAGES = ["single", "average"]
THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
HDBSCAN_GRID = list(itertools.product([20, 40, 80], [1, 5, 10], ["eom", "leaf"]))


def load(part, encoder):
    split = json.loads(
        (ROOT / "data/processed/dataset_split.json").read_text(encoding="utf-8")
    )
    pages = []
    for name in split[part]:
        blocks = prepare_blocks(
            extract_page_xml(ROOT / name.replace("\\", "/"))
        )
        pages.append((blocks, encoder.encode_blocks(blocks)))
    return pages


def ari(blocks, labels):
    valid = [i for i, b in enumerate(blocks) if b["article_id"] is not None]
    return adjusted_rand_score(
        [blocks[i]["article_id"] for i in valid], [labels[i] for i in valid]
    )


def tune(pages):
    scores = {}

    def add(method, params, score):
        key = (method, tuple(sorted(params.items())))
        scores.setdefault(key, []).append(score)

    weights = list(itertools.product(X_WEIGHTS, TEXT_WEIGHTS))

    for blocks, embeddings in tqdm(pages, desc="Pages de validation"):
        for x_weight, text_weight in weights:
            distance = distance_matrix(blocks, embeddings, x_weight, text_weight)
            common = {"x_weight": x_weight, "text_weight": text_weight}

            for method in LINKAGES:
                tree = agglomerative_tree(distance, method)
                for threshold in THRESHOLDS:
                    add("Agglomerative",
                        {**common, "linkage": method, "threshold": threshold},
                        ari(blocks, cut_tree(tree, threshold)))

            for size, samples, selection in HDBSCAN_GRID:
                add("HDBSCAN",
                    {**common, "min_cluster_size": size,
                     "min_samples": samples, "selection": selection},
                    ari(blocks, hdbscan_labels(distance, size, samples, selection)))

    best = {}
    for method in ("Agglomerative", "HDBSCAN"):
        candidates = {k: np.mean(v) for k, v in scores.items() if k[0] == method}
        for text in (False, True):
            subset = [k for k in candidates if (dict(k[1])["text_weight"] > 0) == text]
            top = max(subset, key=candidates.get)
            label = "position + texte" if text else "position seule"
            print(f"{method:<14} {label:<17} ARI {candidates[top]:.4f}  {dict(top[1])}")
        top = max(candidates, key=candidates.get)
        best[method] = dict(top[1])

    BEST_PATH.write_text(json.dumps(best, indent=2), encoding="utf-8")
    print(f"\nRéglages enregistrés : {BEST_PATH}")


def main():
    encoder = SBERTEncoder(GRAPH_EMBEDDING_MODEL, DEFAULT_DEVICE)
    tune(load("validation", encoder))


if __name__ == "__main__":
    main()
