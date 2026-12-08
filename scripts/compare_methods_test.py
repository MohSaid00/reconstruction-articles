"""Compare toutes les méthodes sur le jeu de test."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import (
    GRAPH_EMBEDDING_MODEL, DEFAULT_DEVICE, DEFAULT_GRAPH_THRESHOLD
)
from src.clustering.graph_pipeline import run_graph_pipeline
from src.clustering.spatial import cluster_page
from src.embeddings.sbert_embeddings import SBERTEncoder
from src.preprocessing.extract_xml import extract_page_xml
from src.preprocessing.prepare_blocks import prepare_blocks


def main():
    split = json.loads(
        (ROOT / "data/processed/dataset_split.json").read_text(encoding="utf-8"))
    baselines = json.loads(
        (ROOT / "config/baselines.json").read_text(encoding="utf-8"))
    graph_model = joblib.load(ROOT / "models/graph_lightgbm.joblib")
    encoder = SBERTEncoder(GRAPH_EMBEDDING_MODEL, DEFAULT_DEVICE)

    methods = ["Region XML", "Agglomerative", "HDBSCAN", "Graphe"]
    scores = {m: [] for m in methods}
    counts = {m: [] for m in methods}

    for number, name in enumerate(split["test"], start=1):
        page = extract_page_xml(ROOT / name.replace("\\", "/"))
        blocks = prepare_blocks(page)
        embeddings = encoder.encode_blocks(blocks)
        print(f"[{number}/{len(split['test'])}] {page['source']}")

        graph = run_graph_pipeline(
            blocks, encoder.model, graph_model, DEFAULT_GRAPH_THRESHOLD)
        clusters = next(iter(graph["results"].values()))
        node_label = {n: i for i, nodes in enumerate(clusters) for n in nodes}

        predictions = {
            "Region XML": [str(b["region_id"]) for b in page["blocks"]],
            "Graphe": [node_label[b["id"]] for b in blocks],
        }
        for method, params in baselines.items():
            predictions[method] = cluster_page(
                method, blocks, embeddings, params)

        valid = [i for i, b in enumerate(blocks) if b["article_id"] is not None]
        truth = [blocks[i]["article_id"] for i in valid]

        for method in methods:
            predicted = [predictions[method][i] for i in valid]
            scores[method].append(adjusted_rand_score(truth, predicted))
            counts[method].append(len(set(predicted)))

    print(f"\n{'Méthode':<16}{'ARI moyen':>11}{'ARI médian':>13}{'Groupes':>10}")
    for method in methods:
        print(f"{method:<16}{np.mean(scores[method]):>11.4f}"
              f"{np.median(scores[method]):>13.4f}{np.mean(counts[method]):>10.1f}")


if __name__ == "__main__":
    main()
