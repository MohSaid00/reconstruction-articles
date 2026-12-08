import pandas as pd
from pathlib import Path

from src.features.graph_features import build_features
from src.features.layout_features import add_page_features
from src.clustering.graph_lightgbm import predict_graph_links
from src.clustering.graph_network import build_article_graph


def run_graph_pipeline(blocks, sbert_model, model, threshold=0.55):
    rows = []

    for block in blocks:
        rows.append({
            "id": block["id"],
            "x": block["xmin"] * block["image_w"],
            "y": block["ymin"] * block["image_h"],
            "w": (block["xmax"] - block["xmin"]) * block["image_w"],
            "h": (block["ymax"] - block["ymin"]) * block["image_h"],
            "text": block["text"],
            "filename": Path(block["source"]).name
        })

    blocks_df = pd.DataFrame(rows)

    features = build_features(blocks_df, sbert_model)

    if features.empty:
        raise ValueError("Aucune paire de blocs n'a été générée.")

    features = pd.concat([
        add_page_features(
            pairs,
            [b for b in blocks if Path(b["source"]).name == filename]
        )
        for filename, pairs in features.groupby("filename")
    ], ignore_index=True)

    # Prédiction avec le modèle déjà entraîné
    features["pred"] = predict_graph_links(
        model,
        features,
        threshold=threshold
    )

    results = {}

    print("\nReconstruction des articles avec NetworkX...")

    for filename, links in features.groupby("filename"):
        page_blocks = blocks_df[blocks_df["filename"] == filename]
        page_nodes = page_blocks["id"].tolist()

        clusters = build_article_graph(links, page_nodes)
        results[filename] = clusters

    return {
        "features": features,
        "results": results
    }
