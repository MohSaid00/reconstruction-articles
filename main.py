"""Reconstruit les articles d'une page annotée, avec la méthode choisie."""
import argparse
import json
from pathlib import Path

import joblib

from config.settings import (
    DEFAULT_DEVICE, DEFAULT_GRAPH_THRESHOLD, GRAPH_EMBEDDING_MODEL, PROJECT_ROOT
)
from src.clustering.graph_pipeline import run_graph_pipeline
from src.clustering.spatial import cluster_page
from src.embeddings.sbert_embeddings import SBERTEncoder
from src.evaluation.evaluate import evaluate_clustering
from src.export.export_json import export_json
from src.export.export_page_xml import export_page_xml
from src.export.export_txt import export_txt
from src.preprocessing.extract_xml import extract_page_xml
from src.preprocessing.prepare_blocks import prepare_blocks
from src.reconstruction.reconstruct_articles import reconstruct_articles
from src.visualization.visualize import plot_clusters

GRAPH_MODEL_PATH = PROJECT_ROOT / "models/graph_lightgbm.joblib"
BASELINES_PATH = PROJECT_ROOT / "config/baselines.json"
NAMES = {"agglomerative": "Agglomerative", "hdbscan": "HDBSCAN"}


def main():
    parser = argparse.ArgumentParser(
        description="Reconstruction automatique d'articles de journaux"
    )
    parser.add_argument("--xml", required=True, help="Fichier PAGE-XML")
    parser.add_argument(
        "--method", choices=["graph", "agglomerative", "hdbscan"],
        default="graph"
    )
    parser.add_argument("--threshold", type=float, default=DEFAULT_GRAPH_THRESHOLD,
                        help="Seuil de la méthode par graphe")
    args = parser.parse_args()

    xml_path = Path(args.xml)
    if not xml_path.exists():
        parser.error(f"Fichier XML introuvable : {xml_path}")

    print("\n1. Extraction PAGE-XML")
    page = extract_page_xml(xml_path)
    blocks = prepare_blocks(page)
    print(f"Blocs à traiter : {len(blocks)}")

    print(f"\n2. Méthode : {args.method}")
    encoder = SBERTEncoder(GRAPH_EMBEDDING_MODEL, DEFAULT_DEVICE)

    if args.method == "graph":
        graph = run_graph_pipeline(
            blocks, encoder.model, joblib.load(GRAPH_MODEL_PATH), args.threshold)
        clusters = next(iter(graph["results"].values()))
        node_label = {n: i for i, nodes in enumerate(clusters) for n in nodes}
        labels = [node_label[b["id"]] for b in blocks]
    else:
        name = NAMES[args.method]
        params = json.loads(BASELINES_PATH.read_text(encoding="utf-8"))[name]
        labels = cluster_page(
            name, blocks, encoder.encode_blocks(blocks), params)

    print("\n3. Évaluation")

    true_labels = [block["article_id"] for block in blocks]
    metrics = evaluate_clustering(true_labels, labels)

    for name, value in metrics.items():
        print(f"{name}: {value}")

    print("\n4. Reconstruction")

    articles = reconstruct_articles(blocks, labels)
    print(f"Articles reconstruits : {len(articles)}")

    print("\n5. Export")

    page_output_dir = Path("results") / xml_path.stem / args.method
    reconstruction_dir = page_output_dir / "reconstruction"
    visualization_dir = page_output_dir / "visualizations"

    export_txt(articles, reconstruction_dir / "txt")

    export_json(
        articles,
        reconstruction_dir / "reconstructed_articles.json"
    )

    export_page_xml(
        articles,
        reconstruction_dir / "reconstructed_articles.xml",
        page["page_width"],
        page["page_height"]
    )

    print("\n6. Visualisation")

    plot_clusters(
        blocks,
        labels,
        visualization_dir / "comparaison_verite_terrain.png"
    )

    print(f"\nRésultats enregistrés dans : {page_output_dir}")
    print("\nPipeline terminé.")


if __name__ == "__main__":
    main()