"""Génère les paires de lignes annotées pour l'entraînement et la validation."""
import json
import sys
from pathlib import Path

import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import GRAPH_EMBEDDING_MODEL, DEFAULT_DEVICE
from src.preprocessing.extract_xml import extract_page_xml
from src.preprocessing.prepare_blocks import prepare_blocks
from src.features.graph_features import build_features

PROCESSED = PROJECT_ROOT / "data/processed"


def page_pairs(xml_file, sbert_model):
    blocks = prepare_blocks(
        extract_page_xml(PROJECT_ROOT / xml_file.replace("\\", "/"))
    )
    rows = [{
        "id": b["id"],
        "article_id": b["article_id"],
        "x": b["xmin"] * b["image_w"],
        "y": b["ymin"] * b["image_h"],
        "w": (b["xmax"] - b["xmin"]) * b["image_w"],
        "h": (b["ymax"] - b["ymin"]) * b["image_h"],
        "text": b["text"],
        "filename": b["source"],
    } for b in blocks]

    pairs = build_features(pd.DataFrame(rows), sbert_model)

    if pairs.empty or "label" not in pairs:
        return None

    pairs = pairs.dropna(subset=["label"])
    return pairs.astype({"label": int})


def main():
    split = json.loads(
        (PROCESSED / "dataset_split.json").read_text(encoding="utf-8")
    )
    sbert_model = SentenceTransformer(
        GRAPH_EMBEDDING_MODEL, device=DEFAULT_DEVICE
    )

    for part, name in (("train", "train"), ("validation", "validation")):
        tables = [
            page_pairs(xml_file, sbert_model)
            for xml_file in tqdm(split[part], desc=name)
        ]
        table = pd.concat([t for t in tables if t is not None])
        output = PROCESSED / f"graph_{name}.csv"
        table.to_csv(output, index=False)
        print(f"{output.name} : {len(table):,} paires")


if __name__ == "__main__":
    main()
