"""
Évaluation de l'OCR Tesseract et de son effet sur la reconstruction.

    python scripts/evaluate_ocr.py preprocessing  # choix, sur la validation
    python scripts/evaluate_ocr.py test           # mesure finale, sur le test
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.metrics import adjusted_rand_score
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Un fil par appel : le parallélisme se fait entre les lignes
os.environ["OMP_THREAD_LIMIT"] = "1"

from config.settings import (
    GRAPH_EMBEDDING_MODEL, DEFAULT_DEVICE, DEFAULT_GRAPH_THRESHOLD
)
from src.ocr.engine import preprocess, read_line, ocr_page
from src.ocr.metrics import error_rates, match_lines
from src.preprocessing.extract_xml import extract_page_xml
from src.preprocessing.prepare_blocks import prepare_blocks

CONFIG_PATH = ROOT / "config/ocr.json"
CACHE = ROOT / "data/ocr_cache"
VARIANTS = {
    "brut": {"contrast": False, "scale": 1, "border": 0},
    "contraste": {"contrast": True, "scale": 1, "border": 0},
    "agrandissement": {"contrast": False, "scale": 2, "border": 0},
    "marge": {"contrast": False, "scale": 1, "border": 20},
    "contraste+marge": {"contrast": True, "scale": 1, "border": 20},
    "tout": {"contrast": True, "scale": 2, "border": 20},
}


def split_paths(part):
    split = json.loads(
        (ROOT / "data/processed/dataset_split.json").read_text(encoding="utf-8"))
    return [ROOT / name.replace("\\", "/") for name in split[part]]


def read_lines(xml_path, page, indices, options):
    """Relit avec Tesseract les lignes du XML découpées dans le scan."""
    image = Image.open(xml_path.with_suffix(".jpg")).convert("RGB")
    sx = image.width / page["page_width"]
    sy = image.height / page["page_height"]
    crops = []

    for i in indices:
        c = page["blocks"][i]["coordinates"]
        if c is None or c["width"] < 1 or c["height"] < 1:
            crops.append(None)
            continue
        crops.append(preprocess(image.crop((
            int(c["x"] * sx), int(c["y"] * sy),
            int((c["x"] + c["width"]) * sx) + 1,
            int((c["y"] + c["height"]) * sy) + 1,
        )), **options))

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        return list(pool.map(
            lambda crop: "" if crop is None else read_line(crop), crops))


def compare_preprocessing(lines_per_page):
    paths = split_paths("validation")
    pairs = {name: [] for name in VARIANTS}

    for path in tqdm(paths, desc="Pages de validation"):
        page = extract_page_xml(path)
        count = min(lines_per_page, len(page["blocks"]))
        indices = np.linspace(0, len(page["blocks"]) - 1, count).astype(int)
        for name, options in VARIANTS.items():
            texts = read_lines(path, page, indices, options)
            pairs[name] += [
                (page["blocks"][i]["text"], t) for i, t in zip(indices, texts)]

    rates = {name: error_rates(p) for name, p in pairs.items()}
    print(f"\n{'Prétraitement':<20}{'CER':>8}{'WER':>8}")
    for name, (cer, wer) in rates.items():
        print(f"{name:<20}{cer:>8.1%}{wer:>8.1%}")

    best = min(rates, key=lambda name: rates[name][0])
    CONFIG_PATH.write_text(json.dumps(
        {"name": best, "options": VARIANTS[best]}, indent=2), encoding="utf-8")
    print(f"\nRetenu : {best}")


def cached(name, compute):
    """Évite de relancer l'OCR d'une page déjà traitée."""
    path = CACHE / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    result = compute()
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result


def article_labels(blocks, sbert_model, graph_model):
    from src.clustering.graph_pipeline import run_graph_pipeline

    graph = run_graph_pipeline(
        blocks, sbert_model, graph_model, DEFAULT_GRAPH_THRESHOLD)
    clusters = next(iter(graph["results"].values()))
    label = {n: i for i, nodes in enumerate(clusters) for n in nodes}
    return [label[b["id"]] for b in blocks]


def score(blocks, labels):
    valid = [i for i, b in enumerate(blocks) if b["article_id"] is not None]
    return adjusted_rand_score(
        [blocks[i]["article_id"] for i in valid], [labels[i] for i in valid])


def evaluate_test():
    from sentence_transformers import SentenceTransformer

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    sbert = SentenceTransformer(GRAPH_EMBEDDING_MODEL, device=DEFAULT_DEVICE)
    model = joblib.load(ROOT / "models/graph_lightgbm.joblib")
    text_pairs, coverage = [], []
    ari = {"xml": [], "texte_ocr": [], "image": []}

    for path in tqdm(split_paths("test"), desc="Pages de test"):
        page = extract_page_xml(path)
        reference = prepare_blocks(page)

        # 1. Lignes et texte du XML (résultat de référence)
        ari["xml"].append(score(reference, article_labels(reference, sbert, model)))

        # 2. Lignes du XML, texte relu par Tesseract
        texts = cached(f"{path.stem}_lines_{config['name']}", lambda: read_lines(
            path, page, range(len(page["blocks"])), config["options"]))
        text_pairs += [(b["text"], t) for b, t in zip(reference, texts)]
        reread = [{**b, "text": t} for b, t in zip(reference, texts)]
        ari["texte_ocr"].append(score(reread, article_labels(reread, sbert, model)))

        # 3. Image seule : détection et lecture par Tesseract
        detected = prepare_blocks(cached(
            f"{path.stem}_page", lambda: ocr_page(path.with_suffix(".jpg"))))
        labels = article_labels(detected, sbert, model) if len(detected) > 1 else []
        matches = match_lines(reference, detected)
        coverage.append(np.mean([m is not None for m in matches]))
        # Une ligne non détectée reste seule dans son groupe
        projected = [labels[m] if m is not None and labels else -i - 1
                     for i, m in enumerate(matches)]
        ari["image"].append(score(reference, projected))

    cer, wer = error_rates(text_pairs)
    print(f"\nPrétraitement : {config['name']}")
    print(f"Reconnaissance ({len(text_pairs)} lignes) : CER {cer:.1%} | WER {wer:.1%}")
    print(f"Lignes retrouvées par la détection : {np.mean(coverage):.1%}")
    print(f"\n{'Entrée de la reconstruction':<34}{'ARI moyen':>10}")
    for key, name in (("xml", "Lignes et texte du XML"),
                      ("texte_ocr", "Lignes du XML, texte Tesseract"),
                      ("image", "Image seule (tout Tesseract)")):
        print(f"{name:<34}{np.mean(ari[key]):>10.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["preprocessing", "test"])
    parser.add_argument("--lines", type=int, default=60,
                        help="Lignes par page pour comparer les prétraitements")
    args = parser.parse_args()

    if args.step == "preprocessing":
        compare_preprocessing(args.lines)
    else:
        evaluate_test()


if __name__ == "__main__":
    main()
