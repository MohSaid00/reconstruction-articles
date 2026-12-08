"""Logique de l'application, indépendante de l'interface."""
import colorsys
import re

import numpy as np
from PIL import Image, ImageDraw

from src.preprocessing.extract_xml import extract_page_xml
from src.preprocessing.prepare_blocks import prepare_blocks
from src.reconstruction.reconstruct_articles import reconstruct_articles

# Les scans de la BnF sont très grands
Image.MAX_IMAGE_PIXELS = 300_000_000


def analyze_page(xml_path, sbert_model, graph_model, threshold):
    """Reconstruit les articles d'une page, du plus long au plus court."""
    from src.clustering.graph_pipeline import run_graph_pipeline

    page = extract_page_xml(xml_path)
    blocks = prepare_blocks(page)

    if len(blocks) < 2:
        raise ValueError("La page doit contenir au moins deux lignes de texte.")

    result = run_graph_pipeline(blocks, sbert_model, graph_model, threshold)
    clusters = next(iter(result["results"].values()))
    label = {node: i for i, nodes in enumerate(clusters) for node in nodes}
    articles = reconstruct_articles(blocks, [label[b["id"]] for b in blocks])
    ordered = sorted(articles.values(), key=lambda a: -len(a["blocks"]))

    for article in ordered:
        article["text"] = join_hyphenated(article["text"])

    return page, ordered


def join_hyphenated(text):
    """Recolle les mots coupés en fin de ligne (signe « ¬ » de l'OCR)."""
    return re.sub(r"¬\s*", "", text)


def load_scan(path, height=2800):
    """Charge le scan de la page, réduit à une taille manipulable."""
    image = Image.open(path)
    width = round(image.width * height / image.height)
    image.draft("RGB", (width, height))
    return image.convert("RGB").resize((width, height))


def color(index):
    # Le nombre d'or écarte les teintes de deux articles successifs
    red, green, blue = colorsys.hsv_to_rgb((index * 0.618) % 1, 0.75, 0.85)
    return int(red * 255), int(green * 255), int(blue * 255)


def _box(block, width, height):
    return [round(block["xmin"] * width), round(block["ymin"] * height),
            round(block["xmax"] * width), round(block["ymax"] * height)]


def draw_page(page, articles, selected=None, scan=None, height=1600):
    """Colore les lignes par article, par-dessus le scan s'il est fourni."""
    if scan is not None:
        base = scan
    else:
        ratio = (page["page_width"] / page["page_height"]
                 if page["page_width"] and page["page_height"] else 0.7)
        base = Image.new("RGB", (int(height * ratio), height), "white")

    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    opacity = 90 if scan is not None else 255

    for index, article in enumerate(articles):
        if selected is None:
            fill = color(index) + (opacity,)
        elif index == selected:
            fill = color(index) + (opacity,)
        else:
            fill = (150, 150, 150, 0 if scan is not None else 60)

        for block in article["blocks"]:
            draw.rectangle(_box(block, *base.size), fill=fill)

    return Image.alpha_composite(base.convert("RGBA"), layer).convert("RGB")


def crop_article(scan, article):
    """Découpe l'article dans le scan, en masquant ce qui ne lui appartient pas."""
    boxes = [_box(b, *scan.size) for b in article["blocks"]]
    mask = Image.new("L", scan.size, 0)
    draw = ImageDraw.Draw(mask)

    for left, top, right, bottom in boxes:
        draw.rectangle([left - 4, top - 3, right + 4, bottom + 3], fill=255)

    visible = Image.composite(scan, Image.new("RGB", scan.size, "white"), mask)
    return visible.crop((
        max(min(b[0] for b in boxes) - 8, 0),
        max(min(b[1] for b in boxes) - 8, 0),
        min(max(b[2] for b in boxes) + 8, scan.width),
        min(max(b[3] for b in boxes) + 8, scan.height),
    ))


def article_at(articles, x, y):
    """Indice de l'article le plus proche du point (coordonnées relatives)."""
    def distance(block):
        dx = max(block["xmin"] - x, 0, x - block["xmax"])
        dy = max(block["ymin"] - y, 0, y - block["ymax"])
        return dx * dx + dy * dy

    return min(
        range(len(articles)),
        key=lambda i: min(distance(b) for b in articles[i]["blocks"])
    )


def search_articles(query_embedding, article_embeddings, top_k=5):
    """Indices et similarités cosinus des articles les plus proches."""
    matrix = np.asarray(article_embeddings, dtype=np.float32)
    query = np.asarray(query_embedding, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query)
    scores = matrix @ query / np.maximum(norms, 1e-9)
    best = np.argsort(-scores)[:top_k]

    return [(int(i), float(scores[i])) for i in best]
