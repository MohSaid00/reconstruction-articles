"""OCR avec Tesseract : lecture d'une ligne ou d'une page entière."""
import os
import shutil
from pathlib import Path

from PIL import Image, ImageOps

from config.settings import PROJECT_ROOT

Image.MAX_IMAGE_PIXELS = 300_000_000
WINDOWS_PATH = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
TESSDATA = PROJECT_ROOT / "data/tessdata"


def _tesseract():
    import pytesseract

    if not shutil.which("tesseract") and WINDOWS_PATH.exists():
        pytesseract.pytesseract.tesseract_cmd = str(WINDOWS_PATH)
    if "TESSDATA_PREFIX" not in os.environ and (TESSDATA / "fra.traineddata").exists():
        os.environ["TESSDATA_PREFIX"] = str(TESSDATA)
    return pytesseract


def preprocess(image, contrast=True, scale=2, border=20):
    """Niveaux de gris, puis contraste, agrandissement et marge au choix."""
    image = image.convert("L")
    if contrast:
        image = ImageOps.autocontrast(image, cutoff=1)
    if scale != 1:
        image = image.resize(
            (image.width * scale, image.height * scale), Image.LANCZOS)
    if border:
        image = ImageOps.expand(image, border=border, fill=255)
    return image


def read_line(image):
    """Lit une image contenant une seule ligne de texte."""
    return _tesseract().image_to_string(
        image, lang="fra", config="--psm 7").strip()


def group_words(data, min_confidence=30):
    """Regroupe en lignes les mots renvoyés par Tesseract."""
    lines = {}
    for i, word in enumerate(data["text"]):
        if not word.strip() or float(data["conf"][i]) < min_confidence:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append((
            data["left"][i], data["top"][i],
            data["left"][i] + data["width"][i],
            data["top"][i] + data["height"][i], word))

    result = []
    for words in lines.values():
        words.sort()
        text = " ".join(w[4] for w in words)
        # Les filets et taches sont souvent lus comme de la ponctuation
        if sum(c.isalnum() for c in text) < 2:
            continue
        left, top = min(w[0] for w in words), min(w[1] for w in words)
        result.append({
            "text": text, "x": left, "y": top,
            "width": max(w[2] for w in words) - left,
            "height": max(w[3] for w in words) - top,
        })
    return result


def ocr_page(image_path, max_height=6000):
    """
    Détecte et lit les lignes d'une page. Le résultat a le même format
    que extract_page_xml, sans les annotations d'articles.
    """
    pytesseract = _tesseract()
    image = Image.open(image_path).convert("L")
    if image.height > max_height:
        width = round(image.width * max_height / image.height)
        image = image.resize((width, max_height), Image.LANCZOS)
    image = ImageOps.autocontrast(image, cutoff=1)

    data = pytesseract.image_to_data(
        image, lang="fra", output_type=pytesseract.Output.DICT)
    name = Path(image_path).name

    blocks = [{
        "block_id": f"ocr_{i}", "region_id": None, "line_id": f"ocr_{i}",
        "article_id": None, "text": line["text"],
        "coordinates": {k: line[k] for k in ("x", "y", "width", "height")},
        "page_width": image.width, "page_height": image.height, "source": name,
    } for i, line in enumerate(group_words(data))]

    return {"source": name, "page_width": image.width,
            "page_height": image.height, "granularity": "line",
            "blocks": blocks}
