"""Mesures de qualité d'un OCR et alignement des lignes détectées."""
import unicodedata


def edit_distance(reference, prediction):
    """Distance de Levenshtein entre deux suites (caractères ou mots)."""
    previous = list(range(len(prediction) + 1))
    for i, expected in enumerate(reference, start=1):
        current = [i]
        for j, found in enumerate(prediction, start=1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (expected != found),
            ))
        previous = current
    return previous[-1]


def normalize(text):
    """Évite de compter comme erreurs des variantes d'écriture."""
    text = unicodedata.normalize("NFC", text)
    for old, new in (("¬", "-"), ("’", "'"), ("—", "-"), ("–", "-")):
        text = text.replace(old, new)
    return " ".join(text.split())


def error_rates(pairs):
    """CER et WER sur des couples (référence, prédiction)."""
    chars = words = char_errors = word_errors = 0
    for reference, prediction in pairs:
        reference, prediction = normalize(reference), normalize(prediction)
        char_errors += edit_distance(reference, prediction)
        chars += len(reference)
        word_errors += edit_distance(reference.split(), prediction.split())
        words += len(reference.split())
    return char_errors / max(chars, 1), word_errors / max(words, 1)


def match_lines(reference, detected, min_cover=0.3):
    """
    Pour chaque ligne de référence, indice de la ligne détectée qui la couvre
    le mieux (ou None). Coordonnées relatives xmin, ymin, xmax, ymax.
    """
    matches = []
    for ref in reference:
        area = max((ref["xmax"] - ref["xmin"]) * (ref["ymax"] - ref["ymin"]), 1e-12)
        best, best_cover = None, min_cover
        for index, line in enumerate(detected):
            width = min(ref["xmax"], line["xmax"]) - max(ref["xmin"], line["xmin"])
            height = min(ref["ymax"], line["ymax"]) - max(ref["ymin"], line["ymin"])
            cover = max(width, 0) * max(height, 0) / area
            if cover >= best_cover:
                best, best_cover = index, cover
        matches.append(best)
    return matches
