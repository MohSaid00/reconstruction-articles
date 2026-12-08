from collections import defaultdict
from statistics import median


def sort_reading_order(blocks):
    """
    Ordre de lecture d'un journal : colonne par colonne, de haut en bas.
    Les blocs larges (titres sur plusieurs colonnes) découpent la lecture
    en bandes horizontales.
    """
    if len(blocks) < 2:
        return list(blocks)

    typical_width = median(b["xmax"] - b["xmin"] for b in blocks)
    wide = sorted(
        (b for b in blocks if b["xmax"] - b["xmin"] > 1.6 * typical_width),
        key=lambda b: b["ymin"]
    )
    wide_ids = {id(b) for b in wide}
    narrow = [b for b in blocks if id(b) not in wide_ids]

    def by_columns(band):
        columns = []
        for block in sorted(band, key=lambda b: b["xmin"]):
            center = (block["xmin"] + block["xmax"]) / 2
            if columns and center < columns[-1]["xmax"]:
                columns[-1]["blocks"].append(block)
            else:
                columns.append({"xmax": block["xmax"], "blocks": [block]})
        return [
            b for column in columns
            for b in sorted(column["blocks"], key=lambda b: b["ymin"])
        ]

    ordered = []
    for title in wide:
        above = [b for b in narrow if b["ymin"] < title["ymin"]]
        narrow = [b for b in narrow if b["ymin"] >= title["ymin"]]
        ordered += by_columns(above) + [title]

    return ordered + by_columns(narrow)


def reconstruct_articles(blocks, labels):
    """
    Regroupe les blocs par cluster et les trie dans l'ordre de lecture.
    """
    if len(blocks) != len(labels):
        raise ValueError("Le nombre de blocs et de labels doit être identique.")

    clusters = defaultdict(list)

    for block, label in zip(blocks, labels):
        if label == -1:
            continue

        clusters[int(label)].append(block.copy())

    articles = {}

    for cluster_id, cluster_blocks in clusters.items():
        sorted_blocks = sort_reading_order(cluster_blocks)

        articles[cluster_id] = {
            "cluster_id": cluster_id,
            "text": "\n".join(
                block["text"] for block in sorted_blocks
            ),
            "blocks": sorted_blocks
        }

    return articles
