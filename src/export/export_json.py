import json
from pathlib import Path


def export_json(articles, output_path):
    """Exporte les articles reconstruits et leurs blocs au format JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        str(article_id): {
            "cluster_id": article["cluster_id"],
            "text": article["text"],
            "blocks": article["blocks"]
        }
        for article_id, article in articles.items()
    }

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=4)

    return output_path
