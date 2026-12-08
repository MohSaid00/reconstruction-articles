from pathlib import Path


def export_txt(articles, output_dir):
    """Exporte chaque article reconstruit dans un fichier TXT."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    exported_files = []

    for article_id, article in articles.items():
        output_path = output_dir / f"article_{article_id}.txt"

        output_path.write_text(
            article["text"],
            encoding="utf-8"
        )

        exported_files.append(output_path)

    return exported_files
