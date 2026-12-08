import re
from pathlib import Path

from lxml import etree


def _local_name(element):
    """Retourne le nom XML sans namespace."""
    return etree.QName(element).localname


def _get_child(element, name):
    """Récupère le premier enfant direct portant ce nom."""
    for child in element:
        if _local_name(child) == name:
            return child
    return None


def _get_text(element):
    """Récupère le texte OCR, en privilégiant le dernier TextEquiv."""
    if element is None:
        return ""

    text_values = []

    for child in element.iter():
        if _local_name(child) == "Unicode" and child.text:
            value = child.text.strip()
            if value:
                text_values.append(value)

    return text_values[-1] if text_values else ""


def _get_article_id(element):
    """Extrait l'identifiant d'article depuis les annotations custom."""
    if element is None:
        return None

    custom = element.get("custom", "")

    patterns = [
        r"structure\s*\{\s*id\s*:\s*([^;}\s]+)\s*;\s*type\s*[:=]\s*article",
        r"articleID\s*[:=]\s*[\"']?([^;,\s}\"']+)"
    ]

    for pattern in patterns:
        match = re.search(pattern, custom, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip()

    return None


def _get_coordinates(element):
    """Extrait les coordonnées et calcule une bounding box."""
    coords_element = _get_child(element, "Coords")

    if coords_element is None:
        return None

    points_string = coords_element.get("points", "")

    try:
        points = [
            tuple(map(float, point.split(",")))
            for point in points_string.strip().split()
            if "," in point
        ]

        if not points:
            return None

        xs = [point[0] for point in points]
        ys = [point[1] for point in points]

        return {
            "points": points_string,
            "x": min(xs),
            "y": min(ys),
            "width": max(xs) - min(xs),
            "height": max(ys) - min(ys)
        }

    except (ValueError, TypeError):
        return None


def extract_page_xml(xml_path, granularity="line"):
    """
    Extrait les blocs textuels d'un fichier PAGE-XML.

    Args:
        xml_path: chemin du fichier XML.
        granularity: 'line' pour TextLine ou 'region' pour TextRegion.

    Returns:
        Dictionnaire contenant les métadonnées de la page et les blocs.
    """
    if granularity not in ("line", "region"):
        raise ValueError("granularity doit être 'line' ou 'region'.")

    xml_path = Path(xml_path)

    if not xml_path.is_file():
        raise FileNotFoundError(f"Fichier PAGE-XML introuvable : {xml_path}")

    parser = etree.XMLParser(
        recover=True,
        encoding="utf-8",
        remove_comments=True,
        resolve_entities=False,
        no_network=True
    )

    tree = etree.parse(str(xml_path), parser)
    root = tree.getroot()

    pages = root.xpath(".//*[local-name()='Page']")

    if not pages and _local_name(root) == "Page":
        pages = [root]

    if not pages:
        raise ValueError(f"Aucun élément Page trouvé dans {xml_path.name}")

    page = pages[0]

    page_width = int(page.get("imageWidth", 0) or 0)
    page_height = int(page.get("imageHeight", 0) or 0)

    blocks = []

    regions = [
        element for element in page.iter()
        if _local_name(element) == "TextRegion"
    ]

    for region_index, region in enumerate(regions):
        region_id = region.get("id")
        region_article_id = _get_article_id(region)
        region_coordinates = _get_coordinates(region)

        lines = [
            child for child in region
            if _local_name(child) == "TextLine"
        ]

        if granularity == "region":
            text = _get_text(region)

            if not text:
                text = " ".join(
                    filter(None, (_get_text(line) for line in lines))
                )

            if not text:
                continue

            blocks.append({
                "block_id": region_id or f"region_{region_index}",
                "region_id": region_id,
                "line_id": None,
                "article_id": region_article_id,
                "text": text,
                "coordinates": region_coordinates,
                "page_width": page_width,
                "page_height": page_height,
                "source": xml_path.name
            })

        else:
            for line_index, line in enumerate(lines):
                text = _get_text(line)

                if not text:
                    continue

                line_id = line.get("id")

                blocks.append({
                    "block_id": line_id or f"line_{region_index}_{line_index}",
                    "region_id": region_id,
                    "line_id": line_id,
                    "article_id": (
                        _get_article_id(line) or region_article_id
                    ),
                    "text": text,
                    "coordinates": _get_coordinates(line),
                    "page_width": page_width,
                    "page_height": page_height,
                    "source": xml_path.name
                })

    return {
        "source": xml_path.name,
        "page_width": page_width,
        "page_height": page_height,
        "granularity": granularity,
        "blocks": blocks
    }


def extract_directory(xml_directory, granularity="line"):
    """Extrait les blocs de tous les fichiers XML d'un dossier."""
    xml_directory = Path(xml_directory)

    if not xml_directory.is_dir():
        raise NotADirectoryError(
            f"Dossier introuvable : {xml_directory}"
        )

    results = []

    for xml_path in sorted(xml_directory.glob("*.xml")):
        try:
            results.append(
                extract_page_xml(xml_path, granularity=granularity)
            )
        except (ValueError, OSError, etree.XMLSyntaxError) as error:
            print(f"[AVERTISSEMENT] {xml_path.name} : {error}")

    return results

