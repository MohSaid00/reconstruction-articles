def prepare_blocks(page_data):
    """
    Convertit les données de extract_xml.py
    vers le format utilisé par les anciennes méthodes.
    """
    prepared = []

    for block in page_data["blocks"]:
        coordinates = block.get("coordinates")

        if coordinates is None:
            xmin = ymin = 0.0
            xmax = ymax = 1.0
        else:
            xmin = coordinates["x"]
            ymin = coordinates["y"]
            xmax = xmin + coordinates["width"]
            ymax = ymin + coordinates["height"]

            page_width = page_data["page_width"]
            page_height = page_data["page_height"]

            if page_width > 0 and page_height > 0:
                xmin /= page_width
                xmax /= page_width
                ymin /= page_height
                ymax /= page_height

        prepared.append({
            "id": block["block_id"],
            "text": block["text"],
            "article_id": block["article_id"],
            "xmin": xmin,
            "ymin": ymin,
            "xmax": xmax,
            "ymax": ymax,
            "image_w": page_data["page_width"],
            "image_h": page_data["page_height"],
            "source": block["source"]
        })

    return prepared