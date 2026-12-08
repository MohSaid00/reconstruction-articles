from pathlib import Path
from lxml import etree


PAGE_NS = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15"
NSMAP = {None: PAGE_NS}


def export_page_xml(articles, output_path, image_width, image_height):
    """Exporte les articles reconstruits dans un fichier PAGE-XML."""

    root = etree.Element(
        f"{{{PAGE_NS}}}PcGts",
        nsmap=NSMAP
    )

    page = etree.SubElement(
        root,
        f"{{{PAGE_NS}}}Page",
        imageWidth=str(image_width),
        imageHeight=str(image_height)
    )

    for article_id, article in articles.items():
        region = etree.SubElement(
            page,
            f"{{{PAGE_NS}}}TextRegion",
            id=f"region_{article_id}"
        )

        for index, block in enumerate(article["blocks"], start=1):
            line = etree.SubElement(
                region,
                f"{{{PAGE_NS}}}TextLine",
                id=f"line_{article_id}_{index}"
            )

            text_equiv = etree.SubElement(
                line,
                f"{{{PAGE_NS}}}TextEquiv"
            )

            unicode_element = etree.SubElement(
                text_equiv,
                f"{{{PAGE_NS}}}Unicode"
            )

            unicode_element.text = block["text"]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tree = etree.ElementTree(root)
    tree.write(
        str(output_path),
        encoding="UTF-8",
        xml_declaration=True,
        pretty_print=True
    )

    return output_path
