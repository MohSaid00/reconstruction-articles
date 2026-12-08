"""Application web : python app.py puis ouvrir http://127.0.0.1:7860"""
import gradio as gr
import joblib
from sentence_transformers import SentenceTransformer

from config.settings import (
    DEFAULT_DEVICE, DEFAULT_GRAPH_THRESHOLD, GRAPH_EMBEDDING_MODEL, PROJECT_ROOT
)
from src.ocr.engine import ocr_page
from src.preprocessing.extract_xml import extract_page_xml
from src.service import (
    analyze_page, article_at, crop_article, draw_page, load_scan,
    search_articles
)

graph_model = joblib.load(PROJECT_ROOT / "models/graph_lightgbm.joblib")
sbert_model = SentenceTransformer(GRAPH_EMBEDDING_MODEL, device=DEFAULT_DEVICE)


def title(index, article):
    start = " ".join(article["text"].split())[:70]
    return f"Article {index + 1} ({len(article['blocks'])} lignes) : {start}"


def analyze(xml_file, scan_file):
    if xml_file is None and scan_file is None:
        raise gr.Error("Dépose le scan de la page, ou son fichier PAGE-XML.")
    try:
        # Sans XML, Tesseract détecte et lit les lignes dans l'image
        page = (extract_page_xml(xml_file) if xml_file
                else ocr_page(scan_file))
        page, articles = analyze_page(
            page, sbert_model, graph_model, DEFAULT_GRAPH_THRESHOLD)
    except ValueError as error:
        raise gr.Error(str(error))

    embeddings = sbert_model.encode([a["text"] for a in articles])
    scan = load_scan(scan_file) if scan_file else None
    state = {"page": page, "articles": articles, "embeddings": embeddings,
             "scan": scan}
    choices = [(title(i, a), i) for i, a in enumerate(articles)]

    return (
        state,
        draw_page(page, articles, scan=scan),
        f"{len(page['blocks'])} lignes regroupées en {len(articles)} articles"
        + (" (texte lu par Tesseract)." if xml_file is None else "."),
        gr.update(choices=choices, value=None),
        "",
        "",
        None,
    )


def show(index, state):
    if state is None or index is None:
        return gr.update(), "", None
    articles, scan = state["articles"], state["scan"]
    crop = None if scan is None else crop_article(scan, articles[index])
    return (
        draw_page(state["page"], articles, selected=index, scan=scan),
        articles[index]["text"],
        crop,
    )


def click(state, event: gr.SelectData):
    """Sélectionne l'article situé à l'endroit cliqué sur la page."""
    if state is None:
        return gr.update()
    scan, page = state["scan"], state["page"]
    if scan is not None:
        width, height = scan.size
    else:
        height = 1600
        width = int(height * (page["page_width"] / page["page_height"]
                              if page["page_height"] else 0.7))
    x, y = event.index
    return article_at(state["articles"], x / width, y / height)


def search(query, state):
    """Liste les articles proches du sujet et affiche le meilleur."""
    if state is None or not query.strip():
        return "", gr.update()
    articles = state["articles"]
    # Les groupes d'une ou deux lignes (en-têtes, fragments) sont ignorés
    kept = [i for i, a in enumerate(articles) if len(a["blocks"]) >= 3]
    if not kept:
        return "Aucun article assez long sur cette page.", gr.update()
    found = search_articles(
        sbert_model.encode(query), state["embeddings"][kept])
    listing = "\n".join(
        f"- {title(kept[i], articles[kept[i]])} (similarité {score:.2f})"
        for i, score in found
    )
    return listing, kept[found[0][0]]


with gr.Blocks(title="Reconstruction d'articles") as demo:
    gr.Markdown(
        "# Reconstruction d'articles de journaux anciens\n"
        "Dépose le scan d'une page de journal (l'OCR est alors fait par "
        "Tesseract), avec son fichier PAGE-XML si tu l'as."
    )
    state = gr.State()

    with gr.Row():
        with gr.Column():
            xml_file = gr.File(label="Fichier PAGE-XML (facultatif)", file_types=[".xml"])
            scan_file = gr.File(label="Scan de la page (.jpg)",
                                file_types=[".jpg", ".jpeg", ".png"])
            button = gr.Button("Reconstruire", variant="primary")
            summary = gr.Markdown()
            image = gr.Image(label="Clique sur un article", type="pil",
                             interactive=False)
        with gr.Column():
            choice = gr.Dropdown(label="Article", choices=[])
            crop = gr.Image(label="Article sur le scan", type="pil",
                            interactive=False)
            text = gr.Textbox(label="Texte reconstruit", lines=12)
            query = gr.Textbox(label="Rechercher un sujet (puis Entrée)")
            results = gr.Markdown()

    button.click(analyze, [xml_file, scan_file],
                 [state, image, summary, choice, text, results, crop])
    choice.change(show, [choice, state], [image, text, crop])
    image.select(click, state, choice)
    query.submit(search, [query, state], [results, choice])


if __name__ == "__main__":
    demo.launch()
