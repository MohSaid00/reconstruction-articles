"""Indices de géométrie et de mise en page, relatifs à la page."""
import numpy as np
import pandas as pd

GEOMETRY = ["dx_rel", "dy_rel", "gap_rel", "wdiff_rel", "h_ratio"]
LAYOUT = ["hA_rel", "hB_rel", "gap_lines", "center_dx", "upperA", "upperB",
          "endA_punct", "endA_hyphen", "startB_lower", "title_between"]
FEATURE_COLUMNS = ["overlap", "is_jump", "sim", "jump_score"] + GEOMETRY + LAYOUT


def upper_ratio(text):
    letters = [c for c in text if c.isalpha()]
    return sum(c.isupper() for c in letters) / len(letters) if letters else 0.0


def line_table(blocks):
    table = pd.DataFrame(blocks).set_index("id")
    text = table["text"].str.strip()
    table["width"] = table["xmax"] - table["xmin"]
    table["height"] = table["ymax"] - table["ymin"]
    table["h_rel"] = table["height"] / max(table["height"].median(), 1e-9)
    table["cx"] = (table["xmin"] + table["xmax"]) / 2
    table["cy"] = (table["ymin"] + table["ymax"]) / 2
    table["upper"] = text.map(upper_ratio)
    table["end_punct"] = text.str.endswith((".", "!", "?")).astype(int)
    table["end_hyphen"] = text.str.endswith(("-", "¬", "=")).astype(int)
    table["start_lower"] = text.str[:1].str.islower().astype(int)
    table["is_title"] = (
        (table["h_rel"] > 1.4)
        | ((table["upper"] > 0.7) & (text.str.len() > 3))
    )
    return table


def add_page_features(pairs, blocks):
    """Ajoute les indices aux paires (id_A, id_B) d'une seule page."""
    table = line_table(blocks)
    a, b = table.loc[pairs["id_A"]], table.loc[pairs["id_B"]]

    def values(frame, column):
        return frame[column].to_numpy()

    pairs = pairs.copy()
    pairs["dx_rel"] = values(b, "xmin") - values(a, "xmin")
    pairs["dy_rel"] = values(b, "ymin") - values(a, "ymin")
    pairs["gap_rel"] = values(b, "ymin") - values(a, "ymax")
    pairs["wdiff_rel"] = np.abs(values(a, "width") - values(b, "width"))
    ha, hb = values(a, "height"), values(b, "height")
    pairs["h_ratio"] = np.minimum(ha, hb) / (np.maximum(ha, hb) + 1e-9)
    pairs["hA_rel"] = values(a, "h_rel")
    pairs["hB_rel"] = values(b, "h_rel")
    pairs["gap_lines"] = pairs["gap_rel"] / max(table["height"].median(), 1e-9)
    pairs["center_dx"] = np.abs(values(a, "cx") - values(b, "cx"))
    pairs["upperA"] = values(a, "upper")
    pairs["upperB"] = values(b, "upper")
    pairs["endA_punct"] = values(a, "end_punct")
    pairs["endA_hyphen"] = values(a, "end_hyphen")
    pairs["startB_lower"] = values(b, "start_lower")

    # Un titre situé entre les deux lignes, dans la même colonne
    titles = table[table["is_title"]]
    tx, ty = values(titles, "cx"), values(titles, "cy")
    ay, by = values(a, "cy")[:, None], values(b, "cy")[:, None]
    left = np.minimum(values(a, "xmin"), values(b, "xmin"))[:, None]
    right = np.maximum(values(a, "xmax"), values(b, "xmax"))[:, None]
    between = (
        (ty > np.minimum(ay, by) + 1e-6) & (ty < np.maximum(ay, by) - 1e-6)
        & (tx >= left) & (tx <= right)
    )
    pairs["title_between"] = between.sum(axis=1)
    return pairs
