
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sentence_transformers import util
from tqdm import tqdm


FEATURE_COLUMNS = [
    "overlap",
    "dist_y",
    "abs_dist_x",
    "is_jump",
    "sim",
    "jump_score",
    "w_diff",
]


def build_features(df, sbert_model, k=8):
    data = []

    for fname, grp in tqdm(
        df.groupby("filename"),
        desc="Feature Engineering"
    ):
        if len(grp) < 2:
            continue

        embs = sbert_model.encode(
            grp["text"].tolist(),
            convert_to_tensor=True,
            show_progress_bar=False
        )

        coords = (
            grp[["x", "y"]].values
            + grp[["w", "h"]].values / 2
        )

        nbrs = NearestNeighbors(
            n_neighbors=min(len(grp), k + 1)
        ).fit(coords)

        _, idxs = nbrs.kneighbors(coords)

        recs = grp.to_dict("records")
        max_h = grp["y"].max()

        for i, neighbors in enumerate(idxs):
            for j in neighbors:
                if i == j:
                    continue

                A, B = recs[i], recs[j]

                dy = B["y"] - (A["y"] + A["h"])
                dx = B["x"] - A["x"]

                is_jump = int(
                    dy < -150
                    and dx > 0
                    and A["y"] > max_h * 0.5
                    and B["y"] < max_h * 0.5
                )

                sim = float(
                    util.cos_sim(embs[i], embs[j])[0][0]
                )

                record = {
                    "overlap": (
                        max(
                            0,
                            min(
                                A["x"] + A["w"],
                                B["x"] + B["w"]
                            ) - max(A["x"], B["x"])
                        ) / (min(A["w"], B["w"]) + 1)
                    ),
                    "dist_y": dy,
                    "abs_dist_x": abs(dx),
                    "is_jump": is_jump,
                    "sim": sim,
                    "jump_score": is_jump * sim,
                    "w_diff": abs(A["w"] - B["w"]),
                    "filename": fname,
                    "id_A": A["id"],
                    "id_B": B["id"],
                }

                # Labels uniquement si les annotations existent
                if (
                    "article_id" in grp.columns
                    and pd.notna(A["article_id"])
                    and pd.notna(B["article_id"])
                ):
                    record["label"] = int(
                        A["article_id"] == B["article_id"]
                    )

                data.append(record)

    return pd.DataFrame(data)
