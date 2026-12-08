"""Clustering des lignes à partir de leur position et de leur texte."""
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def distance_matrix(blocks, embeddings, x_weight, text_weight):
    """
    Distance entre lignes : écart horizontal (pénalisé, car il fait changer
    de colonne), espace vertical entre les lignes et différence de sens.
    `embeddings` doit être normalisé.
    """
    xmin, xmax, ymin, ymax = (
        np.array([b[key] for b in blocks], dtype=np.float64)
        for key in ("xmin", "xmax", "ymin", "ymax")
    )
    cx = (xmin + xmax) / 2
    dx = np.abs(cx[:, None] - cx[None, :])
    dy = np.maximum(
        0, np.maximum(ymin[:, None] - ymax[None, :], ymin[None, :] - ymax[:, None])
    )
    semantic = np.clip(1 - embeddings @ embeddings.T, 0, 2)
    distance = np.sqrt((x_weight * dx) ** 2 + dy ** 2) + text_weight * semantic
    distance = (distance + distance.T) / 2
    np.fill_diagonal(distance, 0)
    return distance.astype(np.float64)


def agglomerative_tree(distance, method):
    return linkage(squareform(distance, checks=False), method=method)


def cut_tree(tree, threshold):
    return fcluster(tree, t=threshold, criterion="distance")


def hdbscan_labels(distance, min_cluster_size, min_samples, selection):
    import hdbscan

    labels = hdbscan.HDBSCAN(
        metric="precomputed",
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_method=selection,
    ).fit_predict(distance.copy())

    # Une ligne classée « bruit » rejoint le groupe de sa plus proche voisine
    clustered = np.flatnonzero(labels >= 0)
    noise = np.flatnonzero(labels < 0)

    if len(clustered) and len(noise):
        nearest = distance[np.ix_(noise, clustered)].argmin(axis=1)
        labels[noise] = labels[clustered[nearest]]

    return labels


def cluster_page(method, blocks, embeddings, params):
    """Applique « Agglomerative » ou « HDBSCAN » avec des réglages donnés."""
    distance = distance_matrix(
        blocks, embeddings, params["x_weight"], params["text_weight"])

    if method == "Agglomerative":
        tree = agglomerative_tree(distance, params["linkage"])
        return cut_tree(tree, params["threshold"])

    return hdbscan_labels(
        distance, params["min_cluster_size"],
        params["min_samples"], params["selection"])
