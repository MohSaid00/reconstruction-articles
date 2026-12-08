import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    homogeneity_completeness_v_measure
)


def evaluate_clustering(true_labels, predicted_labels):
    """
    Évalue un clustering à partir des annotations de référence.
    Les annotations ne sont pas utilisées pendant le clustering.
    """

    true_labels = np.asarray(true_labels)
    predicted_labels = np.asarray(predicted_labels)

    if len(true_labels) != len(predicted_labels):
        raise ValueError("Les deux listes doivent avoir la même longueur.")

    if len(true_labels) < 2:
        raise ValueError("Au moins deux observations sont nécessaires.")

    if len(set(true_labels)) < 2:
        raise ValueError("Il faut au moins deux classes de référence.")

    ari = adjusted_rand_score(true_labels, predicted_labels)
    nmi = normalized_mutual_info_score(true_labels, predicted_labels)

    homogeneity, completeness, v_measure = (
        homogeneity_completeness_v_measure(
            true_labels,
            predicted_labels
        )
    )

    return {
        "n_samples": len(true_labels),
        "n_true_articles": len(set(true_labels)),
        "n_predicted_clusters": len(set(predicted_labels)),
        "ARI": float(ari),
        "NMI": float(nmi),
        "Homogeneity": float(homogeneity),
        "Completeness": float(completeness),
        "V_measure": float(v_measure)
    }
