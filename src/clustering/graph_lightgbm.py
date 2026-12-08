import lightgbm as lgb

from src.features.layout_features import FEATURE_COLUMNS


def train_graph_model(features):
    model = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=40,
        min_child_samples=100,
        random_state=42,
        class_weight="balanced",
        verbose=-1
    )

    model.fit(
        features[FEATURE_COLUMNS],
        features["label"]
    )

    return model


def predict_graph_links(model, features, threshold=0.5):
    probabilities = model.predict_proba(
        features[FEATURE_COLUMNS]
    )[:, 1]

    return (probabilities >= threshold).astype(int)
