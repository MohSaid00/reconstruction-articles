from pathlib import Path

# Racine du projet
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Données
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"

# Résultats
RESULTS_DIR = PROJECT_ROOT / "results"

# Modèles
GRAPH_EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_DEVICE = "cpu"

# Paramètres
DEFAULT_GRAPH_THRESHOLD = 0.55

# Formats d'export
SUPPORTED_EXPORT_FORMATS = ["txt", "json", "page-xml"]
