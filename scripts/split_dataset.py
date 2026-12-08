
from pathlib import Path
import random
import json

DATA_DIR = Path("data/raw/AS_TrainingSet_BnF_NewsEye_v2")
OUTPUT_DIR = Path("data/processed")
RANDOM_SEED = 42

# Récupération des éditions
xml_files = sorted(DATA_DIR.rglob("*.xml"))
editions = sorted({
    path.stem.rsplit("-", 1)[0]
    for path in xml_files
})

# Mélange reproductible
random.seed(RANDOM_SEED)
random.shuffle(editions)

# Répartition 70 / 15 / 15
n = len(editions)
n_train = round(n * 0.70)
n_val = round(n * 0.15)

train = editions[:n_train]
validation = editions[n_train:n_train + n_val]
test = editions[n_train + n_val:]

# Associer les pages à leur édition
def get_pages(selected_editions):
    return [
        str(path)
        for path in xml_files
        if path.stem.rsplit("-", 1)[0] in selected_editions
    ]

split = {
    "seed": RANDOM_SEED,
    "train": get_pages(train),
    "validation": get_pages(validation),
    "test": get_pages(test),
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_file = OUTPUT_DIR / "dataset_split.json"
output_file.write_text(
    json.dumps(split, indent=4, ensure_ascii=False),
    encoding="utf-8"
)

print(f"Éditions : {n}")
print(f"Train : {len(train)} éditions, {len(split['train'])} pages")
print(f"Validation : {len(validation)} éditions, {len(split['validation'])} pages")
print(f"Test : {len(test)} éditions, {len(split['test'])} pages")
print(f"\nFichier créé : {output_file}")

# Vérification de l'absence de chevauchement
sets = {
    name: {
        Path(page).stem.rsplit("-", 1)[0]
        for page in pages
    }
    for name, pages in split.items()
    if name in ("train", "validation", "test")
}

assert sets["train"].isdisjoint(sets["validation"])
assert sets["train"].isdisjoint(sets["test"])
assert sets["validation"].isdisjoint(sets["test"])

all_pages = (
    split["train"]
    + split["validation"]
    + split["test"]
)

assert len(all_pages) == len(set(all_pages)) == len(xml_files)

print("\nVérification anti-fuite : OK")