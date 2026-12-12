"""Paths and feature metadata shared by the training script and the web app."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "wine_quality.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

# `type` and `quality` are NEVER used for clustering. They are only used to split the data
# fairly and to describe the segments afterwards.
EXCLUDED_FROM_MODEL = ["quality", "type"]

# name -> (label, unit, step, group, help text, (phrase if low, phrase if high))
FEATURES = {
    "fixed_acidity": ("Fixed acidity", "g/dm³", 0.1, "Acidity",
                      "Tartaric and other non-volatile acids. Most wines: 6–9.",
                      ("low acidity", "high acidity")),
    "volatile_acidity": ("Volatile acidity", "g/dm³", 0.01, "Acidity",
                         "Acetic acid. Too much tastes like vinegar. Most wines: 0.2–0.6.",
                         ("low volatile acidity", "high volatile acidity")),
    "citric_acid": ("Citric acid", "g/dm³", 0.01, "Acidity",
                    "Adds freshness. Most wines: 0.1–0.5.",
                    ("little citric acid", "rich in citric acid")),
    "pH": ("pH", "", 0.01, "Acidity",
           "Lower pH means a more acidic wine. Most wines: 3.0–3.4.",
           ("more acidic (low pH)", "less acidic (high pH)")),
    "residual_sugar": ("Residual sugar", "g/dm³", 0.1, "Sweetness & strength",
                       "Sugar left after fermentation. Under 4 is dry. Most wines: 1–10.",
                       ("dry", "sweet")),
    "alcohol": ("Alcohol", "% vol", 0.1, "Sweetness & strength",
                "Alcohol by volume. Most wines: 9–13.",
                ("lower alcohol", "higher alcohol")),
    "density": ("Density", "g/cm³", 0.0001, "Sweetness & strength",
                "Depends on sugar and alcohol. Most wines: 0.990–1.000.",
                ("low density", "high density")),
    "chlorides": ("Chlorides (salt)", "g/dm³", 0.001, "Preservatives & minerals",
                  "Salt content. Most wines: 0.03–0.10.",
                  ("low salt", "salty")),
    "free_sulfur_dioxide": ("Free SO₂", "mg/dm³", 1.0, "Preservatives & minerals",
                            "Active sulfur dioxide that protects the wine. Most wines: 10–50.",
                            ("low free SO₂", "high free SO₂")),
    "total_sulfur_dioxide": ("Total SO₂", "mg/dm³", 1.0, "Preservatives & minerals",
                             "Free + bound SO₂. Must be at least the free SO₂. Most wines: 40–180.",
                             ("low total SO₂", "high total SO₂")),
    "sulphates": ("Sulphates", "g/dm³", 0.01, "Preservatives & minerals",
                  "Potassium sulphate additive. Most wines: 0.4–0.7.",
                  ("low sulphates", "high sulphates")),
}
GROUPS = ["Acidity", "Sweetness & strength", "Preservatives & minerals"]


def decimals(step: float) -> int:
    """Number of decimals needed to show a feature at its input step."""
    return max(0, len(f"{step:.6f}".rstrip("0").split(".")[1]))
