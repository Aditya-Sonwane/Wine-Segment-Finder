"""Train the wine segmentation model.   Usage:  python train.py

What this script does
---------------------
1. Loads the wine data and removes exact duplicate rows (avoids train/test leakage).
2. Holds out 20% of the wines as a test set that is never used for any decision.
3. Compares preprocessing / refinement options for 2..8 segments with 5-fold cross-validation and
   diagnoses every option as UNDERFIT, OVERFIT or OK:
     - underfit: the segments explain too little of the variation (too few / too coarse)
     - overfit : segments are unstable on unseen wines, tiny, or score worse on held-out wines
4. Picks the best OK option, scores it once on the untouched test set, refits it on all wines and
   saves the model plus everything the web app needs.
"""
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import KFold, train_test_split

from src.config import FEATURES, METRICS_PATH, MODEL_PATH
from src.data import feature_columns, load_clean, load_raw
from src.model import WineSegmenter

warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 42
KS = range(2, 9)

# Pipelines to compare. "baseline" is a plain standardise + Ward tree.
CONFIGS = {
    "baseline":          dict(robust=False, pca_variance=None, refine=False),
    "baseline+refine":   dict(robust=False, pca_variance=None, refine=True),
    "robust":            dict(robust=True,  pca_variance=None, refine=False),
    "robust+refine":     dict(robust=True,  pca_variance=None, refine=True),
    "robust+pca":        dict(robust=True,  pca_variance=0.90, refine=False),
    "robust+pca+refine": dict(robust=True,  pca_variance=0.90, refine=True),
}

# Diagnosis thresholds
MIN_VARIANCE_EXPLAINED = 0.30   # below this the segments are too coarse  -> underfit
MIN_STABILITY = 0.85            # ARI on unseen wines vs. the reference    -> below: overfit
MIN_CLUSTER_SHARE = 0.05        # a segment with <5% of wines is likely an outlier pocket -> overfit
MAX_TRAIN_VAL_GAP = 0.03        # train silhouette minus held-out silhouette -> above: overfit


def diagnose(row: dict) -> str:
    if row["variance_explained"] < MIN_VARIANCE_EXPLAINED:
        return "underfit"
    if (row["stability"] < MIN_STABILITY or row["min_share"] < MIN_CLUSTER_SHARE
            or row["gap"] > MAX_TRAIN_VAL_GAP):
        return "overfit"
    return "ok"


def cross_validate(dev: pd.DataFrame, feats: list, name: str, cfg: dict) -> list:
    """5-fold CV for every K. Each fold model is fit on 4/5 of the wines and judged on the other 1/5."""
    X = dev[feats]
    ref = WineSegmenter(**cfg).fit(X)                       # reference partition on all dev wines
    ref_pred = {}
    for k in KS:
        ref.set_clusters(k)
        ref_pred[k] = ref.predict(X)

    acc = {k: [] for k in KS}
    for tr, va in KFold(5, shuffle=True, random_state=SEED).split(X):
        model = WineSegmenter(**cfg).fit(X.iloc[tr])
        for k in KS:
            model.set_clusters(k)
            pred_va = model.predict(X.iloc[va])
            acc[k].append({
                "sil_train": silhouette_score(model.Z_, model.labels_, sample_size=2500, random_state=SEED),
                "sil_val": silhouette_score(model.transform(X.iloc[va]), pred_va),
                "stability": adjusted_rand_score(ref_pred[k][va], pred_va),
                "min_share": model.sizes_.min() / model.sizes_.sum(),
                "variance_explained": model.variance_explained(),
            })
    rows = []
    for k in KS:
        m = pd.DataFrame(acc[k]).mean()
        row = {"config": name, "k": k, "sil_train": m.sil_train, "sil_val": m.sil_val,
               "gap": m.sil_train - m.sil_val, "stability": m.stability, "min_share": m.min_share,
               "variance_explained": m.variance_explained}
        row["status"] = diagnose(row)
        rows.append({key: (round(float(v), 4) if not isinstance(v, str) and key != "k" else v)
                     for key, v in row.items()})
    return rows


def evaluate_on_test(dev, test, feats, cfg, k, n_boot=10):
    """Score one configuration on wines that were never used for fitting or model selection."""
    model = WineSegmenter(**cfg).fit(dev[feats]).set_clusters(k)
    pred_test = model.predict(test[feats])
    rng = np.random.RandomState(SEED)
    aris = []
    for _ in range(n_boot):                                  # re-train on random 80% subsamples
        idx = rng.choice(len(dev), int(0.8 * len(dev)), replace=False)
        sub = WineSegmenter(**cfg).fit(dev[feats].iloc[idx]).set_clusters(k)
        aris.append(adjusted_rand_score(pred_test, sub.predict(test[feats])))
    return {
        "k": k,
        "silhouette_train": float(silhouette_score(model.Z_, model.labels_, sample_size=2500, random_state=SEED)),
        "silhouette_test": float(silhouette_score(model.transform(test[feats]), pred_test)),
        "stability": float(np.mean(aris)),
        "variance_explained": model.variance_explained(),
        "train_assignment_agreement": float((model.predict(dev[feats]) == model.labels_).mean()),
        "smallest_segment_share": float(model.sizes_.min() / model.sizes_.sum()),
    }


def describe_segments(model, df, feats):
    """Plain-language profile of every segment (used by the app)."""
    X = df[feats]
    stats = {f: {"min": float(X[f].min()), "max": float(X[f].max()),
                 "p005": float(X[f].quantile(0.005)), "p995": float(X[f].quantile(0.995)),
                 "median": float(X[f].median()), "mean": float(X[f].mean()), "std": float(X[f].std())}
             for f in feats}
    labels = model.labels_
    segments = []
    for c in range(model.n_clusters):
        members = df[labels == c]
        z = {f: float((members[f].mean() - stats[f]["mean"]) / stats[f]["std"]) for f in feats}
        top = [f for f in sorted(z, key=lambda f: -abs(z[f])) if abs(z[f]) >= 0.35][:3]
        traits = [FEATURES[f][5][1 if z[f] > 0 else 0] for f in top]
        red_share = float((members["type"] == "red").mean())
        style = "Red-style" if red_share >= 0.75 else "White-style" if red_share <= 0.25 else "Red & white"
        # representative wine: the real wine closest to the segment centre
        zc = model.Z_[labels == c]
        nearest = members.iloc[int(((zc - model.centroids_[c]) ** 2).sum(axis=1).argmin())]
        segments.append({
            "id": c, "style": style, "traits": traits, "z": z,
            "size": int(len(members)), "share": float(len(members) / len(df)),
            "red_share": red_share, "avg_quality": float(members["quality"].mean()),
            "median": {f: float(members[f].median()) for f in feats},
            "example": {f: float(nearest[f]) for f in feats},
        })
    return stats, segments


def main():
    t0 = time.time()
    raw, df = load_raw(), load_clean()
    feats = feature_columns(df)
    dev, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["type"])
    print(f"Wines: {len(raw)} raw -> {len(df)} unique | train {len(dev)} / test {len(test)}\n")

    # ---- 1. model selection by cross-validation
    rows = []
    for name, cfg in CONFIGS.items():
        rows += cross_validate(dev, feats, name, cfg)
        print(f"  cross-validated {name:<18} ({time.time() - t0:5.1f}s)")
    table = pd.DataFrame(rows)
    ok = table[table["status"] == "ok"]
    if ok.empty:
        raise SystemExit("No configuration passed the under/overfitting checks.")
    best = ok.sort_values(["sil_val", "k"], ascending=[False, True]).iloc[0]
    cfg, k = CONFIGS[best["config"]], int(best["k"])

    show = table[table["config"].isin(["baseline", best["config"]])]
    print("\nDiagnosis (5-fold CV)\n" + show.to_string(index=False))
    print(f"\nSelected: {best['config']} with K={k}")

    # ---- 2. honest evaluation on the untouched test set
    test_scores = evaluate_on_test(dev, test, feats, cfg, k)
    baseline_scores = evaluate_on_test(dev, test, feats, CONFIGS["baseline"], 3)
    print("Test set    :", {a: round(b, 3) for a, b in test_scores.items()})
    print("Baseline    :", {a: round(b, 3) for a, b in baseline_scores.items()})

    # ---- 3. final model on all unique wines
    model = WineSegmenter(**cfg).fit(df[feats]).set_clusters(k)
    stats, segments = describe_segments(model, df, feats)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    metrics = {
        "dataset": {"raw_rows": len(raw), "unique_rows": len(df), "train_rows": len(dev), "test_rows": len(test)},
        "selected": {"config": best["config"], "k": k, **cfg},
        "selection_table": rows,
        "test": test_scores, "baseline_test": baseline_scores,
        "features": feats, "feature_stats": stats, "segments": segments,
        "margin_cuts": list(model.margin_cuts_),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"\nSegments: {[s['size'] for s in segments]}")
    for s in segments:
        print(f"  {s['id']}: {s['style']:<11} {s['share']:.0%}  quality {s['avg_quality']:.2f}  {s['traits']}")
    print(f"Saved {MODEL_PATH.name} and {METRICS_PATH.name} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
