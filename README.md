# 🍷 Wine Segment Finder

Type in a wine's lab measurements, press one button, and see which style segment it belongs to.
The segments come from **Ward hierarchical clustering** trained on **5,320 real wines**.

![Wine Segment Finder](docs/screenshot.png)

## Features

- **One page, one button.** Enter the 11 measurements (pre-filled, with a tooltip on each), press
  *Find my wine's segment* and get the answer: the wine style, its typical traits and how clear the match is.
- **Input safety.** Rejects impossible values (free SO₂ above total SO₂) and warns about unusual wines.

## Quick start

```bash
git clone https://github.com/<your-username>/wine-segment-finder.git
cd wine-segment-finder
pip install -r requirements.txt
streamlit run app.py
```

The trained model is included. To retrain (about 40 seconds): `python train.py`

## Data

[UCI Wine Quality dataset](https://archive.ics.uci.edu/dataset/186/wine+quality) (Cortez et al., 2009,
CC BY 4.0): 6,497 Vinho Verde wines (1,599 red, 4,898 white) with 11 chemical measurements.
1,177 exact duplicate rows are removed, leaving **5,320 unique wines**. Duplicates would otherwise
appear in both the training and test sets and inflate the scores.

Wine type and quality rating are **not** used for clustering. They are only used to split the data
fairly and to describe the segments afterwards.

## Model

1. **Robust preprocessing:** clip extreme values, log-transform skewed features, standardise,
   reduce noise with PCA (90% of variance).
2. **Ward hierarchical clustering** builds the merge tree, which is cut into K segments.
3. **Consolidation:** centroid-update steps refine the cut. Greedy tree merges are never revisited,
   which makes plain trees unstable on noisy data.
4. **Assignment of new wines** by Ward's criterion: the segment whose variance grows the least.

### Fighting underfitting and overfitting

Clustering has no labels, so fit quality is judged on wines the model has not seen. `train.py`
compares 6 pipelines × 7 values of K with 5-fold cross-validation and labels each one:

| Diagnosis | Rule | What it catches |
|---|---|---|
| Underfit | segments explain < 30% of the variation | K too small (K=2 is essentially red vs white) |
| Overfit | stability < 0.85, a segment < 5% of wines, or train silhouette > held-out + 0.03 | K too large: splits on noise, unstable pockets |

Only configurations that pass both checks are eligible; the best held-out silhouette wins.
Of 42 candidates, 11 passed. The selected model is robust + PCA + consolidation with **K = 4**.

### Results on a held-out test set (1,064 wines never used for any decision)

| Metric | Plain Ward baseline (K=3) | Final model (K=4) |
|---|---|---|
| Silhouette on unseen wines | 0.229 | **0.255** |
| Variation explained | 33% | **48%** |
| Stability when retrained on subsamples (ARI) | 0.94 | **0.98** |
| New-wine assignment matches the segments | 92.9% | **100%** |
| Train vs. test silhouette | 0.212 / 0.229 | 0.259 / 0.255 |

Train and test scores are nearly identical, so the model generalises. A silhouette of 0.26 means
moderate structure: wine chemistry overlaps, which is why borderline wines are reported as such.
Segments describe **style**, not quality or taste.

## Project structure

```
├── app.py            # Streamlit interface
├── train.py          # cross-validated model selection, evaluation, export
├── src/
│   ├── model.py      # WineSegmenter (preprocessing, Ward tree, assignment)
│   ├── data.py       # loading and de-duplication
│   └── config.py     # paths and feature metadata (labels, units, tooltips)
├── data/wine_quality.csv
├── models/           # model.joblib, metrics.json
├── tests/            # pytest suite (model and app)
└── .streamlit/config.toml
```

## Tests

```bash
pip install pytest
pytest
```

## Deploy

Push to GitHub, then create an app on [Streamlit Community Cloud](https://streamlit.io/cloud) pointing
to `app.py`. If the saved model does not match the server's scikit-learn version, the app retrains
itself on first start.
