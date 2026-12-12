"""Wine segmentation model.

Pipeline
--------
1. Robust preprocessing (learned on training data only):
   clip extreme values -> log-transform skewed features -> standardise -> optional PCA denoising.
2. Ward hierarchical clustering builds the merge tree; the tree is cut into ``n_clusters``.
3. Consolidation: the cut is refined with a few centroid-update steps. Greedy hierarchical merges
   are never revisited, which makes plain trees unstable on noisy data; this step fixes that.
4. New wines are assigned with Ward's own criterion: the segment whose variance would grow the
   least if the wine joined it. (Agglomerative clustering has no ``predict`` of its own.)
"""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class WineSegmenter:
    def __init__(self, n_clusters=4, robust=True, pca_variance=0.90, refine=True,
                 clip_quantiles=(0.01, 0.99), skew_threshold=1.0, random_state=0):
        self.n_clusters = n_clusters
        self.robust = robust                    # clip outliers + log-transform skewed features
        self.pca_variance = pca_variance        # None disables PCA
        self.refine = refine                    # centroid consolidation after the tree cut
        self.clip_quantiles = clip_quantiles
        self.skew_threshold = skew_threshold
        self.random_state = random_state

    # ------------------------------------------------------------------ preprocessing
    def _transform(self, X) -> np.ndarray:
        X = pd.DataFrame(X)[self.features_].astype(float)
        if self.robust:
            X = X.clip(self.lo_, self.hi_, axis=1)
            for col in self.log_cols_:
                X[col] = np.log1p(X[col].clip(lower=0))
        Z = self.scaler_.transform(X)
        return self.pca_.transform(Z) if self.pca_ is not None else Z

    def transform(self, X) -> np.ndarray:
        """Map raw measurements into the space where clustering happens."""
        return self._transform(X)

    # ------------------------------------------------------------------ fitting
    def fit(self, X: pd.DataFrame):
        """Learn preprocessing and build the Ward tree, then cut it into ``n_clusters``."""
        X = pd.DataFrame(X).astype(float)
        self.features_ = list(X.columns)
        if self.robust:
            self.lo_ = X.quantile(self.clip_quantiles[0])
            self.hi_ = X.quantile(self.clip_quantiles[1])
            skew = X.skew()
            self.log_cols_ = list(skew[skew > self.skew_threshold].index)
            Xp = X.clip(self.lo_, self.hi_, axis=1)
            for col in self.log_cols_:
                Xp[col] = np.log1p(Xp[col].clip(lower=0))
        else:
            self.log_cols_, Xp = [], X
        self.scaler_ = StandardScaler().fit(Xp)
        Z = self.scaler_.transform(Xp)
        self.pca_ = PCA(self.pca_variance, random_state=self.random_state).fit(Z) if self.pca_variance else None
        self.Z_ = self.pca_.transform(Z) if self.pca_ is not None else Z
        self.tree_ = linkage(self.Z_, method="ward")          # the full hierarchy
        return self.set_clusters(self.n_clusters)

    def set_clusters(self, k: int):
        """Cut the (already built) tree into ``k`` segments. Cheap, so K can be swept quickly."""
        labels = fcluster(self.tree_, k, criterion="maxclust") - 1
        centroids = np.array([self.Z_[labels == c].mean(axis=0) for c in range(k)])
        if self.refine:
            km = KMeans(k, init=centroids, n_init=1, max_iter=200, random_state=self.random_state).fit(self.Z_)
            labels = km.labels_
        # Number segments from the largest to the smallest so that ids are stable and readable.
        order = np.argsort(-np.bincount(labels, minlength=k), kind="stable")
        remap = np.empty(k, dtype=int)
        remap[order] = np.arange(k)
        self.n_clusters = k
        self.labels_ = remap[labels]
        self.sizes_ = np.bincount(self.labels_, minlength=k)
        self.centroids_ = np.array([self.Z_[self.labels_ == c].mean(axis=0) for c in range(k)])

        # Calibration on the training data: how "clear-cut" is a typical wine, and how far is "unusual"?
        costs = self._costs(self.Z_)
        part = np.sort(costs, axis=1)
        margin = (part[:, 1] - part[:, 0]) / part[:, 1]
        self.margin_cuts_ = tuple(np.quantile(margin, [0.25, 0.75]))
        self.novelty_cut_ = float(np.quantile(part[:, 0], 0.995))
        return self

    # ------------------------------------------------------------------ prediction
    def _costs(self, Z: np.ndarray) -> np.ndarray:
        """Ward cost of adding each point to each segment: n/(n+1) * squared distance to the centroid."""
        d2 = ((Z[:, None, :] - self.centroids_[None, :, :]) ** 2).sum(axis=2)
        return d2 * (self.sizes_ / (self.sizes_ + 1))[None, :]

    def costs(self, X) -> np.ndarray:
        return self._costs(self._transform(X))

    def predict(self, X) -> np.ndarray:
        return self.costs(X).argmin(axis=1)

    def explain(self, X) -> dict:
        """Everything the app needs about one new wine (X holds a single row)."""
        cost = self.costs(X)[0] + 1e-9
        best = int(cost.argmin())
        similarity = (1 / cost) / (1 / cost).sum()                 # share of "closeness" per segment
        second = np.sort(cost)[1]
        margin = float((second - cost[best]) / second)
        lo_cut, hi_cut = self.margin_cuts_
        strength = "Strong" if margin >= hi_cut else "Good" if margin >= lo_cut else "Borderline"
        return {"segment": best, "similarity": similarity.tolist(), "margin": margin,
                "match_strength": strength, "unusual": bool(cost[best] > self.novelty_cut_)}

    # ------------------------------------------------------------------ diagnostics
    def variance_explained(self) -> float:
        """Share of total variance captured by the segments (1 = every wine identical to its centroid)."""
        total = ((self.Z_ - self.Z_.mean(axis=0)) ** 2).sum()
        within = ((self.Z_ - self.centroids_[self.labels_]) ** 2).sum()
        return float(1 - within / total)
