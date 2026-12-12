import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES
from src.data import feature_columns, load_clean, load_raw
from src.model import WineSegmenter


@pytest.fixture(scope="module")
def wines():
    return load_clean()


@pytest.fixture(scope="module")
def fitted(wines):
    return WineSegmenter(n_clusters=4).fit(wines[feature_columns(wines)])


def test_dataset_is_large_enough(wines):
    assert len(load_raw()) >= 5000
    assert len(wines) >= 5000, "after removing duplicates there must still be 5,000+ wines"
    assert not wines.isna().any().any()
    assert not wines.duplicated().any()


def test_feature_config_matches_data(wines):
    assert set(feature_columns(wines)) == set(FEATURES)


def test_segments_are_ordered_and_not_tiny(fitted):
    assert fitted.n_clusters == 4
    assert list(fitted.sizes_) == sorted(fitted.sizes_, reverse=True)
    assert fitted.sizes_.min() / fitted.sizes_.sum() >= 0.05      # no outlier-pocket segments


def test_prediction_reproduces_training_labels(fitted, wines):
    pred = fitted.predict(wines[feature_columns(wines)])
    assert (pred == fitted.labels_).mean() >= 0.99


def test_extreme_input_does_not_break_prediction(fitted, wines):
    row = wines[feature_columns(wines)].iloc[[0]].copy()
    row.iloc[0] = row.iloc[0] * 50                                # absurd values are clipped, not crashed on
    out = fitted.explain(row)
    assert 0 <= out["segment"] < 4
    assert out["unusual"] is True or out["unusual"] is False
    assert np.isclose(sum(out["similarity"]), 1.0)


def test_explain_fields(fitted, wines):
    out = fitted.explain(wines[feature_columns(wines)].iloc[[10]])
    assert out["match_strength"] in {"Strong", "Good", "Borderline"}
    assert len(out["similarity"]) == 4


def test_can_change_number_of_segments(wines):
    m = WineSegmenter().fit(wines[feature_columns(wines)])
    for k in (3, 5):
        m.set_clusters(k)
        assert len(set(m.labels_)) == k


def test_variance_explained_grows_with_k(wines):
    m = WineSegmenter().fit(wines[feature_columns(wines)])
    ve = [m.set_clusters(k).variance_explained() for k in (2, 4, 6)]
    assert ve == sorted(ve)
