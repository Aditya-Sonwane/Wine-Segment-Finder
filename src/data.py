"""Data loading and cleaning."""
import pandas as pd

from .config import DATA_PATH, EXCLUDED_FROM_MODEL, FEATURES


def load_raw() -> pd.DataFrame:
    """All 6,497 wines (1,599 red + 4,898 white) from the UCI Wine Quality dataset."""
    return pd.read_csv(DATA_PATH)


def load_clean() -> pd.DataFrame:
    """Remove exact duplicate wines.

    The raw file contains ~1,180 repeated rows. If the same wine lands in both the training and
    the test split, held-out scores look better than they really are (data leakage), so we keep
    one copy of each. 5,300+ unique wines remain.
    """
    df = load_raw().drop_duplicates().reset_index(drop=True)
    return df


def feature_columns(df: pd.DataFrame) -> list:
    cols = [c for c in df.columns if c not in EXCLUDED_FROM_MODEL]
    assert set(cols) == set(FEATURES), "Dataset columns and config.FEATURES are out of sync"
    return list(FEATURES)  # fixed, documented order
