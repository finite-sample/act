"""No model fitting or OpenML downloads."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.utils import Bunch

# There is also an experiment.py in the repository root.
spec = importlib.util.spec_from_file_location(
    "dct_experiment", Path(__file__).resolve().parents[1] / "experiment.py"
)
dct_run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dct_run)


def test_adult_preserves_unencoded_categories_until_split(monkeypatch):
    frame = pd.DataFrame({"group": pd.Categorical(["a", "b", "c"] * 1000)})
    target = pd.Series([">50K", "<=50K"] * 1500)
    monkeypatch.setattr(
        dct_run, "fetch_openml", lambda *a, **kw: Bunch(data=frame, target=target)
    )
    X, y = dct_run.datasets()["Adult (3k)"]
    assert isinstance(X, pd.DataFrame)
    np.testing.assert_array_equal(y, (target.loc[X.index] == ">50K").astype(int))


def test_other_rows_cannot_promote_infrequent_categories():
    frame = pd.DataFrame(
        {
            "group": pd.Categorical(
                ["large"] * 50 + ["rare"] * 49 + ["tiny"] + ["rare"] * 60 + ["unseen"]
            )
        }
    )
    train = frame.iloc[:100]
    held = frame.iloc[100:]
    fitted, transformed = dct_run.prepare_half(train, held)
    # Only "large" reaches 50 in training. Rare, tiny and new all share one bin.
    assert fitted.shape == (100, 2)
    assert transformed.shape == (61, 2)
    np.testing.assert_allclose(fitted[50], fitted[99])
    np.testing.assert_allclose(transformed[0], fitted[50])
    np.testing.assert_allclose(transformed[-1], fitted[50])
    assert not np.allclose(fitted[0], fitted[-1])


def test_numeric_scaling_uses_training_half_only():
    a, b = dct_run.prepare_half(np.array([[2.0], [4.0]]), np.array([[7.0]]))
    np.testing.assert_allclose(a, [[-1], [1]])
    np.testing.assert_allclose(b, [[4]])
