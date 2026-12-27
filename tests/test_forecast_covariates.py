"""TabICLForecaster must only use covariates that context and future data share."""

import numpy as np
import pandas as pd
import pytest
import statsmodels  # noqa: F401

from tabicl import TabICLForecaster


def features_given_to_model(context_df, **kwargs):
    """Run ``predict_df`` and return the train and test frames of the model."""
    frames = []
    forecaster = TabICLForecaster()
    forecaster.predictor.predict = lambda train_tsdf, test_tsdf, quantiles: (
        frames.extend([train_tsdf, test_tsdf]) or test_tsdf
    )
    forecaster.predict_df(context_df, **kwargs)
    return frames


@pytest.fixture
def context_df():
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2020-01-01", periods=30),
            "target": np.arange(30.0),
            "shared": np.arange(30.0) % 2,
            "context_only": "a",
        }
    )


def test_covariates_missing_in_one_frame_are_dropped(context_df):
    future_df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2020-01-31", periods=3),
            "shared": [1.0, 0.0, 1.0],
            "future_only": [1.0, 2.0, 3.0],
        }
    )

    train, test = features_given_to_model(context_df, future_df=future_df)

    for frame in (train, test):
        assert "shared" in frame.columns
        assert "context_only" not in frame.columns
        assert "future_only" not in frame.columns
    np.testing.assert_array_equal(train["shared"], context_df["shared"])
    np.testing.assert_array_equal(test["shared"], future_df["shared"])


def test_prediction_length_drops_all_covariates(context_df):
    train, test = features_given_to_model(context_df, prediction_length=3)

    for frame in (train, test):
        assert not {"shared", "context_only"} & set(frame.columns)
