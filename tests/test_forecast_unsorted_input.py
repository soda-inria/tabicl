"""TabICLForecaster must not depend on the row order of its input."""

import numpy as np
import pandas as pd
import pytest
import statsmodels  # noqa: F401

from tabicl import TabICLForecaster
from tabicl.forecast import TimeSeriesDataFrame


def run_predict(context_df, future_df, **kwargs):
    """Run ``predict`` and return the frames of the model and the result."""
    frames = []

    def fake_predict(train_tsdf, test_tsdf, quantiles):
        frames.extend([train_tsdf, test_tsdf])
        # like the engine: items in the order of the training data
        return test_tsdf.loc[train_tsdf.item_ids]

    forecaster = TabICLForecaster(**kwargs)
    forecaster.predictor.predict = fake_predict
    result = forecaster.predict(
        TimeSeriesDataFrame.from_data_frame(context_df),
        TimeSeriesDataFrame.from_data_frame(future_df),
    )
    return frames[0], frames[1], result


def make_frames():
    """Two series, listed as "b" then "a", with sorted timestamps."""
    context_df = pd.concat(
        pd.DataFrame(
            {
                "item_id": item_id,
                "timestamp": pd.date_range("2020-01-01", periods=60),
                "target": np.arange(60.0) + 5 * np.sin(np.arange(60) * 2 * np.pi / 7),
            }
        )
        for item_id in ("b", "a")
    )
    future_df = pd.concat(
        pd.DataFrame({"item_id": item_id, "timestamp": pd.date_range("2020-03-01", periods=4)})
        for item_id in ("b", "a")
    )
    return context_df, future_df


@pytest.mark.parametrize(
    "reorder",
    [lambda df: df.iloc[::-1], lambda df: df.sample(frac=1, random_state=0)],
    ids=["reversed", "shuffled"],
)
def test_features_do_not_depend_on_row_order(reorder):
    context_df, future_df = make_frames()
    train, test, _ = run_predict(context_df, future_df)

    other_train, other_test, _ = run_predict(reorder(context_df), reorder(future_df))

    pd.testing.assert_frame_equal(pd.DataFrame(other_train).sort_index(), pd.DataFrame(train).sort_index())
    pd.testing.assert_frame_equal(pd.DataFrame(other_test).sort_index(), pd.DataFrame(test).sort_index())


def test_context_is_sliced_to_latest_timestamps():
    context_df, future_df = make_frames()

    train, _, _ = run_predict(context_df.iloc[::-1], future_df, max_context_length=20)

    for item_id in ("a", "b"):
        timestamps = train.loc[item_id].index
        assert len(timestamps) == 20
        assert timestamps.min() == pd.Timestamp("2020-02-10")


@pytest.mark.parametrize("reorder", [lambda df: df, lambda df: df.iloc[[6, 1, 4, 3, 2, 5, 0, 7]]])
def test_result_keeps_row_order_of_input(reorder):
    context_df, future_df = make_frames()
    future_df = reorder(future_df)

    _, _, result = run_predict(context_df, future_df)

    expected = [
        (i, t) for item_id in ("b", "a") for i, t in zip(future_df.item_id, future_df.timestamp) if i == item_id
    ]
    assert list(result.index) == expected
