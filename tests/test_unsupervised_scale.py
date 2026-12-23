"""TabICLUnsupervised must not depend on the units of a numerical column."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler

from tabicl import TabICLUnsupervised
from tabicl._model.quantile_dist import QuantileToDistribution

SCALES = [1e-3, 1.0, 1e3]


def gaussian_column_model(scale):
    """Unsupervised model of one column with exact Gaussian conditional quantiles.

    The column is distributed as N(5 * scale, scale**2). No checkpoint is loaded.
    """
    loc = 5 * scale
    quantiles = (loc + scale * norm.ppf(np.linspace(0, 1, 1001)[1:-1])).astype(np.float32)
    regressor = SimpleNamespace(
        y_scaler_=StandardScaler().fit([[loc - scale], [loc + scale]]),
        model_=SimpleNamespace(quantile_dist=QuantileToDistribution(num_quantiles=999)),
        device_="cpu",
        predict=lambda X, output_type: np.tile(quantiles, (len(X), 1)),
    )
    model = TabICLUnsupervised(device="cpu")
    model.X_ = np.full((10, 1), loc, dtype=np.float32)
    model.n_features_in_ = 1
    model.categorical_features_ = []
    model._fit_conditional_estimator = lambda col_idx, X_train, y_train: (regressor, False)
    return model


@pytest.mark.parametrize("scale", SCALES)
def test_score_samples_follows_change_of_variables(scale):
    z = np.array([0.0, 1.0, 3.5])
    model = gaussian_column_model(scale)

    scores = model.score_samples(((5 + z) * scale)[:, None])

    np.testing.assert_allclose(np.log(scores * scale), norm.logpdf(z), atol=0.05)


@pytest.mark.parametrize("scale", SCALES)
def test_score_samples_ignores_missing_values(scale):
    model = gaussian_column_model(scale)

    np.testing.assert_array_equal(model.score_samples([[np.nan]]), [1.0])


@pytest.mark.parametrize("scale", SCALES)
def test_generate_follows_column_units(scale):
    samples = gaussian_column_model(scale).generate(3000) / scale - 5
    reference = gaussian_column_model(1.0).generate(3000) - 5

    np.testing.assert_allclose(samples, reference, atol=1e-2)
