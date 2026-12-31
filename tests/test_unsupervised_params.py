"""Tests for the scikit-learn parameter contract of TabICLUnsupervised."""

import pytest
from sklearn.base import clone

from tabicl import TabICLUnsupervised


def test_default_estimator_params_are_kept_as_given():
    assert TabICLUnsupervised().get_params()["estimator_params"] is None


@pytest.mark.parametrize("estimator_params", [None, {}, {"model_path": "checkpoint.ckpt"}])
def test_clone(estimator_params):
    est = TabICLUnsupervised(estimator_params=estimator_params)
    cloned = clone(est)
    assert cloned.get_params()["estimator_params"] == estimator_params


def test_estimator_kwargs_without_estimator_params():
    kwargs = TabICLUnsupervised(n_estimators=2)._estimator_kwargs
    assert kwargs["n_estimators"] == 2
    assert "model_path" not in kwargs
