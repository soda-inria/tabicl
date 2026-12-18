import numpy as np
import pytest
import torch
from sklearn.datasets import make_classification, make_regression

from tabicl import TabICLClassifier, TabICLRegressor
from tabicl._model.inference_config import InferenceConfig
from tabicl._model.tabicl import TabICL
from tests.torch_devices_helpers import DEVICES, skip_if_device_unusable


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kv_cache", ["kv", "repr"])
def test_classifier_kv_cache(device, kv_cache):
    """Predictions with kv cache should match predictions without cache."""
    skip_if_device_unusable(device)
    X, y = make_classification(n_samples=50, n_features=5, random_state=42)
    X_train, X_test = X[:40], X[40:]
    y_train = y[:40]
    clf = TabICLClassifier(n_estimators=2, device=device)
    clf.fit(X_train, y_train)
    pred_no_cache = clf.predict_proba(X_test)

    clf_cached = TabICLClassifier(n_estimators=2, device=device, kv_cache=kv_cache)
    clf_cached.fit(X_train, y_train)
    pred_cached = clf_cached.predict_proba(X_test)

    np.testing.assert_allclose(pred_no_cache, pred_cached, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kv_cache", ["kv", "repr"])
def test_regression_kv_cache(device, kv_cache):
    """Predictions with kv cache should match predictions without cache."""
    skip_if_device_unusable(device)
    X, y = make_regression(n_samples=50, n_features=5, random_state=42)
    X_train, X_test = X[:40], X[40:]
    y_train = y[:40]
    reg = TabICLRegressor(n_estimators=2, device=device)
    reg.fit(X_train, y_train)
    pred_no_cache = reg.predict(X_test)

    reg_cached = TabICLRegressor(n_estimators=2, device=device, kv_cache=kv_cache)
    reg_cached.fit(X_train, y_train)
    pred_cached = reg_cached.predict(X_test)

    # Relaxed tolerance: kv cache changes float32 computation order
    np.testing.assert_allclose(pred_no_cache, pred_cached, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", ["mps", "xpu", "cuda"])
def test_repr_cache_from_offloaded_representations(device):
    """Storing "repr" cache works when the row representations are offloaded to CPU.

    Non-regression test for https://github.com/soda-inria/tabicl/pull/181.
    """
    skip_if_device_unusable(device)
    torch.manual_seed(0)
    model = TabICL().eval().to(device)
    X_train = torch.randn(1, 20, 5, device=device)
    y_train = torch.randint(0, 3, (1, 20), device=device).float()
    X_test = torch.randn(1, 10, 5, device=device)

    mgr = {"device": device, "use_amp": False}
    config = InferenceConfig(COL_CONFIG=mgr, ROW_CONFIG={**mgr, "offload": "cpu"}, ICL_CONFIG=mgr)
    with torch.no_grad():
        out = model.forward_with_cache(
            X_train=X_train, y_train=y_train, X_test=X_test, cache_mode="repr", inference_config=config
        )

    assert torch.isfinite(out).all()


@pytest.mark.parametrize("device", DEVICES)
def test_row_chunking_with_cache(device):
    """Storing and using a cache in chunks of ``ROW_CHUNK_SIZE`` rows does not change the predictions."""
    skip_if_device_unusable(device)
    torch.manual_seed(0)
    # With the default zero_init=True, every block of a new model is an identity.
    model = TabICL(zero_init=False).eval().to(device)
    X_train = torch.randn(1, 20, 5, device=device)
    y_train = torch.randint(0, 3, (1, 20), device=device).float()
    X_test = torch.randn(1, 10, 5, device=device)

    mgr = {"device": device, "use_amp": False}
    config = InferenceConfig(COL_CONFIG=mgr, ROW_CONFIG=mgr, ICL_CONFIG=mgr)
    chunked = InferenceConfig(COL_CONFIG=mgr, ROW_CONFIG=mgr, ICL_CONFIG=mgr, ROW_CHUNK_SIZE=7)
    with torch.no_grad():
        model.forward_with_cache(X_train=X_train, y_train=y_train, inference_config=config)
        expected = model.forward_with_cache(X_test=X_test, use_cache=True, store_cache=False, inference_config=config)
        model.forward_with_cache(X_train=X_train, y_train=y_train, inference_config=chunked)
        out = model.forward_with_cache(X_test=X_test, use_cache=True, store_cache=False, inference_config=chunked)

    torch.testing.assert_close(out, expected)
